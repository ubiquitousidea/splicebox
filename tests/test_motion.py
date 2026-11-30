"""Motion analysis (server/motion.py) and threshold segments (web/motion.js)."""

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import needs_ffmpeg

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def still_then_moving(fixtures_dir):
    """4 s at 24 fps: 2 s of flat grey, then 2 s of testsrc2."""
    path = fixtures_dir / "still_then_moving.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error",
         "-f", "lavfi", "-i", "color=c=gray:s=320x240:r=24:d=2",
         "-f", "lavfi", "-i", "testsrc2=s=320x240:r=24:d=2",
         "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)],
        check=True)
    return path


def _src(path):
    from server import media

    info = media.probe(path)
    info.pop("browser_safe")
    return {**info, "id": 0, "path": str(path)}  # abs_path() keeps an absolute path


@needs_ffmpeg
def test_analyze_still_then_moving(still_then_moving):
    from server import motion

    src = _src(still_then_moving)
    every = motion.analyze(src, 1)
    assert len(every) == motion.sample_count(src, 1) == 96
    assert every[0] == 0  # nothing before frame 0
    assert every[1:48].max() < 1e-3
    assert every[49:].min() > 5e-3


@needs_ffmpeg
def test_stride_only_thins_the_grid(still_then_moving):
    """Each point compares with the frame just before it, so stride N picks
    every Nth value of the every-frame series rather than measuring something else."""
    from server import motion

    src = _src(still_then_moving)
    every = motion.analyze(src, 1)
    for n in (2, 6, 30):
        sparse = motion.analyze(src, n)
        assert len(sparse) == motion.sample_count(src, n)
        np.testing.assert_allclose(sparse, every[::n][: len(sparse)], atol=1e-6)


@needs_ffmpeg
def test_motion_api_round_trip(client, still_then_moving, fixtures_dir):
    from server import db, motion

    with open(still_then_moving, "rb") as f:
        r = client.post("/api/sources", files=[("files", ("move.mp4", f))])
    (src,) = r.json()
    sid = src["id"]
    url = f"/api/sources/{sid}/motion"

    assert client.get(url, params={"stride": 6}).json()["state"] == "none"
    assert client.get(url, params={"stride": 31}).status_code == 422
    assert client.post(url, json={"stride": 0}).status_code == 422

    st = client.post(url, json={"stride": 6}).json()
    assert st["state"] in ("queued", "running", "done")
    deadline = time.time() + 30
    while st["state"] != "done":
        assert st["state"] != "error", st
        assert time.time() < deadline
        time.sleep(0.05)
        st = client.get(url, params={"stride": 6}).json()
    assert st["stride"] == 6
    assert st["step"] == pytest.approx(6 / 24)
    assert len(st["times"]) == len(st["values"]) == 16
    assert st["times"][1] == pytest.approx(0.25)

    # Cached: a second start returns the stored result straight away.
    assert client.post(url, json={"stride": 6}).json()["state"] == "done"

    assert db.get_motion(sid, 6, motion._VERSION) is not None
    client.delete(f"/api/sources/{sid}")
    assert db.get_motion(sid, 6, motion._VERSION) is None
    assert client.get(url, params={"stride": 6}).status_code == 404


def test_motion_rejects_images(client, fixtures_dir):
    png = fixtures_dir / "motion_still.png"
    Image.new("RGB", (64, 48), (10, 20, 30)).save(png)
    with open(png, "rb") as f:
        (src,) = client.post("/api/sources", files=[("files", (png.name, f))]).json()
    r = client.post(f"/api/sources/{src['id']}/motion", json={"stride": 5})
    assert r.status_code == 400


# ---------- web/motion.js ----------

SEGMENT_CASES = [
    # Two runs 0.5 s apart join under a 0.6 s merge gap and stay apart under 0.4 s.
    dict(note="merge", values=[0, 1, 1, 0, 0, 1, 1, 0], threshold=0.5,
         opts=dict(step=0.25, duration=2, mergeGap=0.6, minLen=0),
         expected=[[0.125, 1.625]]),
    dict(note="no-merge", values=[0, 1, 1, 0, 0, 1, 1, 0], threshold=0.5,
         opts=dict(step=0.25, duration=2, mergeGap=0.4, minLen=0),
         expected=[[0.125, 0.625], [1.125, 1.625]]),
    # A one-sample spike (0.25 s) is shorter than the 0.5 s minimum.
    dict(note="min-length", values=[0, 1, 0, 0, 1, 1, 1, 0], threshold=0.5,
         opts=dict(step=0.25, duration=2, mergeGap=0, minLen=0.5),
         expected=[[0.875, 1.625]]),
    # Covers are clamped to [0, duration].
    dict(note="clamp", values=[1, 1, 0, 0, 0, 0, 1, 1], threshold=0.5,
         opts=dict(step=0.25, duration=1.8, mergeGap=0, minLen=0),
         expected=[[0, 0.375], [1.375, 1.8]]),
    dict(note="empty", values=[], threshold=0.5,
         opts=dict(step=0.25, duration=2, mergeGap=0.5, minLen=0), expected=[]),
    dict(note="above-max", values=[0.1, 0.3, 0.2], threshold=0.3,
         opts=dict(step=1, duration=3, mergeGap=0.5, minLen=0), expected=[]),
]


def _run_js(body: str):
    script = "import * as m from %s;\n%s" % (json.dumps((ROOT / "web" / "motion.js").as_uri()), body)
    out = subprocess.run(["node", "--input-type=module", "-e", script],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("case", SEGMENT_CASES, ids=[c["note"] for c in SEGMENT_CASES])
def test_js_segments(case):
    step = case["opts"]["step"]
    times = [i * step for i in range(len(case["values"]))]
    got = _run_js("console.log(JSON.stringify(m.segments(%s, %s, %s, %s)));" % (
        json.dumps(times), json.dumps(case["values"]), case["threshold"], json.dumps(case["opts"])))
    assert len(got) == len(case["expected"])
    for s, (a, b) in zip(got, case["expected"]):
        assert (s["in_t"], s["out_t"]) == pytest.approx((a, b))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_otsu_splits_still_from_moving():
    rng = np.random.default_rng(0)
    still = rng.uniform(0.0, 0.004, 300)
    moving = rng.uniform(0.02, 0.04, 100)
    values = np.concatenate([still, moving]).round(6).tolist()
    t, flat = _run_js(
        "const v = %s; console.log(JSON.stringify([m.otsu(v), m.otsu([0.1, 0.1])]));"
        % json.dumps(values))
    assert still.max() < t < moving.min()
    assert flat == 0.1


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_otsu_ignores_cut_spikes():
    """Hard cuts score ~20x ordinary motion; the default threshold must still
    split still from moving rather than spikes from everything else."""
    values = [0.0] * 60 + [0.005, 0.009, 0.007, 0.006, 0.008] * 8 + [0.2, 0.22, 0.15, 0.13]
    t = _run_js("console.log(JSON.stringify(m.otsu(%s)));" % json.dumps(values))
    assert 0 < t < 0.005
