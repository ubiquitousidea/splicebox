"""Key frames: extraction from motion peaks, merging, the frames map and review
(server/frames.py, db.merge_frames, the /api/frames routes) and the births →
frames logic of detect.py."""

import subprocess
import time

import numpy as np
import pytest

from conftest import needs_ffmpeg
from server import db, detect, motion

STRIDE = 2


@pytest.fixture(scope="module")
def two_bursts(fixtures_dir):
    """9 s at 24 fps: still grey with two 1 s bursts of motion at 2–3 s and 6–7 s."""
    path = fixtures_dir / "two_bursts.mp4"
    parts = [("color=c=gray:", 2), ("testsrc2=", 1), ("color=c=gray:", 3), ("testsrc2=", 1),
             ("color=c=gray:", 2)]
    cmd = ["ffmpeg", "-y", "-v", "error"]
    for pattern, d in parts:
        cmd += ["-f", "lavfi", "-i", f"{pattern}s=320x240:r=24:d={d}"]
    inputs = "".join(f"[{i}:v]" for i in range(len(parts)))
    cmd += ["-filter_complex", f"{inputs}concat=n={len(parts)}:v=1:a=0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, check=True)
    return path


@pytest.fixture
def source(client, two_bursts):
    with two_bursts.open("rb") as f:
        r = client.post("/api/sources", files=[("files", ("bursts.mp4", f, "video/mp4"))])
    assert r.status_code == 200, r.text
    src = r.json()[0]
    yield src
    client.delete(f"/api/sources/{src['id']}")


def _analyze(src_id):
    src = db.get_source(src_id)
    values = motion.analyze(src, STRIDE)
    db.set_motion(src_id, STRIDE, motion._VERSION, src["fps"], values.tobytes())


PARAMS = {"stride": STRIDE, "window": 0.5, "prominence": 0.5, "gap": 2.0}


@needs_ffmpeg
def test_peaks_need_motion_then_find_the_bursts(client, source):
    q = "&".join(f"{k}={v}" for k, v in PARAMS.items())
    r = client.get(f"/api/sources/{source['id']}/peaks?{q}")
    assert r.json()["state"] == "none"
    assert client.post(f"/api/sources/{source['id']}/frames/motion", json=PARAMS).status_code == 409

    _analyze(source["id"])
    got = client.get(f"/api/sources/{source['id']}/peaks?{q}").json()
    assert got["state"] == "done"
    assert len(got["slope"]) > 0
    times = [p["t"] for p in got["peaks"]]
    assert len(times) == 2, got["peaks"]
    assert 1.5 <= times[0] <= 3.5 and 5.5 <= times[1] <= 7.5
    for p in got["peaks"]:
        assert p["hint_in"] <= p["t"] <= p["hint_out"]


@needs_ffmpeg
def test_extract_replaces_unreviewed_and_keeps_reviewed(client, source):
    _analyze(source["id"])
    sid = source["id"]
    out = client.post(f"/api/sources/{sid}/frames/motion", json=PARAMS).json()
    assert out["added"] == 2
    listed = next(s for s in client.get("/api/sources").json() if s["id"] == sid)
    assert (listed["frame_count"], listed["frame_object_count"], listed["frame_reviewed_count"]) == (2, 0, 0)
    first, second = client.get(f"/api/sources/{sid}/frames").json()
    assert first["motion_score"] > 0 and first["objects"] == []
    assert first["name"].startswith("bursts @ ")

    r = client.put(f"/api/frames/{first['id']}/review", json={"review": "rejected", "reason": "Dull"})
    assert r.json()["review"] == "rejected" and r.json()["reject_reason"] == "dull"

    # Settings that find nothing: the unreviewed frame goes, the reviewed one stays.
    out = client.post(f"/api/sources/{sid}/frames/motion", json={**PARAMS, "prominence": 19}).json()
    assert out == {"added": 0, "flagged": 0, "removed": 1, "found": 0}
    left = client.get(f"/api/sources/{sid}/frames").json()
    assert [f["id"] for f in left] == [first["id"]]
    one = client.get(f"/api/sources/{sid}").json()
    assert (one["frame_count"], one["frame_reviewed_count"]) == (1, 1)

    # Back to the old settings: the reviewed frame is flagged again, not duplicated.
    out = client.post(f"/api/sources/{sid}/frames/motion", json=PARAMS).json()
    assert out["added"] == 1 and out["flagged"] == 1
    assert len(client.get(f"/api/sources/{sid}/frames").json()) == 2


@needs_ffmpeg
def test_object_births_merge_onto_motion_frames(client, source):
    _analyze(source["id"])
    sid = source["id"]
    client.post(f"/api/sources/{sid}/frames/motion", json=PARAMS)
    motion_frame = client.get(f"/api/sources/{sid}/frames").json()[0]
    rows = [{"t": motion_frame["t"] + 0.1, "value": ["car"], "hint_in": 0, "hint_out": 1},
            {"t": 8.5, "value": ["dog", "person"], "hint_in": 8, "hint_out": 9}]
    out = db.merge_frames(sid, "object", rows)
    assert (out["added"], out["flagged"]) == (1, 1)
    by_t = {round(f["t"], 2): f for f in client.get(f"/api/sources/{sid}/frames").json()}
    both = by_t[round(motion_frame["t"], 2)]
    assert both["objects"] == ["car"] and both["motion_score"] > 0
    assert by_t[8.5]["objects"] == ["dog", "person"] and by_t[8.5]["motion_score"] is None

    # Re-running detection with nothing found clears only the object flag.
    db.merge_frames(sid, "object", [])
    after = client.get(f"/api/sources/{sid}/frames").json()
    assert len(after) == 2 and all(f["objects"] == [] for f in after)


@needs_ffmpeg
def test_frame_map_review_and_covered(client, source):
    _analyze(source["id"])
    sid = source["id"]
    client.post(f"/api/sources/{sid}/frames/motion", json=PARAMS)
    fs = client.get(f"/api/sources/{sid}/frames").json()
    for i, f in enumerate(fs):
        vec = np.zeros(8, np.float32)
        vec[i] = 1
        db.set_frame_embedding(f["id"], vec.tobytes())

    data = client.get("/api/frames/map?method=pca&dims=2").json()
    pts = {p["id"]: p for p in data["points"]}
    assert set(pts) >= {f["id"] for f in fs}
    p = pts[fs[0]["id"]]
    assert p["z"] == 0 and p["covered"] is False and p["thumb_url"].endswith("/thumb.jpg")

    t = fs[0]["t"]
    clip = client.post("/api/clips", json={"source_id": sid, "in_t": max(0, t - 0.5),
                                           "out_t": t + 0.5}).json()
    assert client.get(f"/api/frames/{fs[0]['id']}").json()["covered"] is True
    assert client.get(f"/api/frames/{fs[1]['id']}").json()["covered"] is False
    client.delete(f"/api/clips/{clip['id']}")

    nb = client.get(f"/api/frames/{fs[0]['id']}/neighbors?n=5").json()
    assert nb["pending"] is False and fs[1]["id"] in [n["id"] for n in nb["neighbors"]]

    client.put(f"/api/frames/{fs[0]['id']}/review", json={"review": "kept"})
    assert client.post("/api/frames/review/reset").json()["cleared"] >= 1
    assert client.get(f"/api/frames/{fs[0]['id']}").json()["review"] is None


@needs_ffmpeg
def test_window_strip(client, source):
    sid = source["id"]
    meta = client.get(f"/api/sources/{sid}/strip?t0=-3&t1=4&n=7").json()
    assert meta["n"] == 7 and meta["t0"] == 0 and meta["t1"] == 4
    assert meta["times"][0] == pytest.approx(4 / 14)
    r = client.get(meta["url"])
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    from io import BytesIO
    from PIL import Image
    im = Image.open(BytesIO(r.content))
    assert im.size == (meta["tile_w"] * 7, meta["tile_h"])


@needs_ffmpeg
def test_source_delete_cascades_frames(client, two_bursts):
    with two_bursts.open("rb") as f:
        src = client.post("/api/sources", files=[("files", ("gone.mp4", f, "video/mp4"))]).json()[0]
    _analyze(src["id"])
    client.post(f"/api/sources/{src['id']}/frames/motion", json=PARAMS)
    ids = [f["id"] for f in client.get(f"/api/sources/{src['id']}/frames").json()]
    assert ids
    client.delete(f"/api/sources/{src['id']}")
    assert all(db.get_frame(i) is None for i in ids)


@needs_ffmpeg
def test_library_job(client, source):
    r = client.post("/api/frames/extract-all", json={"motion": PARAMS})
    assert r.status_code == 200
    for _ in range(200):
        st = client.get("/api/frames/extract-all").json()
        if st["state"] in ("done", "error"):
            break
        time.sleep(0.05)
    assert st["state"] == "done", st
    assert st["errors"] == []
    assert len(client.get(f"/api/sources/{source['id']}/frames").json()) == 2


def test_objects_need_ultralytics(client, source):
    if detect.available():
        pytest.skip("ultralytics is installed")
    assert client.get("/api/detect/available").json()["available"] is False
    r = client.post(f"/api/sources/{source['id']}/objects", json={})
    assert r.status_code == 409 and "requirements-detect.txt" in r.json()["detail"]


def test_births_group_and_hint():
    tracks = [
        {"id": 1, "cls": "car", "t0": 1.0, "t1": 4.0},
        {"id": 2, "cls": "person", "t0": 1.3, "t1": 2.0},
        {"id": 3, "cls": "dog", "t0": 1.4, "t1": 1.5},   # flicker: too short
        {"id": 4, "cls": "car", "t0": 9.0, "t1": 30.0},
    ]
    out = detect.births(tracks, duration=20.0)
    assert [b["t"] for b in out] == [1.0, 9.0]
    assert out[0]["value"] == ["car", "person"]
    assert (out[0]["hint_in"], out[0]["hint_out"]) == (0.5, 4.5)
    # Cut to max_len from the birth, and to the source's end.
    assert (out[1]["hint_in"], out[1]["hint_out"]) == (8.5, 18.5)


def test_births_skip_track_handoffs():
    tracks = [
        {"id": 1, "cls": "car", "t0": 1.0, "t1": 3.0},
        {"id": 2, "cls": "car", "t0": 3.5, "t1": 6.0},     # car 1 re-acquired: not new
        {"id": 3, "cls": "car", "t0": 4.0, "t1": 6.0},     # while 2 is alive: a second car
        {"id": 4, "cls": "person", "t0": 3.6, "t1": 5.0},  # other class: new
        {"id": 5, "cls": "car", "t0": 9.0, "t1": 10.0},    # long after: new
    ]
    out = detect.births(tracks, duration=20.0, reacquire_s=1.0)
    assert [(b["t"], b["value"]) for b in out] == [
        (1.0, ["car"]), (3.6, ["car", "person"]), (9.0, ["car"])]
    # With no hand-off window, car 2 is new too (grouped with the 3.6 / 4.0 births).
    loose = detect.births(tracks, duration=20.0, reacquire_s=0)
    assert [b["t"] for b in loose] == [1.0, 3.5, 9.0]


def test_imgsz_follows_the_video():
    assert detect.imgsz_for(3840, 2160) == (384, 640)
    assert detect.imgsz_for(1080, 1920) == (640, 384)
    assert detect.imgsz_for(640, 640) == (640, 640)
