"""Upload → clip → timeline with cross-fades and crop keys → export, over HTTP."""

import json
import subprocess
import time

import numpy as np
import pytest
from PIL import Image

from conftest import make_video, needs_ffmpeg

pytestmark = needs_ffmpeg


def ffprobe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json",
                          "-show_streams", "-show_format", str(path)],
                         capture_output=True, check=True).stdout
    return json.loads(out)


def upload(client, path):
    with open(path, "rb") as f:
        r = client.post("/api/sources", files=[("files", (path.name, f))])
    assert r.status_code == 200, r.text
    (src,) = r.json()
    return src


@pytest.fixture(scope="module")
def library(client, fixtures_dir):
    loud = upload(client, make_video(fixtures_dir / "loud.mp4", 5, "testsrc2", audio=True))
    quiet = upload(client, make_video(fixtures_dir / "quiet.mp4", 3, "smptebars", audio=False))
    png = fixtures_dir / "still.png"
    Image.new("RGB", (400, 300), (200, 40, 40)).save(png)
    still = upload(client, png)
    return loud, quiet, still


def test_upload_probes(library):
    loud, quiet, still = library
    assert loud["kind"] == "video" and loud["has_audio"] and loud["duration"] == pytest.approx(5, abs=0.1)
    assert loud["width"] == 320 and loud["height"] == 240 and loud["playable"]
    assert quiet["has_audio"] == 0
    assert still["kind"] == "image" and still["clip_count"] == 1  # auto-clipped


def test_media_supports_range(client, library):
    loud, _, _ = library
    r = client.get(f"/api/sources/{loud['id']}/media", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100


def test_filmstrip(client, library):
    loud, _, _ = library
    meta = client.get(f"/api/sources/{loud['id']}/filmstrip?n=10").json()
    img = client.get(meta["url"])
    assert img.status_code == 200
    from io import BytesIO
    w, h = Image.open(BytesIO(img.content)).size
    assert (w, h) == (meta["tile_w"] * 10, meta["tile_h"])


def test_clip_validation(client, library):
    loud, _, _ = library
    bad = client.post("/api/clips", json={"source_id": loud["id"], "in_t": 3, "out_t": 2})
    assert bad.status_code == 400
    bad = client.post("/api/clips", json={"source_id": loud["id"], "in_t": 0, "out_t": 99})
    assert bad.status_code == 400


def test_export_end_to_end(client, library):
    loud, quiet, still = library
    c1 = client.post("/api/clips", json={"source_id": loud["id"], "in_t": 0.5, "out_t": 3.5}).json()
    c2 = client.post("/api/clips", json={"source_id": quiet["id"], "in_t": 0, "out_t": 2.5}).json()
    (c3,) = client.get(f"/api/clips?source_id={still['id']}").json()
    assert client.get(f"/api/clips/{c1['id']}/thumb.jpg").status_code == 200

    tl = client.post("/api/timelines", json={"name": "test cut", "aspect_w": 9, "aspect_h": 16,
                                             "height": 320, "fps": 24}).json()
    assert (tl["width"], tl["height_px"]) == (180, 320)
    tl = client.put(f"/api/timelines/{tl['id']}/items", json={"items": [
        {"clip_id": c1["id"]}, {"clip_id": c2["id"], "xfade_in": 1}, {"clip_id": c3["id"], "xfade_in": 1}
    ]}).json()
    assert [round(i["start"], 3) for i in tl["items"]] == [0, 2, 3.5]
    assert tl["total"] == pytest.approx(7.5)

    # Pan the first item left to right; zoom into the still.
    first, _, third = tl["items"]
    client.put(f"/api/items/{first['id']}/crop", json={"keys": [
        {"t": 0, "cx": 0, "cy": 0.5, "h": 1}, {"t": 3, "cx": 1, "cy": 0.5, "h": 1}]})
    tl = client.put(f"/api/items/{third['id']}/crop", json={"keys": [
        {"t": 0, "cx": 0.5, "cy": 0.5, "h": 0.8}, {"t": 4, "cx": 0.5, "cy": 0.5, "h": 0.3}]}).json()
    assert len(tl["items"][0]["crop_keys"]) == 2

    # A reorder that keeps item ids keeps their crop keys.
    ids = [i["id"] for i in tl["items"]]
    tl = client.put(f"/api/timelines/{tl['id']}/items", json={"items": [
        {"id": ids[0], "clip_id": c1["id"]}, {"id": ids[1], "clip_id": c2["id"], "xfade_in": 1},
        {"id": ids[2], "clip_id": c3["id"], "xfade_in": 1}]}).json()
    assert len(tl["items"][2]["crop_keys"]) == 2

    job = client.post(f"/api/timelines/{tl['id']}/export").json()
    deadline = time.time() + 120
    while job["state"] == "running" and time.time() < deadline:
        time.sleep(0.25)
        job = client.get(f"/api/exports/{job['id']}").json()
    assert job["state"] == "done", job

    r = client.get(job["download_url"])
    assert r.status_code == 200
    out = r.headers.get("content-disposition", "")
    assert "test_cut" in out
    path = __import__("pathlib").Path(__import__("tempfile").mkdtemp()) / "out.mp4"
    path.write_bytes(r.content)

    info = ffprobe(path)
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next(s for s in info["streams"] if s["codec_type"] == "audio")
    assert (v["width"], v["height"]) == (180, 320)
    assert float(info["format"]["duration"]) == pytest.approx(7.5, abs=2 / 24 + 0.05)
    assert float(a["duration"]) == pytest.approx(7.5, abs=0.1)

    # The end of the movie is the zoomed-in red still.
    frame = subprocess.run(["ffmpeg", "-v", "error", "-sseof", "-0.2", "-i", str(path),
                            "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           capture_output=True, check=True).stdout
    px = np.frombuffer(frame, np.uint8).reshape(320, 180, 3).mean(axis=(0, 1))
    assert px[0] > 150 and px[1] < 90


def test_empty_timeline_export_is_400(client):
    tl = client.post("/api/timelines", json={"name": "empty"}).json()
    assert client.post(f"/api/timelines/{tl['id']}/export").status_code == 400


def test_delete_source_cascades(client, fixtures_dir):
    src = upload(client, make_video(fixtures_dir / "doomed.mp4", 2, audio=False))
    clip = client.post("/api/clips", json={"source_id": src["id"], "in_t": 0, "out_t": 1}).json()
    tl = client.post("/api/timelines", json={"name": "cascade"}).json()
    client.post(f"/api/timelines/{tl['id']}/items", json={"clip_id": clip["id"]})
    assert client.delete(f"/api/sources/{src['id']}").json() == {"ok": True}
    assert client.get(f"/api/timelines/{tl['id']}").json()["items"] == []
