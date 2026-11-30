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



def test_filmstrip_survives_an_undecodable_frame(library, monkeypatch):
    from server import db, media
    loud, _, _ = library
    src = db.get_source(loud["id"])
    real = media.grab_frame
    calls = []

    def flaky(s, t, size=None):
        calls.append(t)
        if len(calls) == 2:
            raise media.MediaError("could not decode frame")
        return real(s, t, size)

    monkeypatch.setattr(media, "grab_frame", flaky)
    path, meta = media.filmstrip(src, 7)
    w, h = Image.open(path).size
    assert (w, h) == (meta["tile_w"] * 7, meta["tile_h"]) and len(calls) == 7

    monkeypatch.setattr(media, "grab_frame", lambda *a, **k: (_ for _ in ()).throw(media.MediaError("x")))
    with pytest.raises(media.MediaError):
        media.filmstrip(src, 9)


def test_clip_validation(client, library):
    loud, _, _ = library
    bad = client.post("/api/clips", json={"source_id": loud["id"], "in_t": 3, "out_t": 2})
    assert bad.status_code == 400
    bad = client.post("/api/clips", json={"source_id": loud["id"], "in_t": 0, "out_t": 99})
    assert bad.status_code == 400


def test_export_end_to_end(client, library, tmp_path):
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
    path = tmp_path / "out.mp4"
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


def test_corrupt_image_upload_400_and_no_orphan(client):
    from server import db

    before = set(db.ORIGINALS_DIR.iterdir())
    r = client.post("/api/sources", files=[("files", ("bad.png", b"not a real png"))])
    assert r.status_code == 400
    assert set(db.ORIGINALS_DIR.iterdir()) == before


def test_mov_and_odd_width_proxy(client, fixtures_dir):
    mov = fixtures_dir / "odd.mov"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=321x240:rate=24",
         "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv444p", str(mov)],
        check=True,
    )
    src = upload(client, mov)
    assert not src["playable"]
    assert src["proxy_state"] == "pending"

    deadline = time.time() + 30
    while src["proxy_state"] == "pending" and time.time() < deadline:
        time.sleep(0.2)
        src = client.get(f"/api/sources/{src['id']}").json()
    assert src["proxy_state"] == "ready", src
    assert src["playable"]
    r = client.get(f"/api/sources/{src['id']}/media")
    assert r.status_code == 200


def test_tiff_upload_creates_png_proxy(client, fixtures_dir):
    tif = fixtures_dir / "photo.tiff"
    Image.new("RGB", (64, 48), (10, 120, 220)).save(tif, format="TIFF")
    src = upload(client, tif)
    assert src["kind"] == "image"
    assert src["playable"]
    assert src["proxy_state"] == "ready"
    r = client.get(f"/api/sources/{src['id']}/media")
    assert r.status_code == 200
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_delete_timeline_removes_export_files(client, library):
    from server import db, media

    _, _, still = library
    (clip,) = client.get(f"/api/clips?source_id={still['id']}").json()
    tl = client.post("/api/timelines", json={"name": "to-delete", "height": 120, "fps": 10}).json()
    client.post(f"/api/timelines/{tl['id']}/items", json={"clip_id": clip["id"]})
    job = client.post(f"/api/timelines/{tl['id']}/export").json()
    deadline = time.time() + 60
    while job["state"] == "running" and time.time() < deadline:
        time.sleep(0.2)
        job = client.get(f"/api/exports/{job['id']}").json()
    assert job["state"] == "done", job

    export_row = db.get_export(job["id"])
    export_path = media.abs_path(export_row["path"])
    assert export_path.is_file()
    assert client.delete(f"/api/timelines/{tl['id']}").json() == {"ok": True}
    assert not export_path.exists()


def test_put_items_duplicate_id_and_clip_change(client, library):
    loud, quiet, _ = library
    c1 = client.post("/api/clips", json={"source_id": loud["id"], "in_t": 0, "out_t": 2}).json()
    c2 = client.post("/api/clips", json={"source_id": quiet["id"], "in_t": 0, "out_t": 2}).json()
    tl = client.post("/api/timelines", json={"name": "items-edge"}).json()
    tl = client.put(f"/api/timelines/{tl['id']}/items", json={"items": [{"clip_id": c1["id"]}]}).json()
    item_id = tl["items"][0]["id"]
    client.put(f"/api/items/{item_id}/crop", json={"keys": [{"t": 0, "cx": 0.2, "cy": 0.2, "h": 0.5}]})

    dup = client.put(f"/api/timelines/{tl['id']}/items", json={"items": [
        {"id": item_id, "clip_id": c1["id"]}, {"id": item_id, "clip_id": c1["id"]}
    ]})
    assert dup.status_code == 400

    # Changing clip_id on an existing item id replaces the item and drops incompatible crop keys.
    swapped = client.put(f"/api/timelines/{tl['id']}/items", json={"items": [
        {"id": item_id, "clip_id": c2["id"]}
    ]}).json()
    assert swapped["items"][0]["clip_id"] == c2["id"]
    assert swapped["items"][0]["crop_keys"] == []


def test_concurrent_append_items(client, library):
    from concurrent.futures import ThreadPoolExecutor

    _, _, still = library
    (clip,) = client.get(f"/api/clips?source_id={still['id']}").json()
    tl = client.post("/api/timelines", json={"name": "concurrent"}).json()

    def add_one(_):
        r = client.post(f"/api/timelines/{tl['id']}/items", json={"clip_id": clip["id"]})
        assert r.status_code == 200

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(add_one, range(8)))

    after = client.get(f"/api/timelines/{tl['id']}").json()
    assert len(after["items"]) == 8


def test_patch_clip_invalidates_embedding(client, library, monkeypatch):
    from server import db, embed_job

    monkeypatch.setattr(embed_job, "start", lambda: embed_job.snapshot())
    loud, _, _ = library
    clip = client.post("/api/clips", json={"source_id": loud["id"], "in_t": 0, "out_t": 2}).json()
    db.set_clip_embedding(clip["id"], np.ones(4, dtype=np.float32).tobytes())
    assert db.get_clip(clip["id"])["embedded"] == 1

    patched = client.patch(f"/api/clips/{clip['id']}", json={"out_t": 3}).json()
    assert not patched["embedded"]
    assert patched["out_t"] == pytest.approx(3.0)


def test_non_finite_floats_rejected(client, library):
    _, _, still = library
    r = client.post(
        "/api/clips",
        content=f'{{"source_id": {still["id"]}, "in_t": 0, "out_t": Infinity}}',
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422
