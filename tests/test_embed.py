"""Clip embeddings and the map. Needs the CLIP weights, so skipped without them."""

import time

import numpy as np
import pytest

from conftest import HAVE_MODEL, make_video, needs_ffmpeg

pytestmark = [needs_ffmpeg, pytest.mark.slow,
              pytest.mark.skipif(not HAVE_MODEL, reason="CLIP weights not in data/models")]


def upload(client, path):
    with open(path, "rb") as f:
        (src,) = client.post("/api/sources", files=[("files", (path.name, f))]).json()
    return src


def wait_embedded(client, timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        s = client.get("/api/embed/status").json()
        if s["state"] in ("done", "error"):
            return s
        time.sleep(0.25)
    raise TimeoutError(s)


def test_similar_clips_land_near_each_other(client, fixtures_dir):
    from server import db

    bars = upload(client, make_video(fixtures_dir / "bars.mp4", 4, "smptebars", audio=False))
    noise = upload(client, make_video(fixtures_dir / "mandel.mp4", 4, "mandelbrot", audio=False))
    a = client.post("/api/clips", json={"source_id": bars["id"], "in_t": 0, "out_t": 2}).json()
    b = client.post("/api/clips", json={"source_id": bars["id"], "in_t": 2, "out_t": 4}).json()
    c = client.post("/api/clips", json={"source_id": noise["id"], "in_t": 0, "out_t": 2}).json()

    status = wait_embedded(client)
    assert status["state"] == "done", status

    vecs = db.get_clip_embeddings()
    va, vb, vc = (np.frombuffer(vecs[x["id"]], np.float32) for x in (a, b, c))
    assert np.linalg.norm(va) == pytest.approx(1, abs=1e-5)
    assert va @ vb > va @ vc

    m = client.get("/api/clips/map").json()
    assert m["pending"] == 0
    ids = {p["id"] for p in m["points"]}
    assert {a["id"], b["id"], c["id"]} <= ids
    for p in m["points"]:
        assert max(abs(p["x"]), abs(p["y"]), abs(p["z"])) <= 1 + 1e-6
