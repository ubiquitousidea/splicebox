"""POST /api/timelines/from-clips: a new timeline of chosen clips in the order they were filmed."""

import pytest
from PIL import Image

from server import db


@pytest.fixture
def dated_clips(client, tmp_path):
    """Three image clips (4 s each) with capture dates out of upload order."""
    dates = ["2024-06-01T12:00:00+00:00", "2024-06-01T09:00:00+00:00", ""]
    clips, sources = [], []
    for i, at in enumerate(dates):
        p = tmp_path / f"chrono{i}.png"
        Image.new("RGB", (64, 48), (40 * i, 80, 10)).save(p)
        with open(p, "rb") as f:
            (src,) = client.post("/api/sources", files=[("files", (p.name, f))]).json()
        db.set_captured_at(src["id"], at)
        sources.append(src)
        (c,) = client.get(f"/api/clips?source_id={src['id']}").json()
        clips.append(c)
    yield clips
    for s in sources:
        client.delete(f"/api/sources/{s['id']}")


def test_clips_carry_capture_date(client, dated_clips):
    by_id = {c["id"]: c for c in client.get("/api/clips").json()}
    assert by_id[dated_clips[0]["id"]]["captured_at"] == "2024-06-01T12:00:00+00:00"
    assert by_id[dated_clips[2]["id"]]["captured_at"] is None  # '' = none found


def test_builds_new_timeline_in_capture_order(client, dated_clips):
    first, second, undated = dated_clips
    before = {t["id"] for t in client.get("/api/timelines").json()}
    ids = [undated["id"], first["id"], second["id"], first["id"]]  # duplicate dropped
    r = client.post("/api/timelines/from-clips", json={"clip_ids": ids})
    assert r.status_code == 200, r.text
    tl = r.json()
    assert tl["id"] not in before
    assert tl["name"].startswith("Chronological ")
    assert [it["clip_id"] for it in tl["items"]] == [second["id"], first["id"], undated["id"]]
    assert [it["xfade_in"] for it in tl["items"]] == [0.0, 0.5, 0.5]
    assert tl["total"] == pytest.approx(3 * 4.0 - 2 * 0.5)

    named = client.post("/api/timelines/from-clips",
                        json={"clip_ids": [first["id"]], "name": "Trip", "xfade": 1}).json()
    assert named["name"] == "Trip"
    assert [it["xfade_in"] for it in named["items"]] == [0.0]


def test_long_fades_are_clamped(client, dated_clips):
    ids = [c["id"] for c in dated_clips]
    tl = client.post("/api/timelines/from-clips", json={"clip_ids": ids, "xfade": 100}).json()
    fades = [it["xfade_in"] for it in tl["items"]]
    # The first fade takes almost all of clip 2, so the second gets what's left.
    assert fades[0] == 0.0 and 0 < fades[1] < 4.0
    assert fades[1] + fades[2] < 4.0
    assert tl["total"] > 4.0


def test_validation(client, dated_clips):
    post = lambda body: client.post("/api/timelines/from-clips", json=body)
    assert post({"clip_ids": []}).status_code == 422
    assert post({"clip_ids": [dated_clips[0]["id"]], "xfade": -1}).status_code == 422
    n = len(client.get("/api/timelines").json())
    assert post({"clip_ids": [dated_clips[0]["id"], 999999]}).status_code == 404
    assert len(client.get("/api/timelines").json()) == n  # nothing half-built
