"""Filter clips review: kept / rejected state per clip, rejection reasons, favorites, splitting, and what the filter reads."""

import pytest
from PIL import Image

from conftest import make_video, needs_ffmpeg
from server import db


@pytest.fixture
def image_clip(client, tmp_path):
    p = tmp_path / "reviewme.png"
    Image.new("RGB", (64, 48), (200, 80, 10)).save(p)
    with open(p, "rb") as f:
        (src,) = client.post("/api/sources", files=[("files", (p.name, f))]).json()
    (clip,) = client.get(f"/api/clips?source_id={src['id']}").json()
    yield clip
    client.delete(f"/api/sources/{src['id']}")


@pytest.fixture
def restore_reasons():
    before = db.list_reject_reasons()
    yield
    db.set_reject_reasons(before)


def test_reasons_seeded_replaced_and_not_reseeded(client, restore_reasons):
    assert client.get("/api/reject-reasons").json() == db.DEFAULT_REJECT_REASONS

    out = client.put("/api/reject-reasons", json={"reasons": ["  Too   Dark ", "too dark", "", "Shaky"]})
    assert out.json() == ["too dark", "shaky"]
    assert client.get("/api/reject-reasons").json() == ["too dark", "shaky"]

    too_many = {"reasons": [f"r{i}" for i in range(db.MAX_REJECT_REASONS + 1)]}
    assert client.put("/api/reject-reasons", json=too_many).status_code == 422

    # An emptied list stays empty across restarts: defaults seed only a new table.
    client.put("/api/reject-reasons", json={"reasons": []})
    db.init()
    assert client.get("/api/reject-reasons").json() == []


def test_review_round_trip(client, image_clip):
    cid = image_clip["id"]
    assert image_clip["review"] is None and image_clip["reviewed_at"] is None

    r = client.put(f"/api/clips/{cid}/review", json={"review": "rejected", "reason": " Motion  Blur"}).json()
    assert r["review"] == "rejected" and r["reject_reason"] == "motion blur"
    first = r["reviewed_at"]
    assert first

    # Changing the reason keeps the original review time (history order).
    r = client.put(f"/api/clips/{cid}/review", json={"review": "rejected", "reason": "out of focus"}).json()
    assert r["reject_reason"] == "out of focus" and r["reviewed_at"] == first

    # Kept drops the reason; no reason is fine for a rejection.
    r = client.put(f"/api/clips/{cid}/review", json={"review": "kept", "reason": "ignored"}).json()
    assert r["review"] == "kept" and r["reject_reason"] is None and r["reviewed_at"] == first
    r = client.put(f"/api/clips/{cid}/review", json={"review": "rejected"}).json()
    assert r["review"] == "rejected" and r["reject_reason"] is None

    r = client.put(f"/api/clips/{cid}/review", json={"review": None}).json()
    assert r["review"] is None and r["reject_reason"] is None and r["reviewed_at"] is None

    listed = client.get(f"/api/clips?source_id={image_clip['source_id']}").json()[0]
    assert {"review", "reject_reason", "reviewed_at"} <= listed.keys()


def test_review_validation(client, image_clip):
    assert client.put("/api/clips/999999/review", json={"review": "kept"}).status_code == 404
    assert client.put(f"/api/clips/{image_clip['id']}/review", json={"review": "maybe"}).status_code == 422
    long = {"review": "rejected", "reason": "x" * (db.MAX_TAG_LEN + 1)}
    assert client.put(f"/api/clips/{image_clip['id']}/review", json=long).status_code == 422


def test_favorite_round_trip(client, image_clip):
    cid = image_clip["id"]
    assert image_clip["favorite"] is False

    r = client.put(f"/api/clips/{cid}/favorite", json={"favorite": True}).json()
    assert r["favorite"] is True
    assert client.get(f"/api/clips?source_id={image_clip['source_id']}").json()[0]["favorite"] is True

    # Independent of review: reviewing (or resetting reviews) leaves it alone.
    client.put(f"/api/clips/{cid}/review", json={"review": "rejected"})
    client.put(f"/api/clips/{cid}/review", json={"review": None})
    assert db.get_clip(cid)["favorite"] == 1

    r = client.put(f"/api/clips/{cid}/favorite", json={"favorite": False}).json()
    assert r["favorite"] is False

    assert client.put("/api/clips/999999/favorite", json={"favorite": True}).status_code == 404
    assert client.put(f"/api/clips/{cid}/favorite", json={}).status_code == 422


def test_reset_clears_kept_only(client, image_clip, tmp_path):
    p = tmp_path / "other.png"
    Image.new("RGB", (64, 48), (10, 200, 80)).save(p)
    with open(p, "rb") as f:
        (src,) = client.post("/api/sources", files=[("files", (p.name, f))]).json()
    try:
        (other,) = client.get(f"/api/clips?source_id={src['id']}").json()
        client.put(f"/api/clips/{image_clip['id']}/review", json={"review": "kept"})
        client.put(f"/api/clips/{other['id']}/review", json={"review": "rejected", "reason": "shaky"})
        out = client.post("/api/clips/review/reset").json()
        assert out["ok"] and out["cleared"] >= 1
        kept = db.get_clip(image_clip["id"])
        assert kept["review"] is None and kept["reviewed_at"] is None
        rej = db.get_clip(other["id"])
        assert rej["review"] == "rejected" and rej["reject_reason"] == "shaky" and rej["reviewed_at"]
    finally:
        client.delete(f"/api/sources/{src['id']}")


@needs_ffmpeg
def test_split_clip(client, image_clip, tmp_path):
    path = make_video(tmp_path / "splitme.mp4", 3, audio=False)
    with open(path, "rb") as f:
        (src,) = client.post("/api/sources", files=[("files", (path.name, f))]).json()
    try:
        clip = client.post("/api/clips", json={"source_id": src["id"], "in_t": 0.5, "out_t": 2.5}).json()
        cid = clip["id"]
        client.put(f"/api/clips/{cid}/tags", json={"tags": ["beach"]})
        client.put(f"/api/clips/{cid}/review", json={"review": "rejected", "reason": "boring"})
        client.put(f"/api/clips/{cid}/favorite", json={"favorite": True})

        # Each half must keep at least one frame (1/30 s here).
        for t in (0.5, 0.51, 2.49, 2.5, 3.0, -1.0):
            assert client.post(f"/api/clips/{cid}/split", json={"t": t}).status_code == 400

        out = client.post(f"/api/clips/{cid}/split", json={"t": 1.25}).json()
        first, second = out["first"], out["second"]
        assert first["id"] == cid and (first["in_t"], first["out_t"]) == (0.5, 1.25)
        assert second["id"] != cid and (second["in_t"], second["out_t"]) == (1.25, 2.5)
        assert second["name"] == f"{clip['name']} (2)"
        for half in (first, second):
            assert half["review"] is None and half["reject_reason"] is None and half["reviewed_at"] is None
            assert half["tags"] == ["beach"] and not half["embedded"]
            assert half["favorite"] is True
        listed = client.get(f"/api/clips?source_id={src['id']}").json()
        assert [(c["in_t"], c["out_t"]) for c in listed] == [(0.5, 1.25), (1.25, 2.5)]
        assert all(c["favorite"] for c in listed)
        assert client.get(f"/api/clips/{second['id']}/thumb.jpg").status_code == 200
    finally:
        client.delete(f"/api/sources/{src['id']}")

    assert client.post(f"/api/clips/{image_clip['id']}/split", json={"t": 1.0}).status_code == 400
    assert client.post("/api/clips/999999/split", json={"t": 1.0}).status_code == 404


def test_clips_carry_source_file_size(client, image_clip):
    from server import media

    src = db.get_source(image_clip["source_id"])
    size = media.abs_path(src["path"]).stat().st_size
    assert src["file_size"] == size > 0
    assert image_clip["source_size"] == size

    # Sources imported before sizes were stored get them at startup.
    db._exec("UPDATE sources SET file_size = NULL WHERE id = ?", (src["id"],))
    assert client.get(f"/api/clips?source_id={src['id']}").json()[0]["source_size"] is None
    media.backfill_file_sizes()
    assert client.get(f"/api/clips?source_id={src['id']}").json()[0]["source_size"] == size
