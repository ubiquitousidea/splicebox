"""Clip-map review: kept / rejected state per clip, and the list of rejection reasons."""

import pytest
from PIL import Image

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
