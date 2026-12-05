"""Capture dates, keyword tags (sources inherit their clips' tags), nearest-text labels."""

import subprocess

import numpy as np
import pytest
from PIL import Image

from conftest import needs_ffmpeg
from server import db, labels, media


# ---------- capture dates ----------

@pytest.mark.parametrize("raw, iso", [
    ("2021-06-01T12:00:00.000000Z", "2021-06-01T12:00:00+00:00"),
    ("2024-05-01T10:00:00-0700", "2024-05-01T10:00:00-07:00"),
    ("2019:12:24 18:30:05", "2019-12-24T18:30:05"),
    ("1904-01-01T00:00:00Z", None),   # QuickTime's unset clock
    ("1970-01-01 00:00:00", None),
    ("not a date", None),
    ("", None),
])
def test_iso_time(raw, iso):
    assert media._iso_time(raw) == iso


def test_capture_time_prefers_apple_tag():
    info = {"format": {"tags": {"creation_time": "2021-06-01T19:00:00Z",
                                "com.apple.quicktime.creationdate": "2021-06-01T12:00:00-0700"}}}
    assert media._capture_time(info, {}) == "2021-06-01T12:00:00-07:00"
    assert media._capture_time({"format": {}}, {"tags": {"creation_time": "2020-01-02T03:04:05Z"}}) \
        == "2020-01-02T03:04:05+00:00"
    assert media._capture_time({"format": {}}, {}) is None


def test_exif_capture_time(tmp_path):
    p = tmp_path / "shot.jpg"
    exif = Image.Exif()
    exif.get_ifd(0x8769)[36867] = "2018:07:04 21:15:00"
    Image.new("RGB", (40, 30)).save(p, exif=exif)
    assert media.probe(p)["captured_at"] == "2018-07-04T21:15:00"
    plain = tmp_path / "plain.png"
    Image.new("RGB", (40, 30)).save(plain)
    assert media.probe(plain)["captured_at"] is None


@needs_ffmpeg
def test_video_capture_time_and_backfill(client, tmp_path):
    p = tmp_path / "dated.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10",
                    "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-metadata", "creation_time=2021-06-01T12:00:00Z", str(p)], check=True)
    with open(p, "rb") as f:
        (src,) = client.post("/api/sources", files=[("files", (p.name, f))]).json()
    assert src["captured_at"] == "2021-06-01T12:00:00+00:00"

    # A row from before the column existed: NULL until the backfill probes it.
    db._exec("UPDATE sources SET captured_at = NULL WHERE id = ?", (src["id"],))
    assert any(s["id"] == src["id"] for s in db.sources_missing_capture())
    media.backfill_capture_dates()
    assert db.get_source(src["id"])["captured_at"] == "2021-06-01T12:00:00+00:00"
    assert not db.sources_missing_capture()


# ---------- tags ----------

def test_normalize_tags():
    assert db.normalize_tags(["  Dog  ", "dog", "Big   Sky", "", "  ", "x" * 80]) == \
        ["dog", "big sky", "x" * db.MAX_TAG_LEN]


@pytest.fixture
def image_source(client, tmp_path):
    p = tmp_path / "tagme.png"
    Image.new("RGB", (64, 48), (10, 120, 200)).save(p)
    with open(p, "rb") as f:
        (src,) = client.post("/api/sources", files=[("files", (p.name, f))]).json()
    (clip,) = client.get(f"/api/clips?source_id={src['id']}").json()
    yield src, clip
    client.delete(f"/api/sources/{src['id']}")


def test_source_inherits_clip_tags(client, image_source):
    src, clip = image_source
    out = client.put(f"/api/sources/{src['id']}/tags", json={"tags": ["Beach", "sunset", "beach"]}).json()
    assert out["tags"] == ["beach", "sunset"] and out["clip_tags"] == []

    c = client.put(f"/api/clips/{clip['id']}/tags", json={"tags": ["dog", "sunset"]}).json()
    assert c["tags"] == ["dog", "sunset"]
    # "sunset" is already the source's own; only "dog" is inherited.
    s = client.get(f"/api/sources/{src['id']}").json()
    assert s["tags"] == ["beach", "sunset"] and s["clip_tags"] == ["dog"]
    listed = next(x for x in client.get("/api/sources").json() if x["id"] == src["id"])
    assert listed["clip_tags"] == ["dog"]
    assert client.get(f"/api/clips?source_id={src['id']}").json()[0]["tags"] == ["dog", "sunset"]

    counts = {t["name"]: t for t in client.get("/api/tags").json()}
    assert counts["sunset"]["sources"] == 1 and counts["sunset"]["clips"] == 1
    assert counts["dog"]["sources"] == 0 and counts["dog"]["clips"] == 1


def test_tags_cascade_and_prune(client, image_source):
    src, clip = image_source
    client.put(f"/api/sources/{src['id']}/tags", json={"tags": ["only-on-source"]})
    client.put(f"/api/clips/{clip['id']}/tags", json={"tags": ["only-on-clip"]})
    client.delete(f"/api/clips/{clip['id']}")
    names = {t["name"] for t in client.get("/api/tags").json()}
    assert "only-on-clip" not in names and "only-on-source" in names
    client.delete(f"/api/sources/{src['id']}")
    assert "only-on-source" not in {t["name"] for t in client.get("/api/tags").json()}


def test_tag_endpoints_404_and_limits(client, image_source):
    src, _ = image_source
    assert client.put("/api/sources/999999/tags", json={"tags": []}).status_code == 404
    assert client.put("/api/clips/999999/tags", json={"tags": []}).status_code == 404
    too_many = {"tags": [f"t{i}" for i in range(51)]}
    assert client.put(f"/api/sources/{src['id']}/tags", json=too_many).status_code == 422


# ---------- nearest-text labels ----------

@pytest.fixture
def tiny_vocab(tmp_path, monkeypatch):
    names = np.array(["red", "green", "blue", "grey"])
    vecs = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float16)
    path = tmp_path / "v.npz"
    np.savez(path, names=names, vectors=vecs)
    monkeypatch.setattr(labels, "VECTORS_PATH", path)
    labels.vocabulary.cache_clear()
    yield
    labels.vocabulary.cache_clear()


def test_nearest_ranks_by_cosine(tiny_vocab):
    got = labels.nearest(np.array([0.9, 0.1, 0.0], np.float32), 3)
    assert [t for t, _ in got] == ["red", "grey", "green"]
    assert got[0][1] == pytest.approx(0.9 / np.hypot(0.9, 0.1), abs=1e-3)
    assert len(labels.nearest(np.ones(3, np.float32), 99)) == 4
    assert labels.nearest(np.ones(5, np.float32), 2) is None  # not the joint space


def test_nearest_without_vocabulary(tmp_path, monkeypatch):
    monkeypatch.setattr(labels, "VECTORS_PATH", tmp_path / "missing.npz")
    labels.vocabulary.cache_clear()
    try:
        assert labels.nearest(np.ones(512, np.float32), 3) is None
    finally:
        labels.vocabulary.cache_clear()


def test_shipped_vocabulary_matches_clip_width():
    names, vecs = labels.vocabulary()
    assert len(names) > 800 and vecs.shape == (len(names), 512)


def test_labels_endpoint(client, image_source, tiny_vocab, monkeypatch):
    from server import embed_job

    # With the real model on disk, the job would race to overwrite our vectors.
    import time

    # The fixture's upload already started a pass; let it finish first.
    deadline = time.time() + 120
    while embed_job.snapshot()["state"] == "running" and time.time() < deadline:
        time.sleep(0.1)
    monkeypatch.setattr(embed_job, "start", lambda: {})
    _, clip = image_source
    assert client.get("/api/clips/999999/labels").status_code == 404
    assert client.get(f"/api/clips/{clip['id']}/labels?n=0").status_code == 422
    assert client.get(f"/api/clips/{clip['id']}/labels?n=51").status_code == 422

    db.set_clip_embedding(clip["id"], None)
    pending = client.get(f"/api/clips/{clip['id']}/labels").json()
    assert pending["pending"] and pending["labels"] == []

    db.set_clip_embedding(clip["id"], np.array([0, 0.2, 1], np.float32).tobytes())
    out = client.get(f"/api/clips/{clip['id']}/labels?n=2").json()
    assert out["available"] and not out["pending"]
    assert [l["text"] for l in out["labels"]] == ["blue", "grey"]

    db.set_clip_embedding(clip["id"], np.ones(7, np.float32).tobytes())  # wrong width
    assert client.get(f"/api/clips/{clip['id']}/labels").json()["available"] is False


def test_backfill_retries_after_a_failed_probe(client, image_source, monkeypatch):
    src, _ = image_source
    db._exec("UPDATE sources SET captured_at = NULL WHERE id = ?", (src["id"],))

    def unmounted(path):
        raise OSError("drive not mounted")

    monkeypatch.setattr(media, "probe", unmounted)
    media.backfill_capture_dates()
    # Still NULL, so the next startup probes it again.
    assert db.get_source(src["id"])["captured_at"] is None
    monkeypatch.undo()
    media.backfill_capture_dates()
    assert db.get_source(src["id"])["captured_at"] == ""  # probed: a PNG has no date


def test_neighbors_endpoint_and_2d_map(client, image_source, monkeypatch):
    from server import embed_job
    import time

    deadline = time.time() + 120
    while embed_job.snapshot()["state"] == "running" and time.time() < deadline:
        time.sleep(0.1)
    monkeypatch.setattr(embed_job, "start", lambda: {})
    src, clip = image_source
    others = [client.post("/api/clips", json={"source_id": src["id"], "in_t": 0, "out_t": d}).json()
              for d in (1, 2, 3)]
    try:
        assert client.get("/api/clips/999999/neighbors").status_code == 404
        assert client.get(f"/api/clips/{clip['id']}/neighbors?n=0").status_code == 422

        # Every other clip in the test library gets a vector far from these.
        for c in client.get("/api/clips").json():
            db.set_clip_embedding(c["id"], np.array([0, 0, 1], np.float32).tobytes())
        db.set_clip_embedding(clip["id"], None)
        assert client.get(f"/api/clips/{clip['id']}/neighbors").json() == {"pending": True, "neighbors": []}

        unit = lambda v: (np.array(v, np.float32) / np.linalg.norm(v)).astype(np.float32).tobytes()
        db.set_clip_embedding(clip["id"], unit([1, 0, 0]))
        db.set_clip_embedding(others[0]["id"], unit([0.2, 1, 0]))
        db.set_clip_embedding(others[1]["id"], unit([1, 0.1, 0]))
        db.set_clip_embedding(others[2]["id"], unit([1, 0.5, 0]))
        out = client.get(f"/api/clips/{clip['id']}/neighbors?n=3").json()
        assert not out["pending"]
        assert [n["id"] for n in out["neighbors"]] == [others[1]["id"], others[2]["id"], others[0]["id"]]

        flat = client.get("/api/clips/map?method=pca&dims=2").json()
        assert flat["dims"] == 2 and flat["points"]
        assert all(p["z"] == 0 for p in flat["points"])
        assert client.get("/api/clips/map?dims=4").status_code == 400
    finally:
        for c in others:
            client.delete(f"/api/clips/{c['id']}")
