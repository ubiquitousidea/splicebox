"""Unit tests for DB lifecycle, checksum verification, and embed job resilience."""

import hashlib
import io
import sqlite3
import urllib.request

import numpy as np
import pytest

from server import db, embed, embed_job, media, models


@pytest.fixture(autouse=True, scope="module")
def _db():
    db.init()


def test_db_uses_wal_and_closes_connections():
    with db.connect() as conn:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode.lower() == "wal"
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_stale_embedding_write_rejected():
    src_id = db.add_source(
        kind="video", name="v.mp4", path="originals/v.mp4",
        width=320, height=240, duration=5.0, fps=30.0, has_audio=False,
    )
    try:
        clip_id = db.add_clip(src_id, "c", 0.0, 2.0)
        db.update_clip(clip_id, out_t=3.0)
        vec = np.ones(4, dtype=np.float32).tobytes()

        assert not db.set_clip_embedding_if_range(clip_id, 0.0, 2.0, vec)
        assert clip_id not in db.get_clip_embeddings()

        assert db.set_clip_embedding_if_range(clip_id, 0.0, 3.0, vec)
        assert db.get_clip_embeddings()[clip_id] == vec
    finally:
        db.delete_source(src_id)


def test_download_model_sha256_verification(tmp_path, monkeypatch):
    payload = b"fake-onnx-model-bytes"
    expected = hashlib.sha256(payload).hexdigest()

    class FakeResp(io.BytesIO):
        headers = {"Content-Length": str(len(payload))}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout=60: FakeResp(payload))

    bad_dest = tmp_path / "bad.onnx"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        models.download_model("https://example.invalid/m.onnx", bad_dest, expected_sha256="0" * 64)
    assert not bad_dest.exists()
    assert list(tmp_path.glob("*.tmp")) == []

    good_dest = tmp_path / "good.onnx"
    models.download_model("https://example.invalid/m.onnx", good_dest, expected_sha256=expected)
    assert good_dest.read_bytes() == payload


def test_embed_job_continues_past_corrupt_clip(monkeypatch):
    src_id = db.add_source(
        kind="video", name="job.mp4", path="originals/job.mp4",
        width=320, height=240, duration=5.0, fps=30.0, has_audio=False,
    )
    try:
        bad_id = db.add_clip(src_id, "bad", 0.0, 1.0)
        good_id = db.add_clip(src_id, "good", 1.0, 2.0)

        monkeypatch.setattr(embed, "ensure_model", lambda on_progress=None: None)

        def fake_embed(cid):
            if cid == bad_id:
                raise media.MediaError("corrupt frame")
            vec = np.ones(4, dtype=np.float32)
            db.set_clip_embedding(cid, vec.tobytes())
            return vec

        monkeypatch.setattr(embed, "embed_clip", fake_embed)
        embed_job._set(state="running", phase="model", done=0, total=0, error=None)
        embed_job._run()

        snap = embed_job.snapshot()
        assert snap["state"] == "error"
        assert "failed to embed" in snap["error"]
        assert good_id in db.get_clip_embeddings()
        assert bad_id not in db.get_clip_embeddings()
    finally:
        db.delete_source(src_id)
        embed_job._set(state="idle", phase=None, done=0, total=0, error=None)
