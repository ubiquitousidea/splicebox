import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

# Must happen before `server.db` is imported anywhere: DATA_DIR is read once.
_DATA = tempfile.mkdtemp(prefix="splicebox-test-")
os.environ["SPLICEBOX_DATA"] = _DATA

# Reuse already-downloaded CLIP weights if they're on this machine, so the slow
# embedding test can run without a 350 MB download.
_REAL_MODEL = Path(__file__).resolve().parent.parent / "data" / "models" / "clip_vit_b32_vision.onnx"
# Without them, point at a path that doesn't exist: the embed job fails fast
# with FileNotFoundError instead of downloading in the background of every run.
HAVE_MODEL = _REAL_MODEL.is_file()
os.environ.setdefault("SPLICEBOX_CLIP_MODEL",
                      str(_REAL_MODEL if HAVE_MODEL else Path(_DATA) / "no-model.onnx"))

HAVE_FFMPEG = shutil.which("ffmpeg") is not None
needs_ffmpeg = pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg not installed")


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_DATA, ignore_errors=True)


def make_video(path: Path, seconds: float, pattern: str = "testsrc2", audio: bool = True,
               size: str = "320x240", rate: int = 30) -> Path:
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
           "-i", f"{pattern}=size={size}:rate={rate}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", "sine=frequency=440"]
    cmd += ["-t", str(seconds), "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    subprocess.run(cmd + [str(path)], check=True)
    return path


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from server.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def fixtures_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("media")
