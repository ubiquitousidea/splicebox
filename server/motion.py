"""How much a source video moves, sampled on a grid of frames.

The measure at frame k·N is the mean absolute difference between it and the
frame just before it (k·N − 1), on a 160 px wide grayscale copy, scaled to
0–1. Comparing with the previous *frame* rather than the previous grid point
keeps values on one scale whatever N is: N only sets how dense the grid is.

One ffmpeg pass per analysis. Its `fps=` filter is the one `FrameReader` uses,
so frame index ÷ fps is the same time base export cuts on. `select` keeps only
the (k·N − 1, k·N) pairs, so a large N saves the scale and pipe work, but the
decoder still reads every frame: that floor is why this runs as a background
job. Results are cached in the `motion` table per (source, stride); the
in-memory job table only describes work in flight, so a restart reads as
"not analyzed yet" rather than as a stuck job.
"""

import math
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import db, media

# Bump when the measure changes; older cached rows then count as missing.
_VERSION = 1
MAX_STRIDE = 30
WIDTH = 160

_lock = threading.Lock()
# (source_id, stride) -> {state: queued | running | error, done, total, error}
_jobs: dict[tuple[int, int], dict] = {}
# One analysis at a time: each one is a full decode, and two at once only
# makes both late. Daemon threads, so shutdown never waits on one.
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="splicebox-motion")


def frame_size(src: dict) -> tuple[int, int]:
    h = max(2, round(WIDTH * src["height"] / src["width"] / 2) * 2)
    return WIDTH, h


def sample_count(src: dict, stride: int) -> int:
    return max(1, math.ceil(src["duration"] * src["fps"] / stride))


def _frame_indices(stride: int):
    """The source-frame index of each frame `select` lets through, in order."""
    yield 0
    k = 1
    while True:
        if stride > 1:
            yield k * stride - 1
        yield k * stride
        k += 1


def analyze(src: dict, stride: int, on_progress=None) -> np.ndarray:
    """Motion values for samples 0, N, 2N, … of `src` (sample k is at k·N/fps s)."""
    if src["kind"] != "video":
        raise ValueError("only videos can be analyzed for motion")
    w, h = frame_size(src)
    size = w * h
    total = sample_count(src, stride)
    vf = (f"fps={src['fps']},"
          f"select='not(mod(n\\,{stride}))+not(mod(n+1\\,{stride}))',"
          f"scale={w}:{h},format=gray")
    values: list[float] = []
    prev: np.ndarray | None = None
    prev_i = -1
    with tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-i", str(media.abs_path(src["path"])),
                 "-an", "-vf", vf, "-fps_mode", "passthrough",
                 "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                stdout=subprocess.PIPE, stderr=err,
            )
        except FileNotFoundError as exc:
            raise media.MediaError("ffmpeg not found; install it with `brew install ffmpeg`") from exc
        try:
            for i in _frame_indices(stride):
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                frame = np.frombuffer(buf, np.uint8).astype(np.int16)
                if i % stride == 0:
                    if prev is not None and prev_i == i - 1:
                        values.append(float(np.abs(frame - prev).mean()) / 255.0)
                    else:
                        values.append(0.0)  # frame 0: nothing before it
                    if on_progress and len(values) % 50 == 0:
                        on_progress(len(values), total)
                prev, prev_i = frame, i
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
        if proc.returncode != 0 and not values:
            err.seek(0)
            tail = err.read().decode(errors="replace").strip().splitlines()[-3:]
            raise media.MediaError(f"ffmpeg failed: {' | '.join(tail)}")
    if not values:
        raise media.MediaError("could not decode any frame")
    return np.asarray(values, np.float32)


# ---------- cached results and jobs ----------

def status(src: dict, stride: int) -> dict:
    row = db.get_motion(src["id"], stride, _VERSION)
    if row is not None:
        values = np.frombuffer(row["vals"], np.float32)
        step = stride / row["fps"]
        return {
            "state": "done", "stride": stride, "fps": row["fps"], "step": step,
            "times": [round(k * step, 4) for k in range(len(values))],
            "values": [round(float(v), 5) for v in values],
        }
    with _lock:
        job = _jobs.get((src["id"], stride))
        if job is not None:
            return {"stride": stride, **job}
    return {"state": "none", "stride": stride}


def start(src: dict, stride: int) -> dict:
    """Queue an analysis unless one is cached or already in flight."""
    if db.get_motion(src["id"], stride, _VERSION) is None:
        key = (src["id"], stride)
        with _lock:
            job = _jobs.get(key)
            if job is None or job["state"] == "error":
                _jobs[key] = {"state": "queued", "done": 0,
                              "total": sample_count(src, stride), "error": None}
                _pool.submit(_run, *key)
    return status(src, stride)


def _set(key, **fields) -> None:
    with _lock:
        if key in _jobs:
            _jobs[key].update(fields)


def _run(source_id: int, stride: int) -> None:
    key = (source_id, stride)
    try:
        src = db.get_source(source_id)
        if src is None:
            return
        _set(key, state="running")
        values = analyze(src, stride, lambda d, t: _set(key, done=d, total=t))
        if db.get_source(source_id) is not None:  # not deleted mid-run
            db.set_motion(source_id, stride, _VERSION, src["fps"], values.tobytes())
        with _lock:
            _jobs.pop(key, None)
    except Exception as exc:
        print(f"splicebox: motion analysis of source {source_id} failed: {exc}")
        _set(key, state="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        # A deleted source leaves no job behind either.
        if db.get_source(source_id) is None:
            with _lock:
                _jobs.pop(key, None)
