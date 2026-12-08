"""Key frames: finding them (motion peaks, new objects) and the jobs that do it.

Motion peaks are cheap (numpy over the cached motion series, see peaks.py), so
they are previewed and extracted inside the request. Object detection decodes
the whole video and runs YOLO (detect.py), so it is a background job, as is the
library-wide pass that does both for every video. All of it shares one worker:
two decodes at once only make both late.

Each extraction *merges* into the `frames` table (db.merge_frames): re-running
with new settings replaces that detector's unreviewed frames and never touches
a reviewed one. New frames have no thumbnail or vector yet; embed_job does both
from one grab, and the map shows them once that lands.

Job state lives only in memory, like motion.py: a restart reads as "no job",
and anything stored stays stored.
"""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from . import db, detect, embed_job, media, motion, peaks


@dataclass
class MotionParams:
    stride: int = 5
    window: float = 1.0       # regression window, seconds
    prominence: float = 0.4   # log units
    gap: float = 2.0          # seconds between kept peaks
    max_len: float = 8.0      # longest suggested clip


@dataclass
class ObjectParams:
    fps: float = 10.0
    conf: float = 0.35
    classes: list[str] = field(default_factory=lambda: list(detect.DEFAULT_CLASSES))
    min_track: float = 0.3    # seconds a track must live to count as a new object
    reacquire: float = 1.0    # a same-class track ending this soon before is a hand-off


_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="splicebox-frames")
# source_id -> {state: queued | running | error, phase, done, total, error}
_object_jobs: dict[int, dict] = {}
_library = {"state": "idle", "phase": None, "done": 0, "total": 0, "current": None,
            "added": 0, "errors": [], "error": None}


def _unlink(thumbs: list[str]) -> None:
    for rel in thumbs:
        media.abs_path(rel).unlink(missing_ok=True)


# ---------- motion peaks ----------

def _series(src: dict, stride: int) -> tuple[np.ndarray, float] | None:
    row = db.get_motion(src["id"], stride, motion._VERSION)
    if row is None:
        return None
    return np.frombuffer(row["vals"], np.float32), stride / row["fps"]


def preview(src: dict, p: MotionParams) -> dict:
    """The peaks these settings would extract, and the slope they come from."""
    got = _series(src, p.stride)
    if got is None:
        return {"state": "none", "peaks": [], "slope": []}
    values, step = got
    found = peaks.find_peaks(values, step, duration=src["duration"], window_s=p.window,
                             min_prominence=p.prominence, min_gap_s=p.gap, max_len_s=p.max_len)
    d = peaks.analyze(values, step, p.window)["slope"] if len(values) else np.array([])
    return {"state": "done", "step": step, "peaks": found,
            "slope": [round(float(v), 4) for v in d]}


def extract_motion(src: dict, p: MotionParams) -> dict:
    got = preview(src, p)
    if got["state"] != "done":
        raise LookupError("analyze motion at this stride first")
    rows = [{"t": q["t"], "value": q["score"], "hint_in": q["hint_in"],
             "hint_out": q["hint_out"]} for q in got["peaks"]]
    out = db.merge_frames(src["id"], "motion", rows)
    _unlink(out.pop("removed_thumbs"))
    embed_job.start()
    return {**out, "found": len(rows)}


# ---------- objects ----------

def stored_tracks(source_id: int) -> dict | None:
    row = db.get_object_tracks(source_id, detect._VERSION)
    if row is None:
        return None
    return {"params": json.loads(row["params"]), **detect.unpack(row["data"])}


def _object_frames(src: dict, data: dict, p: ObjectParams) -> dict:
    rows = detect.births(data["tracks"], duration=src["duration"], min_track_s=p.min_track,
                         reacquire_s=p.reacquire)
    out = db.merge_frames(src["id"], "object", rows)
    _unlink(out.pop("removed_thumbs"))
    embed_job.start()
    return {**out, "found": len(rows)}


def _same_detection(params: dict, p: ObjectParams) -> bool:
    want = sorted(c.lower() for c in p.classes) if p.classes else None
    have = sorted(c.lower() for c in params["classes"]) if params.get("classes") else None
    return (params.get("model") == detect.model_path().name and params.get("fps") == p.fps
            and params.get("conf") == p.conf and want == have)


def _detect(src: dict, p: ObjectParams, on_phase, on_progress) -> dict:
    """Stored tracks if they match these settings, else a fresh run (stored)."""
    have = stored_tracks(src["id"])
    if have and _same_detection(have["params"], p):
        return have
    result = detect.track(src, fps=p.fps, conf=p.conf, classes=p.classes,
                          on_phase=on_phase, on_progress=on_progress)
    if db.get_source(src["id"]) is not None:  # not deleted mid-run
        db.set_object_tracks(src["id"], detect._VERSION, json.dumps(result["params"]),
                             detect.pack(result))
    return result


def object_status(source_id: int) -> dict:
    with _lock:
        job = _object_jobs.get(source_id)
        if job is not None:
            return dict(job)
    have = stored_tracks(source_id)
    if have is None:
        return {"state": "none"}
    return {"state": "done", "params": have["params"], "tracks": len(have["tracks"]),
            "births": [{"t": t["t0"], "cls": t["cls"], "t1": t["t1"]} for t in have["tracks"]]}


def start_objects(src: dict, p: ObjectParams) -> dict:
    if not detect.available():
        raise detect.Unavailable(detect.INSTALL_HINT)
    with _lock:
        job = _object_jobs.get(src["id"])
        if job is None or job["state"] == "error":
            _object_jobs[src["id"]] = {"state": "queued", "phase": None, "done": 0,
                                       "total": 0, "error": None}
            _pool.submit(_run_objects, src["id"], p)
    return object_status(src["id"])


def _set_job(source_id: int, **fields) -> None:
    with _lock:
        if source_id in _object_jobs:
            _object_jobs[source_id].update(fields)


def _run_objects(source_id: int, p: ObjectParams) -> None:
    try:
        src = db.get_source(source_id)
        if src is None:
            return
        _set_job(source_id, state="running")
        data = _detect(src, p, lambda ph: _set_job(source_id, phase=ph),
                       lambda d, t: _set_job(source_id, done=d, total=t))
        if db.get_source(source_id) is not None:
            _object_frames(src, data, p)
        with _lock:
            _object_jobs.pop(source_id, None)
    except Exception as exc:
        print(f"splicebox: object detection of source {source_id} failed: {exc}")
        _set_job(source_id, state="error", error=f"{type(exc).__name__}: {exc}")
    finally:
        if db.get_source(source_id) is None:
            with _lock:
                _object_jobs.pop(source_id, None)


# ---------- the whole library ----------

def library_status() -> dict:
    with _lock:
        return {**_library, "errors": list(_library["errors"])}


def _lib(**fields) -> None:
    with _lock:
        _library.update(fields)


def start_library(mp: MotionParams, op: ObjectParams | None) -> dict:
    """Peaks (and, with `op`, objects) for every video, one source at a time."""
    if op is not None and not detect.available():
        raise detect.Unavailable(detect.INSTALL_HINT)
    with _lock:
        if _library["state"] in ("queued", "running"):
            return {**_library, "errors": list(_library["errors"])}
        _library.update(state="queued", phase=None, done=0, total=0, current=None,
                        added=0, errors=[], error=None)
    _pool.submit(_run_library, mp, op)
    return library_status()


def _run_library(mp: MotionParams, op: ObjectParams | None) -> None:
    try:
        videos = [s for s in db.list_sources() if s["kind"] == "video"]
        _lib(state="running", total=len(videos))
        for n, src in enumerate(videos):
            _lib(current=src["name"], done=n, phase="motion")
            try:
                if _series(src, mp.stride) is None:
                    values = motion.analyze(src, mp.stride)
                    db.set_motion(src["id"], mp.stride, motion._VERSION, src["fps"], values.tobytes())
                added = extract_motion(src, mp)["added"]
                if op is not None:
                    _lib(phase="objects")
                    data = _detect(src, op, lambda ph: _lib(phase=f"objects: {ph}"), None)
                    added += _object_frames(src, data, op)["added"]
                with _lock:
                    _library["added"] += added
            except Exception as exc:
                print(f"splicebox: finding frames in {src['name']} failed: {exc}")
                with _lock:
                    _library["errors"].append(f"{src['name']}: {exc}")
        _lib(state="done", done=len(videos), current=None, phase=None)
    except Exception as exc:
        _lib(state="error", phase=None, error=f"{type(exc).__name__}: {exc}")
