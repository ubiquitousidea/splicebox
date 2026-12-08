"""Embedding clips and key frames off the request thread, with progress
(picky's embed_job.py pattern, over clips instead of images).

A cache warmer, not the source of truth: the map endpoint embeds anything still
missing, so a dead job only costs time. One library-wide pass with one progress
dict, because the work is idempotent — two callers wanting it done want the
same pass. Each clip commits its own vector, so killing the server loses at most
the one in flight.
"""

import threading
from collections import deque

from . import db, embed, media

_lock = threading.Lock()
# state: idle | running | done | error ; phase: model | download | embed | None
_job = {"state": "idle", "phase": None, "done": 0, "total": 0, "error": None}
# Set when work arrives mid-pass, so the running pass loops once more instead
# of a new clip waiting for the next explicit start().
_again = False


def snapshot() -> dict:
    with _lock:
        return dict(_job)


def _set(**fields) -> None:
    with _lock:
        _job.update(fields)


def _pending() -> list[tuple[str, int]]:
    have = db.get_clip_embeddings()
    clips = [("clip", c["id"]) for c in db.list_clips() if c["id"] not in have]
    return clips + [("frame", i) for i in db.frames_missing_embedding()]


# Key-frame grabs in flight ahead of the one being embedded: each is a seek
# (~0.2 s on 4K), so overlapping them with CLIP inference roughly halves a pass
# over thousands of frames.
_PREFETCH = 6


def _grab(frame_id: int):
    frame = db.get_frame(frame_id)
    if frame is None:
        raise LookupError(f"frame {frame_id} is gone")
    return embed.grab_key_frame(frame)


def _work(pending: list[tuple[str, int]]):
    """Yield (kind, id, callable doing the embedding), prefetching frame grabs."""
    ahead: deque = deque()
    frames = iter([i for kind, i in pending if kind == "frame"])

    def top_up():
        while len(ahead) < _PREFETCH:
            i = next(frames, None)
            if i is None:
                return
            ahead.append((i, media._tile_pool.submit(_grab, i)))

    for kind, i in pending:
        if kind == "clip":
            yield kind, i, lambda i=i: embed.embed_clip(i)
            continue
        top_up()
        fid, fut = ahead.popleft()
        yield kind, fid, lambda fid=fid, fut=fut: embed.embed_frame(fid, fut.result())


def start() -> dict:
    global _again
    with _lock:
        if _job["state"] == "running":
            _again = True
            return dict(_job)
        _job.update(state="running", phase="model", done=0, total=0, error=None)
    threading.Thread(target=_run, name="splicebox-embed", daemon=True).start()
    return snapshot()


def _run() -> None:
    global _again
    try:
        embed.ensure_model(on_progress=lambda d, t: _set(phase="download", done=d, total=t or 0))
        while True:
            with _lock:
                _again = False
            pending = _pending()
            _set(phase="embed", done=0, total=len(pending))
            failed: list[str] = []
            for n, (kind, item_id, run) in enumerate(_work(pending), 1):
                try:
                    run()
                except LookupError:
                    pass  # deleted mid-pass
                except media.MediaError as exc:
                    print(f"splicebox: failed to embed {kind} {item_id}: {exc}")
                    failed.append(f"{kind} {item_id}: {exc}")
                _set(done=n)
            with _lock:
                if not _again:
                    if failed:
                        _job.update(
                            state="error",
                            phase=None,
                            error=f"{len(failed)} item(s) failed to embed ({failed[0]})",
                        )
                    else:
                        _job.update(state="done", phase=None)
                    return
    except Exception as exc:
        _set(state="error", phase=None, error=f"{type(exc).__name__}: {exc}")
