"""Embedding clips off the request thread, with progress (picky's embed_job.py
pattern, over clips instead of images).

A cache warmer, not the source of truth: the map endpoint embeds anything still
missing, so a dead job only costs time. One library-wide pass with one progress
dict, because the work is idempotent — two callers wanting it done want the
same pass. Each clip commits its own vector, so killing the server loses at most
the one in flight.
"""

import threading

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


def _pending() -> list[int]:
    have = db.get_clip_embeddings()
    return [c["id"] for c in db.list_clips() if c["id"] not in have]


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
            for n, clip_id in enumerate(pending, 1):
                try:
                    embed.embed_clip(clip_id)
                except LookupError:
                    pass  # deleted mid-pass
                except media.MediaError as exc:
                    print(f"splicebox: failed to embed clip {clip_id}: {exc}")
                    failed.append(f"clip {clip_id}: {exc}")
                _set(done=n)
            with _lock:
                if not _again:
                    if failed:
                        _job.update(
                            state="error",
                            phase=None,
                            error=f"{len(failed)} clip(s) failed to embed ({failed[0]})",
                        )
                    else:
                        _job.update(state="done", phase=None)
                    return
    except Exception as exc:
        _set(state="error", phase=None, error=f"{type(exc).__name__}: {exc}")
