"""Export jobs: one thread per export, with progress kept on the `exports` row.

The progress lives in SQLite rather than in memory so a browser polling after
a server restart still gets an answer. A job that was running when the server
died is marked as an error at startup; there is no process left to finish it.
"""

import re
import threading

from . import db, render


def recover() -> None:
    with db.connect() as conn:
        conn.execute(
            "UPDATE exports SET state = 'error', error = 'server restarted during export'"
            " WHERE state = 'running'"
        )


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "timeline"


def start_export(timeline_id: int) -> int:
    tl = db.get_timeline(timeline_id)
    if tl is None:
        raise LookupError(f"timeline {timeline_id} not found")
    render.prepare(timeline_id)  # fail fast, in the request, on an empty timeline
    export_id = db.add_export(timeline_id)
    dest = db.EXPORTS_DIR / f"{_slug(tl['name'])}_{export_id}.mp4"
    threading.Thread(
        target=_run, args=(timeline_id, export_id, dest),
        name=f"splicebox-export-{export_id}", daemon=True,
    ).start()
    return export_id


def _run(timeline_id: int, export_id: int, dest) -> None:
    try:
        render.render(
            timeline_id, dest,
            on_progress=lambda done, total: db.update_export(export_id, done=done, total=total),
        )
        db.update_export(export_id, state="done", path=str(dest.relative_to(db.DATA_DIR)))
    except Exception as exc:
        db.update_export(export_id, state="error", error=f"{type(exc).__name__}: {exc}")
