"""SQLite persistence: source media, clips cut from it, timelines built from clips.

Layout follows picky's db.py: one module-level schema run idempotently at
startup, a short-lived connection per call, and rows handed out as dicts.
`DATA_DIR` can be redirected with SPLICEBOX_DATA (the tests do this) so a test
run never touches the real library.
"""

import bisect
import json
from contextlib import contextmanager
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DATA_DIR = Path(
    os.environ.get("SPLICEBOX_DATA")
    or Path(__file__).resolve().parent.parent / "data"
)
ORIGINALS_DIR = DATA_DIR / "originals"
PROXIES_DIR = DATA_DIR / "proxies"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = DATA_DIR / "models"
EXPORTS_DIR = DATA_DIR / "exports"
DB_PATH = DATA_DIR / "splicebox.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL CHECK (kind IN ('video', 'image')),
  name TEXT NOT NULL,
  path TEXT NOT NULL,          -- relative to DATA_DIR
  proxy_path TEXT,             -- relative to DATA_DIR; NULL = original is browser-safe
  proxy_state TEXT NOT NULL DEFAULT 'none', -- none | pending | ready | error
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  duration REAL NOT NULL,      -- seconds; 0 for images
  fps REAL NOT NULL,           -- 0 for images
  has_audio INTEGER NOT NULL DEFAULT 0,
  captured_at TEXT,            -- ISO capture time from metadata; '' = none found, NULL = not probed
  created_at TEXT NOT NULL,
  file_size INTEGER            -- bytes of the original; NULL = not measured yet
);
CREATE TABLE IF NOT EXISTS clips (
  id INTEGER PRIMARY KEY,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  name TEXT NOT NULL,
  in_t REAL NOT NULL,
  out_t REAL NOT NULL,
  thumb_path TEXT,             -- relative to DATA_DIR
  embedding BLOB,              -- float32 unit CLIP vector; NULL = not embedded yet
  created_at TEXT NOT NULL,
  review TEXT,                 -- NULL = unreviewed | kept | rejected (clip map review)
  reject_reason TEXT,          -- only when rejected; NULL = no reason given
  reviewed_at TEXT,            -- first review; orders the map's back/forward history
  favorite INTEGER NOT NULL DEFAULT 0  -- 1 = favorited (♥); independent of review
);
CREATE INDEX IF NOT EXISTS clips_source ON clips(source_id);
CREATE TABLE IF NOT EXISTS timelines (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL,
  aspect_w INTEGER NOT NULL,
  aspect_h INTEGER NOT NULL,
  height INTEGER NOT NULL,
  fps REAL NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS timeline_items (
  id INTEGER PRIMARY KEY,
  timeline_id INTEGER NOT NULL REFERENCES timelines(id) ON DELETE CASCADE,
  clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
  position INTEGER NOT NULL,
  xfade_in REAL NOT NULL DEFAULT 0  -- cross-fade with the previous item; 0 = cut
);
CREATE INDEX IF NOT EXISTS timeline_items_timeline ON timeline_items(timeline_id);
-- Crop keys hang off the timeline *item*, not the clip: the crop's aspect is
-- the timeline's, so the same clip on two timelines needs two crops.
CREATE TABLE IF NOT EXISTS crop_keys (
  id INTEGER PRIMARY KEY,
  item_id INTEGER NOT NULL REFERENCES timeline_items(id) ON DELETE CASCADE,
  t REAL NOT NULL,   -- seconds from the item's own start
  cx REAL NOT NULL,  -- centre, fraction of source width
  cy REAL NOT NULL,  -- centre, fraction of source height
  h REAL NOT NULL    -- height, fraction of source height
);
CREATE INDEX IF NOT EXISTS crop_keys_item ON crop_keys(item_id);
CREATE TABLE IF NOT EXISTS projections (
  method TEXT PRIMARY KEY,
  fingerprint TEXT NOT NULL,
  coords BLOB NOT NULL,        -- float32 (n, 3), in the order the fit was given
  created_at TEXT NOT NULL
);
-- Keyword tags. Names are normalized (see normalize_tags) before they get here.
-- A source's *effective* tags also include its clips' tags; that union is
-- computed on read (tags_for_sources), never stored.
CREATE TABLE IF NOT EXISTS tags (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS source_tags (
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
  PRIMARY KEY (source_id, tag_id)
);
CREATE TABLE IF NOT EXISTS clip_tags (
  clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
  tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
  PRIMARY KEY (clip_id, tag_id)
);
CREATE INDEX IF NOT EXISTS clip_tags_tag ON clip_tags(tag_id);
CREATE INDEX IF NOT EXISTS source_tags_tag ON source_tags(tag_id);
CREATE TABLE IF NOT EXISTS exports (
  id INTEGER PRIMARY KEY,
  timeline_id INTEGER NOT NULL REFERENCES timelines(id) ON DELETE CASCADE,
  state TEXT NOT NULL,         -- running | done | error
  done INTEGER NOT NULL DEFAULT 0,
  total INTEGER NOT NULL DEFAULT 0,
  path TEXT,
  error TEXT,
  created_at TEXT NOT NULL
);
-- Motion analysis of a video source (see motion.py), one row per sampling stride.
CREATE TABLE IF NOT EXISTS motion (
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  stride INTEGER NOT NULL,     -- a sample every `stride` frames
  version INTEGER NOT NULL,    -- motion._VERSION that computed it
  fps REAL NOT NULL,           -- sample k sits at k * stride / fps seconds
  vals BLOB NOT NULL,          -- float32 per sample, 0..1
  created_at TEXT NOT NULL,
  PRIMARY KEY (source_id, stride)
);
-- Key frames: moments found by motion peaks (peaks.py) and/or the birth of an
-- object track (detect.py), shown in the map's Frames mode. A frame is a point
-- in time, not media; a clip is cut around it by hand.
CREATE TABLE IF NOT EXISTS frames (
  id INTEGER PRIMARY KEY,
  source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  t REAL NOT NULL,             -- seconds into the source
  motion_score REAL,           -- peak prominence (log units); NULL = not a motion peak
  objects TEXT,                -- JSON list of class names of tracks born here; NULL = none
  hint_in REAL,                -- suggested clip range around t
  hint_out REAL,
  thumb_path TEXT,             -- relative to DATA_DIR; written with the embedding
  embedding BLOB,              -- float32 unit CLIP vector of this one frame
  review TEXT,                 -- NULL = unreviewed | kept | rejected (as on clips)
  reject_reason TEXT,
  reviewed_at TEXT,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS frames_source ON frames(source_id, t);
-- YOLO + ByteTrack output for a source (see detect.py), one row per source.
CREATE TABLE IF NOT EXISTS object_tracks (
  source_id INTEGER PRIMARY KEY REFERENCES sources(id) ON DELETE CASCADE,
  version INTEGER NOT NULL,    -- detect._VERSION that computed it
  params TEXT NOT NULL,        -- JSON: model, backend, fps, conf, classes
  data BLOB NOT NULL,          -- zlib-compressed JSON: {tracks, samples}
  created_at TEXT NOT NULL
);
-- Rejection reasons offered in the clip map, bound to number keys 1-9 in order.
CREATE TABLE IF NOT EXISTS reject_reasons (
  position INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


# Columns added after a table first shipped. `CREATE TABLE IF NOT EXISTS`
# leaves an existing table alone, so these are added by hand; additive only.
_ADDED_COLUMNS = [
    ("sources", "captured_at", "TEXT"),
    ("sources", "file_size", "INTEGER"),
    ("clips", "review", "TEXT"),
    ("clips", "reject_reason", "TEXT"),
    ("clips", "reviewed_at", "TEXT"),
    ("clips", "favorite", "INTEGER NOT NULL DEFAULT 0"),
]

DEFAULT_REJECT_REASONS = ["out of focus", "motion blur", "exposure problem"]
MAX_REJECT_REASONS = 9


def _add_column_if_missing(conn, table: str, col: str, decl: str) -> None:
    have = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    if col not in have:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def init() -> None:
    for d in (DATA_DIR, ORIGINALS_DIR, PROXIES_DIR, CACHE_DIR, MODELS_DIR, EXPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)
    with connect() as conn:
        # First: journal_mode can't change inside the transaction the seeding opens.
        conn.execute("PRAGMA journal_mode = WAL")
        # Seed the reasons only when the table is new, so deleted defaults stay deleted.
        fresh_reasons = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'reject_reasons'"
        ).fetchone() is None
        conn.executescript(SCHEMA)
        for table, col, decl in _ADDED_COLUMNS:
            _add_column_if_missing(conn, table, col, decl)
        if fresh_reasons:
            _write_reject_reasons(conn, DEFAULT_REJECT_REASONS)


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _one(sql: str, args=()) -> dict | None:
    with connect() as conn:
        row = conn.execute(sql, args).fetchone()
    return dict(row) if row else None


def _all(sql: str, args=()) -> list[dict]:
    with connect() as conn:
        return [dict(r) for r in conn.execute(sql, args)]


def _exec(sql: str, args=()) -> int:
    with connect() as conn:
        return conn.execute(sql, args).lastrowid


# ---------- sources ----------

def add_source(**f) -> int:
    return _exec(
        "INSERT INTO sources (kind, name, path, proxy_path, proxy_state, width, height,"
        " duration, fps, has_audio, captured_at, created_at, file_size)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (f["kind"], f["name"], f["path"], f.get("proxy_path"), f.get("proxy_state", "none"),
         f["width"], f["height"], f["duration"], f["fps"], int(f["has_audio"]),
         f.get("captured_at") or "", now(), f.get("file_size")),
    )


def get_source(source_id: int) -> dict | None:
    return _one("SELECT * FROM sources WHERE id = ?", (source_id,))


# Per-source counts of key frames: all, those flagged by a new object, reviewed.
_FRAME_COUNTS = (
    "(SELECT COUNT(*) FROM frames f WHERE f.source_id = s.id) AS frame_count,"
    " (SELECT COUNT(*) FROM frames f WHERE f.source_id = s.id AND f.objects IS NOT NULL)"
    " AS frame_object_count,"
    " (SELECT COUNT(*) FROM frames f WHERE f.source_id = s.id AND f.review IS NOT NULL)"
    " AS frame_reviewed_count"
)


def list_sources() -> list[dict]:
    return _all(
        "SELECT s.*, (SELECT COUNT(*) FROM clips c WHERE c.source_id = s.id) AS clip_count,"
        f" {_FRAME_COUNTS} FROM sources s ORDER BY s.id DESC"
    )


def frame_counts(source_id: int) -> dict:
    return _one(f"SELECT {_FRAME_COUNTS} FROM sources s WHERE s.id = ?", (source_id,)) or {}


def set_proxy(source_id: int, state: str, proxy_path: str | None = None) -> None:
    _exec(
        "UPDATE sources SET proxy_state = ?, proxy_path = COALESCE(?, proxy_path) WHERE id = ?",
        (state, proxy_path, source_id),
    )


def delete_source(source_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM sources WHERE id = ?", (source_id,))
        _prune_tags(conn)


def set_captured_at(source_id: int, value: str | None) -> None:
    _exec("UPDATE sources SET captured_at = ? WHERE id = ?", (value or "", source_id))


def set_file_size(source_id: int, size: int) -> None:
    _exec("UPDATE sources SET file_size = ? WHERE id = ?", (size, source_id))


def sources_missing_size() -> list[dict]:
    return _all("SELECT * FROM sources WHERE file_size IS NULL")


def sources_missing_capture() -> list[dict]:
    """Sources imported before capture dates were recorded (NULL, not '')."""
    return _all("SELECT * FROM sources WHERE captured_at IS NULL")


# ---------- clips ----------

_CLIP_COLS = (
    "c.id, c.source_id, c.name, c.in_t, c.out_t, c.thumb_path, c.created_at,"
    " c.embedding IS NOT NULL AS embedded, c.review, c.reject_reason, c.reviewed_at,"
    " c.favorite,"
    " s.kind, s.width, s.height, s.fps, s.has_audio, s.file_size AS source_size,"
    " s.captured_at"
)


def add_clip(source_id: int, name: str, in_t: float, out_t: float) -> int:
    return _exec(
        "INSERT INTO clips (source_id, name, in_t, out_t, created_at) VALUES (?,?,?,?,?)",
        (source_id, name, in_t, out_t, now()),
    )


def get_clip(clip_id: int) -> dict | None:
    return _one(
        f"SELECT {_CLIP_COLS} FROM clips c JOIN sources s ON s.id = c.source_id WHERE c.id = ?",
        (clip_id,),
    )


def list_clips(source_id: int | None = None) -> list[dict]:
    if source_id is None:
        return _all(f"SELECT {_CLIP_COLS} FROM clips c JOIN sources s ON s.id = c.source_id ORDER BY c.id")
    return _all(
        f"SELECT {_CLIP_COLS} FROM clips c JOIN sources s ON s.id = c.source_id"
        " WHERE c.source_id = ? ORDER BY c.in_t",
        (source_id,),
    )


def update_clip(clip_id: int, **fields) -> None:
    allowed = {"name", "in_t", "out_t", "thumb_path"}
    sets = {k: v for k, v in fields.items() if k in allowed}
    if not sets:
        return
    # A changed range changes what the clip depicts, so its vector is stale.
    stale = ", embedding = NULL" if {"in_t", "out_t"} & sets.keys() else ""
    cols = ", ".join(f"{k} = ?" for k in sets)
    _exec(f"UPDATE clips SET {cols}{stale} WHERE id = ?", (*sets.values(), clip_id))


def delete_clip(clip_id: int) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
        _prune_tags(conn)


def get_clip_embedding(clip_id: int) -> bytes | None:
    row = _one("SELECT embedding FROM clips WHERE id = ?", (clip_id,))
    return row["embedding"] if row else None


def get_clip_embeddings() -> dict[int, bytes]:
    rows = _all("SELECT id, embedding FROM clips WHERE embedding IS NOT NULL")
    return {r["id"]: r["embedding"] for r in rows}


def set_clip_embedding(clip_id: int, blob: bytes | None) -> None:
    _exec("UPDATE clips SET embedding = ? WHERE id = ?", (blob, clip_id))


def set_clip_embedding_if_range(
    clip_id: int, in_t: float, out_t: float, blob: bytes | None
) -> bool:
    with connect() as conn:
        cur = conn.execute(
            "UPDATE clips SET embedding = ? WHERE id = ? AND in_t = ? AND out_t = ?",
            (blob, clip_id, in_t, out_t),
        )
        return cur.rowcount > 0


# ---------- review (clip map) ----------

def set_clip_review(clip_id: int, review: str | None, reason: str | None = None) -> None:
    """`review` None clears the clip back to unreviewed; otherwise kept | rejected.

    `reviewed_at` is set only the first time, so changing a reason doesn't
    reorder the review history.
    """
    if review is None:
        _exec("UPDATE clips SET review = NULL, reject_reason = NULL, reviewed_at = NULL"
              " WHERE id = ?", (clip_id,))
        return
    reason = reason if review == "rejected" else None
    _exec(
        "UPDATE clips SET review = ?, reject_reason = ?,"
        " reviewed_at = COALESCE(reviewed_at, ?) WHERE id = ?",
        (review, reason, now(), clip_id),
    )


def set_clip_favorite(clip_id: int, favorite: bool) -> None:
    _exec("UPDATE clips SET favorite = ? WHERE id = ?", (int(favorite), clip_id))


def reset_kept() -> int:
    """Make kept clips unreviewed again; rejections stay."""
    with connect() as conn:
        return conn.execute(
            "UPDATE clips SET review = NULL, reviewed_at = NULL WHERE review = 'kept'"
        ).rowcount


def list_reject_reasons() -> list[str]:
    return [r["name"] for r in _all("SELECT name FROM reject_reasons ORDER BY position")]


def _write_reject_reasons(conn, names) -> list[str]:
    names = normalize_tags(names)[:MAX_REJECT_REASONS]
    conn.execute("DELETE FROM reject_reasons")
    conn.executemany("INSERT INTO reject_reasons (position, name) VALUES (?, ?)",
                     list(enumerate(names)))
    return names


def set_reject_reasons(names) -> list[str]:
    with connect() as conn:
        return _write_reject_reasons(conn, names)


# ---------- tags ----------

MAX_TAG_LEN = 64


def normalize_tags(names) -> list[str]:
    """Trimmed, whitespace-collapsed, lowercased, deduped (first wins), no empties."""
    out: list[str] = []
    for n in names:
        t = " ".join(str(n).split()).lower()[:MAX_TAG_LEN].strip()
        if t and t not in out:
            out.append(t)
    return out


def _prune_tags(conn) -> None:
    conn.execute(
        "DELETE FROM tags WHERE id NOT IN (SELECT tag_id FROM source_tags)"
        " AND id NOT IN (SELECT tag_id FROM clip_tags)"
    )


def _set_tags(link_table: str, owner_col: str, owner_id: int, names) -> list[str]:
    names = normalize_tags(names)
    with connect() as conn:
        conn.execute(f"DELETE FROM {link_table} WHERE {owner_col} = ?", (owner_id,))
        for n in names:
            conn.execute("INSERT OR IGNORE INTO tags (name) VALUES (?)", (n,))
            conn.execute(
                f"INSERT OR IGNORE INTO {link_table} ({owner_col}, tag_id)"
                " SELECT ?, id FROM tags WHERE name = ?",
                (owner_id, n),
            )
        _prune_tags(conn)
    return names


def set_source_tags(source_id: int, names) -> list[str]:
    return _set_tags("source_tags", "source_id", source_id, names)


def set_clip_tags(clip_id: int, names) -> list[str]:
    return _set_tags("clip_tags", "clip_id", clip_id, names)


def _placeholders(ids) -> str:
    return ",".join("?" * len(ids))


def tags_for_clips(clip_ids) -> dict[int, list[str]]:
    ids = list(clip_ids)
    out: dict[int, list[str]] = {i: [] for i in ids}
    if not ids:
        return out
    rows = _all(
        f"SELECT ct.clip_id, t.name FROM clip_tags ct JOIN tags t ON t.id = ct.tag_id"
        f" WHERE ct.clip_id IN ({_placeholders(ids)}) ORDER BY t.name",
        ids,
    )
    for r in rows:
        out[r["clip_id"]].append(r["name"])
    return out


def tags_for_sources(source_ids) -> dict[int, dict[str, list[str]]]:
    """Each source's own `tags`, and `clip_tags`: its clips' tags it doesn't have itself."""
    ids = list(source_ids)
    out = {i: {"tags": [], "clip_tags": []} for i in ids}
    if not ids:
        return out
    ph = _placeholders(ids)
    own = _all(
        f"SELECT st.source_id, t.name FROM source_tags st JOIN tags t ON t.id = st.tag_id"
        f" WHERE st.source_id IN ({ph}) ORDER BY t.name",
        ids,
    )
    for r in own:
        out[r["source_id"]]["tags"].append(r["name"])
    inherited = _all(
        f"SELECT DISTINCT c.source_id, t.name FROM clips c"
        f" JOIN clip_tags ct ON ct.clip_id = c.id JOIN tags t ON t.id = ct.tag_id"
        f" WHERE c.source_id IN ({ph}) ORDER BY t.name",
        ids,
    )
    for r in inherited:
        entry = out[r["source_id"]]
        if r["name"] not in entry["tags"]:
            entry["clip_tags"].append(r["name"])
    return out


def list_tags() -> list[dict]:
    return _all(
        "SELECT t.name,"
        " (SELECT COUNT(*) FROM source_tags st WHERE st.tag_id = t.id) AS sources,"
        " (SELECT COUNT(*) FROM clip_tags ct WHERE ct.tag_id = t.id) AS clips"
        " FROM tags t ORDER BY t.name"
    )


# ---------- timelines ----------

def add_timeline(name: str, aspect_w: int, aspect_h: int, height: int, fps: float) -> int:
    t = now()
    return _exec(
        "INSERT INTO timelines (name, aspect_w, aspect_h, height, fps, created_at, updated_at)"
        " VALUES (?,?,?,?,?,?,?)",
        (name, aspect_w, aspect_h, height, fps, t, t),
    )


def get_timeline(timeline_id: int) -> dict | None:
    return _one("SELECT * FROM timelines WHERE id = ?", (timeline_id,))


def list_timelines() -> list[dict]:
    return _all("SELECT * FROM timelines ORDER BY updated_at DESC")


def update_timeline(timeline_id: int, **fields) -> None:
    allowed = {"name", "aspect_w", "aspect_h", "height", "fps"}
    sets = {k: v for k, v in fields.items() if k in allowed}
    cols = ", ".join(f"{k} = ?" for k in sets)
    prefix = f"{cols}, " if cols else ""
    _exec(
        f"UPDATE timelines SET {prefix}updated_at = ? WHERE id = ?",
        (*sets.values(), now(), timeline_id),
    )


def delete_timeline(timeline_id: int) -> None:
    _exec("DELETE FROM timelines WHERE id = ?", (timeline_id,))


def get_items(timeline_id: int) -> list[dict]:
    """The timeline's items in order, each joined with its clip and source."""
    rows = _all(
        "SELECT i.id, i.clip_id, i.position, i.xfade_in, c.name, c.in_t, c.out_t,"
        " c.thumb_path, c.source_id, s.kind, s.width, s.height, s.has_audio"
        " FROM timeline_items i JOIN clips c ON c.id = i.clip_id"
        " JOIN sources s ON s.id = c.source_id"
        " WHERE i.timeline_id = ? ORDER BY i.position",
        (timeline_id,),
    )
    keys = _all(
        "SELECT k.item_id, k.t, k.cx, k.cy, k.h FROM crop_keys k"
        " JOIN timeline_items i ON i.id = k.item_id WHERE i.timeline_id = ? ORDER BY k.t",
        (timeline_id,),
    )
    by_item: dict[int, list] = {}
    for k in keys:
        by_item.setdefault(k.pop("item_id"), []).append(k)
    for r in rows:
        r["crop_keys"] = by_item.get(r["id"], [])
    return rows


def replace_items(timeline_id: int, items: list[dict]) -> None:
    """Make the timeline's item list exactly `items`, in order.

    Each entry is `{clip_id, xfade_in, id?}`. An entry carrying the `id` of an
    existing item with the same `clip_id` keeps that row (and so its crop keys);
    everything else on the timeline is deleted and new entries are inserted.
    One transaction, so a reorder never shows a half-written list.
    """
    with connect() as conn:
        existing = {
            r["id"]: r["clip_id"]
            for r in conn.execute(
                "SELECT id, clip_id FROM timeline_items WHERE timeline_id = ?",
                (timeline_id,),
            )
        }
        reused: set[int] = set()
        plan: list[tuple[int | None, dict]] = []
        for it in items:
            item_id = it.get("id")
            if (
                item_id is not None
                and item_id not in reused
                and existing.get(item_id) == it["clip_id"]
            ):
                reused.add(item_id)
                plan.append((item_id, it))
            else:
                plan.append((None, it))
        for gone in set(existing) - reused:
            conn.execute("DELETE FROM timeline_items WHERE id = ?", (gone,))
        for pos, (keep_id, it) in enumerate(plan):
            if keep_id is not None:
                conn.execute(
                    "UPDATE timeline_items SET position = ?, xfade_in = ? WHERE id = ?",
                    (pos, it["xfade_in"], keep_id),
                )
            else:
                conn.execute(
                    "INSERT INTO timeline_items (timeline_id, clip_id, position, xfade_in)"
                    " VALUES (?,?,?,?)",
                    (timeline_id, it["clip_id"], pos, it["xfade_in"]),
                )
        conn.execute("UPDATE timelines SET updated_at = ? WHERE id = ?", (now(), timeline_id))


def append_item(timeline_id: int, clip_id: int) -> int:
    """Atomically append a clip to the end of a timeline."""
    with connect() as conn:
        item_id = conn.execute(
            "INSERT INTO timeline_items (timeline_id, clip_id, position, xfade_in)"
            " VALUES (?, ?, COALESCE((SELECT MAX(position) + 1 FROM timeline_items"
            " WHERE timeline_id = ?), 0), 0.0)",
            (timeline_id, clip_id, timeline_id),
        ).lastrowid
        conn.execute("UPDATE timelines SET updated_at = ? WHERE id = ?", (now(), timeline_id))
        return item_id


def get_item(item_id: int) -> dict | None:
    return _one("SELECT * FROM timeline_items WHERE id = ?", (item_id,))


def replace_crop_keys(item_id: int, keys: list[dict]) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM crop_keys WHERE item_id = ?", (item_id,))
        conn.executemany(
            "INSERT INTO crop_keys (item_id, t, cx, cy, h) VALUES (?,?,?,?,?)",
            [(item_id, k["t"], k["cx"], k["cy"], k["h"]) for k in keys],
        )


# ---------- projections (see projection.projected) ----------

def get_projection(method: str) -> dict | None:
    return _one("SELECT fingerprint, coords FROM projections WHERE method = ?", (method,))


def set_projection(method: str, fingerprint: str, coords: bytes) -> None:
    _exec(
        "INSERT OR REPLACE INTO projections (method, fingerprint, coords, created_at)"
        " VALUES (?,?,?,?)",
        (method, fingerprint, coords, now()),
    )


# ---------- exports ----------

def add_export(timeline_id: int) -> int:
    return _exec(
        "INSERT INTO exports (timeline_id, state, created_at) VALUES (?, 'running', ?)",
        (timeline_id, now()),
    )


def update_export(export_id: int, **fields) -> None:
    allowed = {"state", "done", "total", "path", "error"}
    sets = {k: v for k, v in fields.items() if k in allowed}
    if not sets:
        return
    cols = ", ".join(f"{k} = ?" for k in sets)
    _exec(f"UPDATE exports SET {cols} WHERE id = ?", (*sets.values(), export_id))


def get_export(export_id: int) -> dict | None:
    return _one("SELECT * FROM exports WHERE id = ?", (export_id,))


def list_exports(timeline_id: int) -> list[dict]:
    return _all(
        "SELECT * FROM exports WHERE timeline_id = ? ORDER BY id DESC", (timeline_id,)
    )


# ---------- motion (see motion.py) ----------

def get_motion(source_id: int, stride: int, version: int) -> dict | None:
    return _one(
        "SELECT * FROM motion WHERE source_id = ? AND stride = ? AND version = ?",
        (source_id, stride, version),
    )


def set_motion(source_id: int, stride: int, version: int, fps: float, vals: bytes) -> None:
    _exec(
        "INSERT OR REPLACE INTO motion (source_id, stride, version, fps, vals, created_at)"
        " VALUES (?,?,?,?,?,?)",
        (source_id, stride, version, fps, vals, now()),
    )


# ---------- key frames (see frames.py) ----------

_FRAME_COLS = (
    "f.id, f.source_id, f.t, f.motion_score, f.objects, f.hint_in, f.hint_out,"
    " f.thumb_path, f.created_at, f.embedding IS NOT NULL AS embedded,"
    " f.review, f.reject_reason, f.reviewed_at,"
    " s.name AS source_name, s.kind, s.width, s.height, s.fps, s.duration AS source_duration"
)
_FRAME_FROM = "frames f JOIN sources s ON s.id = f.source_id"

# The flag column each detector owns. A frame can carry both.
FRAME_ORIGINS = {"motion": "motion_score", "object": "objects"}
# A new detection this close to an existing frame flags that frame instead.
FRAME_MERGE_S = 0.25


def get_frame(frame_id: int) -> dict | None:
    return _one(f"SELECT {_FRAME_COLS} FROM {_FRAME_FROM} WHERE f.id = ?", (frame_id,))


def list_frames(source_id: int | None = None) -> list[dict]:
    if source_id is None:
        return _all(f"SELECT {_FRAME_COLS} FROM {_FRAME_FROM} ORDER BY f.source_id, f.t")
    return _all(f"SELECT {_FRAME_COLS} FROM {_FRAME_FROM} WHERE f.source_id = ? ORDER BY f.t",
                (source_id,))


def delete_frame(frame_id: int) -> None:
    _exec("DELETE FROM frames WHERE id = ?", (frame_id,))


def get_frame_embedding(frame_id: int) -> bytes | None:
    row = _one("SELECT embedding FROM frames WHERE id = ?", (frame_id,))
    return row["embedding"] if row else None


def get_frame_embeddings() -> dict[int, bytes]:
    rows = _all("SELECT id, embedding FROM frames WHERE embedding IS NOT NULL")
    return {r["id"]: r["embedding"] for r in rows}


def frames_missing_embedding() -> list[int]:
    return [r["id"] for r in _all("SELECT id FROM frames WHERE embedding IS NULL ORDER BY source_id, t")]


def set_frame_embedding(frame_id: int, blob: bytes | None, thumb_path: str | None = None) -> None:
    _exec("UPDATE frames SET embedding = ?, thumb_path = COALESCE(?, thumb_path) WHERE id = ?",
          (blob, thumb_path, frame_id))


def set_frame_review(frame_id: int, review: str | None, reason: str | None = None) -> None:
    """Same rules as set_clip_review."""
    if review is None:
        _exec("UPDATE frames SET review = NULL, reject_reason = NULL, reviewed_at = NULL"
              " WHERE id = ?", (frame_id,))
        return
    reason = reason if review == "rejected" else None
    _exec(
        "UPDATE frames SET review = ?, reject_reason = ?,"
        " reviewed_at = COALESCE(reviewed_at, ?) WHERE id = ?",
        (review, reason, now(), frame_id),
    )


def reset_kept_frames() -> int:
    with connect() as conn:
        return conn.execute(
            "UPDATE frames SET review = NULL, reviewed_at = NULL WHERE review = 'kept'"
        ).rowcount


def merge_frames(source_id: int, origin: str, rows: list[dict]) -> dict:
    """Make `rows` (`{t, value, hint_in, hint_out}`) this source's `origin` frames.

    One transaction. Unreviewed frames flagged only by `origin` are deleted;
    unreviewed frames that also carry the other flag just lose this one.
    Reviewed frames keep everything: a verdict is never thrown away. Each new
    row then flags the nearest frame within FRAME_MERGE_S, or becomes a new
    frame. `value` is the score (motion) or class-name list (object).

    Returns counts and the thumbnails of deleted frames, for the caller to unlink.
    """
    col = FRAME_ORIGINS[origin]
    other = next(c for o, c in FRAME_ORIGINS.items() if o != origin)

    with connect() as conn:
        existing = [dict(r) for r in conn.execute(
            f"SELECT id, t, review, thumb_path, {col} AS mine, {other} AS theirs"
            " FROM frames WHERE source_id = ? ORDER BY t", (source_id,))]
        removed, thumbs = 0, []
        keep = []
        for f in existing:
            if f["mine"] is not None and f["review"] is None:
                if f["theirs"] is None:
                    conn.execute("DELETE FROM frames WHERE id = ?", (f["id"],))
                    removed += 1
                    if f["thumb_path"]:
                        thumbs.append(f["thumb_path"])
                    continue
                conn.execute(f"UPDATE frames SET {col} = NULL WHERE id = ?", (f["id"],))
            keep.append(f)
        times = [f["t"] for f in keep]
        added = flagged = 0
        stamp = now()
        for r in sorted(rows, key=lambda r: r["t"]):
            value = json.dumps(r["value"]) if origin == "object" else r["value"]
            k = bisect.bisect_left(times, r["t"])
            near = [i for i in (k - 1, k) if 0 <= i < len(times)
                    and abs(times[i] - r["t"]) <= FRAME_MERGE_S]
            if near:
                f = keep[min(near, key=lambda i: abs(times[i] - r["t"]))]
                conn.execute(
                    f"UPDATE frames SET {col} = ?, hint_in = COALESCE(hint_in, ?),"
                    " hint_out = COALESCE(hint_out, ?) WHERE id = ?",
                    (value, r.get("hint_in"), r.get("hint_out"), f["id"]))
                flagged += 1
                continue
            fid = conn.execute(
                f"INSERT INTO frames (source_id, t, {col}, hint_in, hint_out, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (source_id, r["t"], value, r.get("hint_in"), r.get("hint_out"), stamp)).lastrowid
            keep.insert(k, {"id": fid, "t": r["t"]})
            times.insert(k, r["t"])
            added += 1
    return {"added": added, "flagged": flagged, "removed": removed, "removed_thumbs": thumbs}


def get_object_tracks(source_id: int, version: int) -> dict | None:
    return _one("SELECT * FROM object_tracks WHERE source_id = ? AND version = ?",
                (source_id, version))


def set_object_tracks(source_id: int, version: int, params: str, data: bytes) -> None:
    _exec(
        "INSERT OR REPLACE INTO object_tracks (source_id, version, params, data, created_at)"
        " VALUES (?,?,?,?,?)",
        (source_id, version, params, data, now()),
    )
