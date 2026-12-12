"""splicebox HTTP API, and the static front end in web/.

Run with:  .venv/bin/uvicorn server.main:app --reload
"""

import json
import math
import shutil
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, FiniteFloat

from . import (crop, db, detect, embed_job, frames, jobs, labels, media, motion, projection,
               render, timing)

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
IMAGE_CLIP_SECONDS = 4.0


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    jobs.recover()
    media.backfill_file_sizes()  # a stat per source, so not worth a thread
    # Re-queue proxies a restart interrupted.
    for s in db.list_sources():
        if s["proxy_state"] == "pending":
            media.queue_proxy(s["id"])
    # Sources imported before capture dates were recorded get them in the background.
    threading.Thread(target=media.backfill_capture_dates,
                     name="splicebox-capture-dates", daemon=True).start()
    yield


app = FastAPI(title="splicebox", lifespan=lifespan)


def _json_safe(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"detail": _json_safe(exc.errors())})


def _404(what: str):
    raise HTTPException(404, f"{what} not found")


# ---------- sources ----------

def _source_out(s: dict, tags: dict | None = None) -> dict:
    s = dict(s)
    s.pop("path", None)
    s.pop("proxy_path", None)
    s["playable"] = s["proxy_state"] in ("none", "ready")
    s["captured_at"] = s.get("captured_at") or None  # '' = probed, none found
    t = tags or {"tags": [], "clip_tags": []}
    s["tags"], s["clip_tags"] = t["tags"], t["clip_tags"]
    return s


@app.get("/api/sources")
def list_sources():
    sources = db.list_sources()
    tags = db.tags_for_sources([s["id"] for s in sources])
    return [_source_out(s, tags[s["id"]]) for s in sources]


@app.get("/api/sources/{source_id}")
def get_source(source_id: int):
    s = db.get_source(source_id) or _404("source")
    out = _source_out(s, db.tags_for_sources([source_id])[source_id])
    out["clip_count"] = len(db.list_clips(source_id))
    out.update(db.frame_counts(source_id))
    return out


class TagsIn(BaseModel):
    tags: list[str] = Field(max_length=50)


@app.put("/api/sources/{source_id}/tags")
def put_source_tags(source_id: int, body: TagsIn):
    db.get_source(source_id) or _404("source")
    db.set_source_tags(source_id, body.tags)
    return get_source(source_id)


@app.get("/api/tags")
def list_tags():
    return db.list_tags()


@app.post("/api/sources")
def upload_sources(files: list[UploadFile]):
    created = []
    for f in files:
        name = Path(f.filename or "upload").name
        dest = db.ORIGINALS_DIR / f"{uuid.uuid4().hex}{Path(name).suffix.lower()}"
        try:
            with dest.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            info = media.probe(dest)
        except media.MediaError as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, f"{name}: {exc}")
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        safe = info.pop("browser_safe")
        source_id = db.add_source(name=name, path=media.rel_path(dest),
                                  file_size=dest.stat().st_size, **info)
        if not safe:
            if info["kind"] == "image":
                media.make_image_proxy(source_id)
            else:
                media.queue_proxy(source_id)
        if info["kind"] == "image":
            # A still has no in/out to mark, so it becomes a clip straight away.
            _create_clip(source_id, Path(name).stem, 0.0, IMAGE_CLIP_SECONDS)
        created.append(get_source(source_id))
    return created


@app.delete("/api/sources/{source_id}")
def delete_source(source_id: int):
    s = db.get_source(source_id) or _404("source")
    clips = db.list_clips(source_id)
    key_frames = db.list_frames(source_id)
    db.delete_source(source_id)
    for rel in [s["path"], s["proxy_path"], *[c["thumb_path"] for c in clips],
                *[f["thumb_path"] for f in key_frames]]:
        if rel:
            media.abs_path(rel).unlink(missing_ok=True)
    for ext in (".mp4", ".png"):
        (db.PROXIES_DIR / f"{source_id}{ext}").unlink(missing_ok=True)
    for strip in (db.CACHE_DIR / "filmstrips").glob(f"{source_id}_*.jpg"):
        strip.unlink(missing_ok=True)
    return {"ok": True}


@app.get("/api/sources/{source_id}/media")
def source_media(source_id: int):
    s = db.get_source(source_id) or _404("source")
    path = media.playable_path(s)
    if path is None:
        raise HTTPException(409, f"proxy is {s['proxy_state']}")
    if not path.is_file():
        _404("media file")
    return FileResponse(path)


@app.get("/api/sources/{source_id}/filmstrip")
def filmstrip_meta(source_id: int, n: int = 40):
    s = db.get_source(source_id) or _404("source")
    try:
        _, meta = media.filmstrip(s, n)
    except media.MediaError as exc:
        raise HTTPException(500, str(exc))
    meta["url"] = f"/api/sources/{source_id}/filmstrip.jpg?n={meta['n']}"
    return meta


@app.get("/api/sources/{source_id}/filmstrip.jpg")
def filmstrip_image(source_id: int, n: int = 40):
    s = db.get_source(source_id) or _404("source")
    try:
        path, _ = media.filmstrip(s, n)
    except media.MediaError as exc:
        raise HTTPException(500, str(exc))
    return FileResponse(path, media_type="image/jpeg")


@app.get("/api/sources/{source_id}/strip")
def strip_meta(source_id: int, t0: FiniteFloat, t1: FiniteFloat, n: int = Query(15, ge=1, le=60)):
    """A filmstrip of [t0, t1] only: the frame pane's neighbourhood strip."""
    s = db.get_source(source_id) or _404("source")
    try:
        _, meta = media.filmstrip(s, n, t0, t1)
    except media.MediaError as exc:
        raise HTTPException(500, str(exc))
    meta["url"] = (f"/api/sources/{source_id}/strip.jpg?n={meta['n']}"
                   f"&t0={meta['t0']:.4f}&t1={meta['t1']:.4f}")
    return meta


@app.get("/api/sources/{source_id}/strip.jpg")
def strip_image(source_id: int, t0: FiniteFloat, t1: FiniteFloat, n: int = Query(15, ge=1, le=60)):
    s = db.get_source(source_id) or _404("source")
    try:
        path, _ = media.filmstrip(s, n, t0, t1)
    except media.MediaError as exc:
        raise HTTPException(500, str(exc))
    return FileResponse(path, media_type="image/jpeg")


class MotionIn(BaseModel):
    stride: int = Field(ge=1, le=motion.MAX_STRIDE)


def _motion_source(source_id: int) -> dict:
    s = db.get_source(source_id) or _404("source")
    if s["kind"] != "video":
        raise HTTPException(400, "only videos can be analyzed for motion")
    return s


@app.get("/api/sources/{source_id}/motion")
def get_motion(source_id: int, stride: int = Query(ge=1, le=motion.MAX_STRIDE)):
    """Cached motion values for this stride, or the state of the job computing them."""
    return motion.status(_motion_source(source_id), stride)


@app.post("/api/sources/{source_id}/motion")
def start_motion(source_id: int, body: MotionIn):
    return motion.start(_motion_source(source_id), body.stride)


# ---------- key frames of one source (see frames.py) ----------

class PeaksIn(BaseModel):
    stride: int = Field(5, ge=1, le=motion.MAX_STRIDE)
    window: FiniteFloat = Field(1.0, gt=0, le=30)
    prominence: FiniteFloat = Field(0.4, ge=0, le=20)
    gap: FiniteFloat = Field(2.0, ge=0, le=600)
    max_len: FiniteFloat = Field(8.0, gt=0, le=600)

    def params(self) -> frames.MotionParams:
        return frames.MotionParams(**self.model_dump())


class ObjectsIn(BaseModel):
    fps: FiniteFloat = Field(10.0, gt=0, le=60)
    conf: FiniteFloat = Field(0.35, gt=0, lt=1)
    classes: list[str] = Field(default_factory=lambda: list(detect.DEFAULT_CLASSES), max_length=80)
    min_track: FiniteFloat = Field(0.3, ge=0, le=60)
    reacquire: FiniteFloat = Field(1.0, ge=0, le=60)

    def params(self) -> frames.ObjectParams:
        return frames.ObjectParams(**self.model_dump())


@app.get("/api/sources/{source_id}/peaks")
def get_peaks(source_id: int, stride: int = Query(5, ge=1, le=motion.MAX_STRIDE),
              window: FiniteFloat = Query(1.0, gt=0, le=30),
              prominence: FiniteFloat = Query(0.4, ge=0, le=20),
              gap: FiniteFloat = Query(2.0, ge=0, le=600),
              max_len: FiniteFloat = Query(8.0, gt=0, le=600)):
    """The motion peaks these settings would extract (nothing is stored)."""
    p = frames.MotionParams(stride, window, prominence, gap, max_len)
    return frames.preview(_motion_source(source_id), p)


@app.post("/api/sources/{source_id}/frames/motion")
def extract_motion_frames(source_id: int, body: PeaksIn):
    try:
        return frames.extract_motion(_motion_source(source_id), body.params())
    except LookupError as exc:
        raise HTTPException(409, str(exc))


@app.get("/api/sources/{source_id}/frames")
def source_frames(source_id: int):
    db.get_source(source_id) or _404("source")
    return _frames_out(db.list_frames(source_id))


@app.get("/api/detect/available")
def detect_available():
    return {"available": detect.available(), "hint": detect.INSTALL_HINT,
            "model": detect.model_path().name, "classes": detect.DEFAULT_CLASSES}


@app.get("/api/sources/{source_id}/objects")
def get_objects(source_id: int):
    _motion_source(source_id)
    return frames.object_status(source_id)


@app.post("/api/sources/{source_id}/objects")
def start_objects(source_id: int, body: ObjectsIn):
    """Run YOLO + ByteTrack over this video (only ever on request)."""
    try:
        return frames.start_objects(_motion_source(source_id), body.params())
    except detect.Unavailable as exc:
        raise HTTPException(409, str(exc))


@app.get("/api/sources/{source_id}/tracks")
def get_tracks(source_id: int, t0: FiniteFloat, t1: FiniteFloat):
    """Tracked boxes in [t0, t1], for drawing over a frame."""
    db.get_source(source_id) or _404("source")
    data = frames.stored_tracks(source_id)
    if data is None:
        return {"available": False, "names": {}, "samples": []}
    return {"available": True, "names": data.get("names", {}),
            "samples": detect.boxes_between(data, t0, t1)}


# ---------- clips ----------

class ClipIn(BaseModel):
    source_id: int
    in_t: FiniteFloat
    out_t: FiniteFloat
    name: str | None = None


class ClipPatch(BaseModel):
    name: str | None = None
    in_t: FiniteFloat | None = None
    out_t: FiniteFloat | None = None


def _clip_out(c: dict, tags: list[str] | None = None) -> dict:
    c = dict(c)
    c.pop("thumb_path", None)
    c["duration"] = c["out_t"] - c["in_t"]
    c["embedded"] = bool(c["embedded"])
    c["favorite"] = bool(c["favorite"])
    c["captured_at"] = c.get("captured_at") or None  # the source's; '' = none found
    c["thumb_url"] = f"/api/clips/{c['id']}/thumb.jpg"
    c["tags"] = tags if tags is not None else db.tags_for_clips([c["id"]])[c["id"]]
    return c


def _clips_out(clips: list[dict]) -> list[dict]:
    """`_clip_out` for many clips, with one tag query for all of them."""
    tags = db.tags_for_clips([c["id"] for c in clips])
    return [_clip_out(c, tags[c["id"]]) for c in clips]


def _validate_range(src: dict, in_t: float, out_t: float) -> None:
    if src["kind"] == "image":
        if not (in_t == 0 and out_t > 0):
            raise HTTPException(400, "an image clip runs from 0 to its duration")
        return
    if not (0 <= in_t < out_t <= src["duration"] + 1e-3):
        raise HTTPException(400, f"need 0 ≤ in < out ≤ {src['duration']:.3f}")


def _create_clip(source_id: int, name: str, in_t: float, out_t: float) -> dict:
    clip_id = db.add_clip(source_id, name, in_t, out_t)
    clip = db.get_clip(clip_id)
    try:
        db.update_clip(clip_id, thumb_path=media.write_clip_thumb(clip, db.get_source(source_id)))
    except media.MediaError as exc:
        print(f"splicebox: no thumbnail for clip {clip_id}: {exc}")
    embed_job.start()
    return _clip_out(db.get_clip(clip_id))


@app.get("/api/clips")
def list_clips(source_id: int | None = None):
    return _clips_out(db.list_clips(source_id))


@app.post("/api/clips")
def create_clip(body: ClipIn):
    src = db.get_source(body.source_id) or _404("source")
    _validate_range(src, body.in_t, body.out_t)
    n = len(db.list_clips(body.source_id)) + 1
    name = body.name or f"{Path(src['name']).stem} #{n}"
    return _create_clip(body.source_id, name, body.in_t, body.out_t)


@app.patch("/api/clips/{clip_id}")
def patch_clip(clip_id: int, body: ClipPatch):
    clip = db.get_clip(clip_id) or _404("clip")
    fields = body.model_dump(exclude_none=True)
    if "in_t" in fields or "out_t" in fields:
        src = db.get_source(clip["source_id"])
        in_t, out_t = fields.get("in_t", clip["in_t"]), fields.get("out_t", clip["out_t"])
        _validate_range(src, in_t, out_t)
        db.update_clip(clip_id, **fields)
        try:
            db.update_clip(clip_id, thumb_path=media.write_clip_thumb(db.get_clip(clip_id), src))
        except media.MediaError as exc:
            print(f"splicebox: no thumbnail for clip {clip_id}: {exc}")
        embed_job.start()
    else:
        db.update_clip(clip_id, **fields)
    return _clip_out(db.get_clip(clip_id))


class SplitIn(BaseModel):
    t: FiniteFloat


@app.post("/api/clips/{clip_id}/split")
def split_clip(clip_id: int, body: SplitIn):
    """Split a clip at source time `t`: the clip keeps [in, t] and a new clip
    gets [t, out] with the same tags. Both halves come back unreviewed, since
    the old verdict was about the whole clip. A favorite carries over to both,
    like tags: it is about what the clip shows, not a verdict on its range."""
    clip = db.get_clip(clip_id) or _404("clip")
    src = db.get_source(clip["source_id"])
    if src["kind"] == "image":
        raise HTTPException(400, "a still image clip can't be split")
    frame = 1 / (src["fps"] or 30)
    if not (clip["in_t"] + frame - 1e-6 <= body.t <= clip["out_t"] - frame + 1e-6):
        raise HTTPException(400, "split point must leave at least one frame on each side")
    db.update_clip(clip_id, out_t=body.t)
    db.set_clip_review(clip_id, None)
    try:
        db.update_clip(clip_id, thumb_path=media.write_clip_thumb(db.get_clip(clip_id), src))
    except media.MediaError as exc:
        print(f"splicebox: no thumbnail for clip {clip_id}: {exc}")
    second = _create_clip(clip["source_id"], f"{clip['name']} (2)", body.t, clip["out_t"])
    tags = db.tags_for_clips([clip_id])[clip_id]
    if tags:
        second["tags"] = db.set_clip_tags(second["id"], tags)
    if clip["favorite"]:
        db.set_clip_favorite(second["id"], True)
        second["favorite"] = True
    return {"first": _clip_out(db.get_clip(clip_id)), "second": second}


@app.delete("/api/clips/{clip_id}")
def delete_clip(clip_id: int):
    clip = db.get_clip(clip_id) or _404("clip")
    db.delete_clip(clip_id)
    if clip["thumb_path"]:
        media.abs_path(clip["thumb_path"]).unlink(missing_ok=True)
    return {"ok": True}


@app.put("/api/clips/{clip_id}/tags")
def put_clip_tags(clip_id: int, body: TagsIn):
    db.get_clip(clip_id) or _404("clip")
    db.set_clip_tags(clip_id, body.tags)
    return _clip_out(db.get_clip(clip_id))


class ReviewIn(BaseModel):
    review: Literal["kept", "rejected"] | None
    reason: str | None = Field(None, max_length=db.MAX_TAG_LEN)


@app.put("/api/clips/{clip_id}/review")
def put_clip_review(clip_id: int, body: ReviewIn):
    """Clip-map review state: unreviewed (null), kept, or rejected with an optional reason."""
    db.get_clip(clip_id) or _404("clip")
    reason = (db.normalize_tags([body.reason]) or [None])[0] if body.reason else None
    db.set_clip_review(clip_id, body.review, reason)
    return _clip_out(db.get_clip(clip_id))


class FavoriteIn(BaseModel):
    favorite: bool


@app.put("/api/clips/{clip_id}/favorite")
def put_clip_favorite(clip_id: int, body: FavoriteIn):
    """Favorite (♥) or unfavorite a clip."""
    db.get_clip(clip_id) or _404("clip")
    db.set_clip_favorite(clip_id, body.favorite)
    return _clip_out(db.get_clip(clip_id))


@app.post("/api/clips/review/reset")
def reset_review():
    """Make every kept clip unreviewed again. Rejections stay."""
    return {"ok": True, "cleared": db.reset_kept()}


class ReasonsIn(BaseModel):
    reasons: list[str] = Field(max_length=db.MAX_REJECT_REASONS)


@app.get("/api/reject-reasons")
def get_reject_reasons():
    return db.list_reject_reasons()


@app.put("/api/reject-reasons")
def put_reject_reasons(body: ReasonsIn):
    return db.set_reject_reasons(body.reasons)


@app.get("/api/clips/{clip_id}/labels")
def clip_labels(clip_id: int, n: int = Query(5, ge=1, le=50)):
    """The stock phrases nearest this clip's CLIP vector (see labels.py)."""
    db.get_clip(clip_id) or _404("clip")
    blob = db.get_clip_embedding(clip_id)
    if blob is None:
        embed_job.start()
        return {"available": labels.vocabulary() is not None, "pending": True, "labels": []}
    found = labels.nearest(np.frombuffer(blob, dtype=np.float32), n)
    if found is None:
        return {"available": False, "pending": False, "labels": []}
    return {"available": True, "pending": False,
            "labels": [{"text": t, "score": round(s, 4)} for t, s in found]}


@app.get("/api/clips/{clip_id}/thumb.jpg")
def clip_thumb(clip_id: int):
    clip = db.get_clip(clip_id) or _404("clip")
    if not clip["thumb_path"] or not media.abs_path(clip["thumb_path"]).is_file():
        _404("thumbnail")
    return FileResponse(media.abs_path(clip["thumb_path"]), media_type="image/jpeg")


# ---------- embedding map ----------

@app.post("/api/embed/prepare")
def embed_prepare():
    return embed_job.start()


@app.get("/api/embed/status")
def embed_status():
    return embed_job.snapshot()


@app.get("/api/clips/map")
def clip_map(method: str = "tsne", dims: int = 3):
    """Every embedded clip as a point in 2D or 3D (z is 0 in 2D).

    Clips still waiting for a vector are counted in `pending` rather than
    embedded here: on a first run that would mean downloading the model inside
    the request. The embed job is kicked instead, and the page polls it.
    """
    if method not in projection.METHODS:
        raise HTTPException(400, f"unknown method {method!r}")
    if dims not in projection.DIMS:
        raise HTTPException(400, f"dims must be one of {projection.DIMS}")
    clips = db.list_clips()
    vectors = db.get_clip_embeddings()
    done = [c for c in clips if c["id"] in vectors]
    pending = len(clips) - len(done)
    if pending:
        embed_job.start()
    if not done:
        return {"method": method, "dims": dims, "points": [], "layout": None, "pending": pending}

    stacked = np.vstack([np.frombuffer(vectors[c["id"]], dtype=np.float32) for c in done])
    coords, layout = projection.projected(stacked, [c["id"] for c in done], method, dims)
    points = []
    for out, (x, y, z) in zip(_clips_out(done), coords):
        out.update(x=float(x), y=float(y), z=float(z))
        points.append(out)
    return {"method": method, "dims": dims, "points": points, "layout": layout, "pending": pending}


@app.get("/api/clips/{clip_id}/neighbors")
def clip_neighbors(clip_id: int, n: int = Query(8, ge=1, le=50)):
    """The embedded clips most like this one by CLIP cosine, best first."""
    db.get_clip(clip_id) or _404("clip")
    return _neighbors(db.get_clip_embeddings(), clip_id, n)


# ---------- key frames: map and review ----------

def _fmt_t(t: float) -> str:
    m, sec = divmod(t, 60)
    return f"{int(m)}:{sec:05.2f}"


def _frames_out(rows: list[dict]) -> list[dict]:
    clips: dict[int, list[tuple[float, float]]] = {}
    for c in db.list_clips():
        clips.setdefault(c["source_id"], []).append((c["in_t"], c["out_t"]))
    out = []
    for f in rows:
        f = dict(f)
        f.pop("thumb_path", None)
        f["embedded"] = bool(f["embedded"])
        f["objects"] = json.loads(f["objects"]) if f["objects"] else []
        f["thumb_url"] = f"/api/frames/{f['id']}/thumb.jpg"
        f["name"] = f"{Path(f['source_name']).stem} @ {_fmt_t(f['t'])}"
        f["covered"] = any(a <= f["t"] <= b for a, b in clips.get(f["source_id"], ()))
        out.append(f)
    return out


def _frame_out(frame_id: int) -> dict:
    return _frames_out([db.get_frame(frame_id) or _404("frame")])[0]


class ExtractAllIn(BaseModel):
    motion: PeaksIn = Field(default_factory=PeaksIn)
    detect: bool = False
    objects: ObjectsIn = Field(default_factory=ObjectsIn)


@app.post("/api/frames/extract-all")
def extract_all(body: ExtractAllIn):
    """Motion peaks (and, if asked, new objects) in every video, in the background."""
    try:
        return frames.start_library(body.motion.params(),
                                    body.objects.params() if body.detect else None)
    except detect.Unavailable as exc:
        raise HTTPException(409, str(exc))


@app.get("/api/frames/extract-all")
def extract_all_status():
    return frames.library_status()


@app.get("/api/frames/map")
def frame_map(method: str = "tsne", dims: int = 3):
    """Every embedded key frame as a point, like /api/clips/map."""
    if method not in projection.METHODS:
        raise HTTPException(400, f"unknown method {method!r}")
    if dims not in projection.DIMS:
        raise HTTPException(400, f"dims must be one of {projection.DIMS}")
    rows = db.list_frames()
    vectors = db.get_frame_embeddings()
    done = [f for f in rows if f["id"] in vectors]
    pending = len(rows) - len(done)
    if pending:
        embed_job.start()
    if not done:
        return {"method": method, "dims": dims, "points": [], "layout": None, "pending": pending}
    stacked = np.vstack([np.frombuffer(vectors[f["id"]], dtype=np.float32) for f in done])
    coords, layout = projection.projected(stacked, [f["id"] for f in done], method, dims, "frames")
    points = []
    for out, (x, y, z) in zip(_frames_out(done), coords):
        out.update(x=float(x), y=float(y), z=float(z))
        points.append(out)
    return {"method": method, "dims": dims, "points": points, "layout": layout, "pending": pending}


@app.post("/api/frames/review/reset")
def reset_frame_review():
    """Make every kept frame unreviewed again. Rejections stay."""
    return {"ok": True, "cleared": db.reset_kept_frames()}


@app.get("/api/frames/{frame_id}")
def get_frame(frame_id: int):
    return _frame_out(frame_id)


@app.delete("/api/frames/{frame_id}")
def delete_frame(frame_id: int):
    f = db.get_frame(frame_id) or _404("frame")
    db.delete_frame(frame_id)
    if f["thumb_path"]:
        media.abs_path(f["thumb_path"]).unlink(missing_ok=True)
    return {"ok": True}


@app.put("/api/frames/{frame_id}/review")
def put_frame_review(frame_id: int, body: ReviewIn):
    db.get_frame(frame_id) or _404("frame")
    reason = (db.normalize_tags([body.reason]) or [None])[0] if body.reason else None
    db.set_frame_review(frame_id, body.review, reason)
    return _frame_out(frame_id)


@app.get("/api/frames/{frame_id}/thumb.jpg")
def frame_thumb(frame_id: int):
    f = db.get_frame(frame_id) or _404("frame")
    if not f["thumb_path"] or not media.abs_path(f["thumb_path"]).is_file():
        _404("thumbnail")
    return FileResponse(media.abs_path(f["thumb_path"]), media_type="image/jpeg")


@app.get("/api/frames/{frame_id}/labels")
def frame_labels(frame_id: int, n: int = Query(5, ge=1, le=50)):
    db.get_frame(frame_id) or _404("frame")
    blob = db.get_frame_embedding(frame_id)
    if blob is None:
        embed_job.start()
        return {"available": labels.vocabulary() is not None, "pending": True, "labels": []}
    found = labels.nearest(np.frombuffer(blob, dtype=np.float32), n)
    if found is None:
        return {"available": False, "pending": False, "labels": []}
    return {"available": True, "pending": False,
            "labels": [{"text": t, "score": round(s, 4)} for t, s in found]}


@app.get("/api/frames/{frame_id}/neighbors")
def frame_neighbors(frame_id: int, n: int = Query(8, ge=1, le=50)):
    db.get_frame(frame_id) or _404("frame")
    return _neighbors(db.get_frame_embeddings(), frame_id, n)


def _neighbors(vectors: dict[int, bytes], item_id: int, n: int) -> dict:
    if item_id not in vectors:
        embed_job.start()
        return {"pending": True, "neighbors": []}
    # Vectors of another width (a model change mid-library) can't be compared.
    width = len(vectors[item_id])
    ids = [i for i, b in vectors.items() if len(b) == width]
    stacked = np.vstack([np.frombuffer(vectors[i], dtype=np.float32) for i in ids])
    found = projection.nearest_clips(ids, stacked, item_id, n)
    return {"pending": False, "neighbors": [{"id": i, "score": round(s, 4)} for i, s in found]}


# ---------- timelines ----------

class TimelineIn(BaseModel):
    name: str = "Untitled"
    aspect_w: int = Field(16, gt=0)
    aspect_h: int = Field(9, gt=0)
    height: int = Field(1080, ge=16, le=4320)
    fps: FiniteFloat = Field(30, gt=0, le=120)


class TimelinePatch(BaseModel):
    name: str | None = None
    aspect_w: int | None = Field(None, gt=0)
    aspect_h: int | None = Field(None, gt=0)
    height: int | None = Field(None, ge=16, le=4320)
    fps: FiniteFloat | None = Field(None, gt=0, le=120)


class ItemIn(BaseModel):
    id: int | None = None
    clip_id: int
    xfade_in: FiniteFloat = 0.0


class ItemsIn(BaseModel):
    items: list[ItemIn]


class AppendIn(BaseModel):
    clip_id: int


class FromClipsIn(BaseModel):
    clip_ids: list[int] = Field(min_length=1)
    name: str | None = None
    xfade: FiniteFloat = Field(0.5, ge=0)  # web/timeline.js DEFAULT_XFADE


class CropKey(BaseModel):
    t: FiniteFloat = Field(ge=0)
    cx: FiniteFloat
    cy: FiniteFloat
    h: FiniteFloat = Field(gt=0)


class CropIn(BaseModel):
    keys: list[CropKey]


def _timeline_out(timeline_id: int) -> dict:
    tl = db.get_timeline(timeline_id) or _404("timeline")
    items = db.get_items(timeline_id)
    for it, x in zip(items, timing.clamp_xfades(items, tl["fps"])):
        it["xfade_in"] = x
    item_starts, total = timing.starts(items)
    for it, s in zip(items, item_starts):
        it["start"] = s
        it["duration"] = timing.item_duration(it)
        it["thumb_url"] = f"/api/clips/{it['clip_id']}/thumb.jpg"
        it["media_url"] = f"/api/sources/{it['source_id']}/media"
        it.pop("thumb_path", None)
    w, h = render.output_size(tl)
    return {**tl, "width": w, "height_px": h, "items": items, "total": total}


@app.get("/api/timelines")
def list_timelines():
    return db.list_timelines()


@app.post("/api/timelines")
def create_timeline(body: TimelineIn):
    return _timeline_out(db.add_timeline(**body.model_dump()))


@app.post("/api/timelines/from-clips")
def timeline_from_clips(body: FromClipsIn):
    """A new timeline of these clips in the order they were filmed (see
    `timing.chrono_key`), with a `xfade`-second cross-fade at every join,
    clamped like any other."""
    ids = list(dict.fromkeys(body.clip_ids))
    clips = [db.get_clip(i) or _404(f"clip {i}") for i in ids]
    clips.sort(key=timing.chrono_key)
    name = (body.name or "").strip()
    if not name:
        n = sum(t["name"].startswith("Chronological") for t in db.list_timelines())
        name = f"Chronological {n + 1}"
    tl_id = db.add_timeline(**TimelineIn(name=name).model_dump())
    return _store_items(tl_id, [{"clip_id": c["id"], "xfade_in": body.xfade} for c in clips])


@app.get("/api/timelines/{timeline_id}")
def get_timeline(timeline_id: int):
    return _timeline_out(timeline_id)


@app.patch("/api/timelines/{timeline_id}")
def patch_timeline(timeline_id: int, body: TimelinePatch):
    db.get_timeline(timeline_id) or _404("timeline")
    db.update_timeline(timeline_id, **body.model_dump(exclude_none=True))
    return _timeline_out(timeline_id)


@app.delete("/api/timelines/{timeline_id}")
def delete_timeline(timeline_id: int):
    db.get_timeline(timeline_id) or _404("timeline")
    exports = db.list_exports(timeline_id)
    db.delete_timeline(timeline_id)
    for e in exports:
        if e["path"]:
            media.abs_path(e["path"]).unlink(missing_ok=True)
    return {"ok": True}


def _store_items(timeline_id: int, items: list[dict]) -> dict:
    tl = db.get_timeline(timeline_id) or _404("timeline")
    seen_ids: set[int] = set()
    clips = {}
    for it in items:
        item_id = it.get("id")
        if item_id is not None:
            if item_id in seen_ids:
                raise HTTPException(400, f"duplicate item id {item_id}")
            seen_ids.add(item_id)
        clips[it["clip_id"]] = db.get_clip(it["clip_id"]) or _404(f"clip {it['clip_id']}")
    rows = [{**it, "in_t": clips[it["clip_id"]]["in_t"], "out_t": clips[it["clip_id"]]["out_t"]}
            for it in items]
    for it, x in zip(rows, timing.clamp_xfades(rows, tl["fps"])):
        it["xfade_in"] = x
    db.replace_items(timeline_id, rows)
    return _timeline_out(timeline_id)


@app.put("/api/timelines/{timeline_id}/items")
def put_items(timeline_id: int, body: ItemsIn):
    return _store_items(timeline_id, [it.model_dump() for it in body.items])


@app.post("/api/timelines/{timeline_id}/items")
def append_item(timeline_id: int, body: AppendIn):
    db.get_timeline(timeline_id) or _404("timeline")
    db.get_clip(body.clip_id) or _404(f"clip {body.clip_id}")
    db.append_item(timeline_id, body.clip_id)
    return _timeline_out(timeline_id)


@app.put("/api/items/{item_id}/crop")
def put_crop(item_id: int, body: CropIn):
    item = db.get_item(item_id) or _404("item")
    clip = db.get_clip(item["clip_id"])
    dur = clip["out_t"] - clip["in_t"]
    keys = []
    for k in body.keys:
        if k.t > dur + 1e-6:
            raise HTTPException(400, f"key at {k.t:.3f}s is past the clip's {dur:.3f}s")
        keys.append({"t": k.t, "cx": min(max(k.cx, 0.0), 1.0),
                     "cy": min(max(k.cy, 0.0), 1.0), "h": max(k.h, crop.MIN_H)})
    db.replace_crop_keys(item_id, keys)
    db.update_timeline(item["timeline_id"])
    return _timeline_out(item["timeline_id"])


# ---------- export ----------

def _export_out(e: dict) -> dict:
    e = dict(e)
    if e["state"] == "done":
        e["download_url"] = f"/api/exports/{e['id']}/download"
    e.pop("path", None)
    return e


@app.post("/api/timelines/{timeline_id}/export")
def start_export(timeline_id: int):
    try:
        export_id = jobs.start_export(timeline_id)
    except LookupError:
        _404("timeline")
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return _export_out(db.get_export(export_id))


@app.get("/api/timelines/{timeline_id}/exports")
def list_exports(timeline_id: int):
    return [_export_out(e) for e in db.list_exports(timeline_id)]


@app.get("/api/exports/{export_id}")
def get_export(export_id: int):
    return _export_out(db.get_export(export_id) or _404("export"))


@app.get("/api/exports/{export_id}/download")
def download_export(export_id: int):
    e = db.get_export(export_id) or _404("export")
    if e["state"] != "done" or not e["path"]:
        raise HTTPException(409, f"export is {e['state']}")
    path = media.abs_path(e["path"])
    if not path.is_file():
        _404("export file")
    return FileResponse(path, media_type="video/mp4", filename=path.name)


class _WebFiles(StaticFiles):
    """The front end, revalidated on every load.

    With no Cache-Control the browser caches by heuristic, and a hard reload
    doesn't always refetch ES modules, so an edit to web/ could go unseen.
    no-cache still lets the browser keep a copy; it just checks the ETag first.
    """

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


# Last, so every /api route above wins over a same-named static file.
app.mount("/", _WebFiles(directory=WEB_DIR, html=True), name="web")
