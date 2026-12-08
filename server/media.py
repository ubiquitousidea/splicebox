"""Everything that touches media bytes: probing, proxies, frames, filmstrips.

All decoding goes through the ffmpeg / ffprobe binaries (see README for the
`brew install ffmpeg` prerequisite), except still images, which PIL reads
directly. ffmpeg auto-rotates phone footage on decode, so `probe` reports the
*displayed* width and height — the same frame every other function here hands
back — rather than the coded one.
"""

import io
import json
import os
import re
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from . import db

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
_WEB_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
# What Chrome/Safari/Firefox will play from a <video> without help.
_SAFE_MP4_VIDEO = {"h264", "av1"}
_SAFE_MP4_AUDIO = {"aac", "mp3", "opus"}
_SAFE_WEBM_VIDEO = {"vp8", "vp9", "av1"}
_SAFE_WEBM_AUDIO = {"opus", "vorbis"}
_SAFE_PIX = {"yuv420p", "yuvj420p"}

FILMSTRIP_H = 90
THUMB_H = 240


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    try:
        proc = subprocess.run(cmd, capture_output=True, **kw)
    except FileNotFoundError as exc:
        raise MediaError(f"{cmd[0]} not found; install it with `brew install ffmpeg`") from exc
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip().splitlines()[-3:]
        raise MediaError(f"{cmd[0]} failed: {' | '.join(tail)}")
    return proc


def abs_path(rel: str) -> Path:
    return db.DATA_DIR / rel


def rel_path(p: Path) -> str:
    return str(p.relative_to(db.DATA_DIR))


# ---------- probing ----------

def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def probe(path: Path) -> dict:
    """Facts about a file, in the shape `db.add_source` takes (minus name/path)."""
    if is_image(path):
        try:
            with Image.open(path) as im:
                captured = _exif_time(im)
                im = ImageOps.exif_transpose(im)
                w, h = im.size
        except Exception as exc:
            raise MediaError(f"invalid image: {exc}") from exc
        return dict(kind="image", width=w, height=h, duration=0.0, fps=0.0,
                    has_audio=False, captured_at=captured,
                    browser_safe=path.suffix.lower() in _WEB_IMAGE_EXTS)

    out = _run(["ffprobe", "-v", "error", "-print_format", "json",
                "-show_streams", "-show_format", str(path)]).stdout
    try:
        info = json.loads(out)
    except ValueError as exc:
        raise MediaError("could not parse ffprobe output") from exc
    streams = info.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video is None:
        raise MediaError("no video stream found")

    try:
        w, h = int(video["width"]), int(video["height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MediaError("could not determine dimensions") from exc
    if abs(_rotation(video)) in (90, 270):
        w, h = h, w

    duration = float(video.get("duration") or info.get("format", {}).get("duration") or 0)
    if duration <= 0:
        raise MediaError("could not determine duration")

    fps = _parse_rate(video.get("avg_frame_rate")) or _parse_rate(video.get("r_frame_rate")) or 30.0

    fmt_info = info.get("format", {})
    fmt = fmt_info.get("format_name", "")
    brand = (fmt_info.get("tags") or {}).get("major_brand", "").strip().lower()
    ext = path.suffix.lower()
    vcodec = video.get("codec_name")
    acodec = audio.get("codec_name") if audio is not None else None
    pix = video.get("pix_fmt")
    mp4_safe = (
        ext in {".mp4", ".m4v"}
        and "mp4" in fmt
        and brand != "qt"
        and vcodec in _SAFE_MP4_VIDEO
        and pix in _SAFE_PIX
        and (acodec is None or acodec in _SAFE_MP4_AUDIO)
    )
    webm_safe = (
        ext == ".webm"
        and "webm" in fmt
        and vcodec in _SAFE_WEBM_VIDEO
        and pix in _SAFE_PIX
        and (acodec is None or acodec in _SAFE_WEBM_AUDIO)
    )
    return dict(kind="video", width=w, height=h, duration=duration, fps=fps,
                has_audio=audio is not None, captured_at=_capture_time(info, video),
                browser_safe=mp4_safe or webm_safe)


# ---------- capture time ----------

# Containers with an unset clock write the format's epoch (1904 for
# QuickTime, 1970 for Unix); neither is a real capture date.
_MIN_CAPTURE_YEAR = 1980


def _iso_time(raw) -> str | None:
    """A metadata timestamp as ISO 8601, or None if it isn't a plausible one."""
    if not raw:
        return None
    text = str(raw).strip()
    # EXIF writes "2021:06:01 12:00:00"; give the date part ISO dashes.
    text = re.sub(r"^(\d{4}):(\d{2}):(\d{2})", r"\1-\2-\3", text)
    text = text.replace(" ", "T", 1)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    # QuickTime writes offsets as "-0700"; fromisoformat wants "-07:00" before 3.11.
    text = re.sub(r"([+-]\d{2})(\d{2})$", r"\1:\2", text)
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.year < _MIN_CAPTURE_YEAR:
        return None
    return dt.isoformat(timespec="seconds")


def _capture_time(info: dict, video: dict) -> str | None:
    """When a video was shot, from ffprobe's tags.

    Apple's `com.apple.quicktime.creationdate` carries the local offset, so it
    wins; the generic `creation_time` is (nominally) UTC.
    """
    fmt_tags = (info.get("format") or {}).get("tags") or {}
    stream_tags = video.get("tags") or {}
    for raw in (fmt_tags.get("com.apple.quicktime.creationdate"),
                fmt_tags.get("creation_time"), stream_tags.get("creation_time")):
        iso = _iso_time(raw)
        if iso:
            return iso
    return None


_EXIF_IFD = 0x8769
_DATETIME_ORIGINAL = 36867
_DATETIME = 306


def _exif_time(im: Image.Image) -> str | None:
    try:
        exif = im.getexif()
        raw = exif.get_ifd(_EXIF_IFD).get(_DATETIME_ORIGINAL) or exif.get(_DATETIME)
    except Exception:
        return None
    return _iso_time(raw)


def backfill_file_sizes() -> None:
    """Record the original's size for sources imported before sizes were stored.
    A missing file stays NULL, so the next startup tries again."""
    for src in db.sources_missing_size():
        try:
            db.set_file_size(src["id"], abs_path(src["path"]).stat().st_size)
        except OSError:
            pass


def backfill_capture_dates() -> None:
    """Probe capture times for sources imported before they were recorded."""
    for src in db.sources_missing_capture():
        try:
            captured = probe(abs_path(src["path"])).get("captured_at")
        except Exception as exc:
            # Leave it NULL so the next startup retries: the file may be on a
            # drive that isn't mounted yet. Only a successful probe stores ''.
            print(f"splicebox: no capture date for source {src['id']} yet: {exc}")
            continue
        db.set_captured_at(src["id"], captured)


def _rotation(stream: dict) -> int:
    for sd in stream.get("side_data_list", []) or []:
        if "rotation" in sd:
            return int(float(sd["rotation"]))
    tag = stream.get("tags", {}).get("rotate")
    return int(tag) if tag else 0


def _parse_rate(rate: str | None) -> float:
    if not rate or rate == "0/0":
        return 0.0
    num, _, den = rate.partition("/")
    try:
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


# ---------- proxies ----------

# One transcode at a time: they are CPU-bound, and two at once just makes both
# late. Daemon threads, so a server shutdown never waits on one.
_proxy_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="splicebox-proxy")


def queue_proxy(source_id: int) -> None:
    db.set_proxy(source_id, "pending")
    _proxy_pool.submit(_make_proxy, source_id)


def make_image_proxy(source_id: int) -> None:
    """Write a lossless PNG proxy for images browsers can't display (e.g. TIFF)."""
    src = db.get_source(source_id)
    if not src:
        return
    dest = db.PROXIES_DIR / f"{source_id}.png"
    tmp = dest.with_suffix(".tmp.png")
    try:
        im = load_image(abs_path(src["path"]))
        im.save(tmp, format="PNG")
        if db.get_source(source_id) is None:
            tmp.unlink(missing_ok=True)
            return
        tmp.replace(dest)
        db.set_proxy(source_id, "ready", rel_path(dest))
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        print(f"splicebox: image proxy for source {source_id} failed: {exc}")
        db.set_proxy(source_id, "error")


def _make_proxy(source_id: int) -> None:
    src = db.get_source(source_id)
    if not src:
        return
    dest = db.PROXIES_DIR / f"{source_id}.mp4"
    tmp = dest.with_suffix(".tmp.mp4")
    try:
        _run(["ffmpeg", "-y", "-v", "error", "-i", str(abs_path(src["path"])),
              "-map", "0:v:0", "-map", "0:a:0?",
              "-vf", "scale='trunc(min(1920,iw)/2)*2':-2",
              "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
              "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(tmp)])
        if db.get_source(source_id) is None:
            tmp.unlink(missing_ok=True)
            return
        tmp.replace(dest)
        db.set_proxy(source_id, "ready", rel_path(dest))
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        print(f"splicebox: proxy for source {source_id} failed: {exc}")
        db.set_proxy(source_id, "error")


def playable_path(src: dict) -> Path | None:
    """The file a <video> should load, or None while a needed proxy is pending."""
    if src["proxy_path"] and src["proxy_state"] == "ready":
        return abs_path(src["proxy_path"])
    if src["proxy_state"] in ("pending", "error"):
        return None
    return abs_path(src["path"])


# ---------- frames ----------

def load_image(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def grab_frame(src: dict, t: float, size: tuple[int, int] | None = None) -> Image.Image:
    """One RGB frame of a source at time `t` (ignored for images).

    `size=(w, h)` scales it on the way out; ffmpeg's `-2` keeps the aspect
    (even width), and images take it as a bounding height. The frame comes
    through the pipe as BMP: uncompressed, so a 4K frame costs a memcpy rather
    than the ~1.4 s a PNG encode does, and lossless like PNG was, so CLIP sees
    the same pixels.
    """
    path = abs_path(src["path"])
    if src["kind"] == "image":
        im = load_image(path)
        if size:
            w, h = size
            if w > 0:
                im = im.resize((w, h), Image.Resampling.BICUBIC)
            else:
                im.thumbnail((h * 8, h))
        return im
    t = max(0.0, min(t, src["duration"] - 1.0 / max(src["fps"], 1)))
    vf = ["-vf", f"scale={size[0]}:{size[1]}"] if size else []
    tail = ["-frames:v", "1", *vf, "-f", "image2pipe", "-vcodec", "bmp", "-"]
    out = _run(["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", str(path), *tail]).stdout
    if not out:
        # Seeking to the very tail can land past the last decodable frame.
        out = _run(["ffmpeg", "-v", "error", "-sseof", "-0.5", "-i", str(path), *tail]).stdout
    if not out:
        raise MediaError("could not decode frame")
    try:
        return Image.open(io.BytesIO(out)).convert("RGB")
    except Exception as exc:
        raise MediaError(f"could not decode frame: {exc}") from exc


def clip_sample_times(in_t: float, out_t: float, k: int = 8) -> list[float]:
    """K evenly spaced times inside [in, out): centres of K equal slices."""
    span = out_t - in_t
    if span < 0.5:
        return [in_t + span / 2]
    return [in_t + span * (i + 0.5) / k for i in range(k)]


def write_clip_thumb(clip: dict, src: dict) -> str:
    frame = grab_frame(src, (clip["in_t"] + clip["out_t"]) / 2,
                       (-2, min(THUMB_H, src["height"])))
    return _save_thumb(frame, f"clip_{clip['id']}.jpg")


def write_frame_thumb(frame_id: int, im: Image.Image) -> str:
    """A key frame's thumbnail, from a frame already grabbed (for its embedding)."""
    return _save_thumb(im.copy(), f"frame_{frame_id}.jpg")


def _save_thumb(im: Image.Image, name: str) -> str:
    im.thumbnail((THUMB_H * 4, THUMB_H))
    dest = db.CACHE_DIR / "thumbs" / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    im.save(dest, quality=85)
    return rel_path(dest)


# ---------- filmstrip ----------

# Shared by every filmstrip request, so a library page asking for two dozen
# card thumbnails at once runs a bounded number of ffmpeg seeks, not 24 × n.
_tile_pool = ThreadPoolExecutor(max_workers=max(2, (os.cpu_count() or 4) // 2),
                                thread_name_prefix="splicebox-tile")

_strip_locks_guard = threading.Lock()
_strip_locks: dict[Path, threading.Lock] = {}


def _strip_lock_for(dest: Path) -> threading.Lock:
    with _strip_locks_guard:
        lock = _strip_locks.get(dest)
        if lock is None:
            lock = threading.Lock()
            _strip_locks[dest] = lock
        return lock


def _tile(src: dict, t: float, size: tuple[int, int]) -> Image.Image | None:
    try:
        return grab_frame(src, t, size)
    except MediaError as exc:
        print(f"splicebox: filmstrip frame at {t:.2f}s of source {src['id']}: {exc}")
        return None


def filmstrip(src: dict, n: int, t0: float | None = None,
              t1: float | None = None) -> tuple[Path, dict]:
    """A horizontal sprite of `n` evenly spaced frames, plus its geometry.

    Tile i shows the centre of the i-th of n equal slices of [t0, t1] (the
    whole source by default; a window is clamped to it). One input seek per
    tile, in parallel. A single `fps → tile` pass looks cheaper but decodes
    every frame of the file: 50 s for an 11-minute 4K clip, against ~0.2 s per
    seek. Cached per (source, n, window); the strip is a pure function of them.
    """
    n = max(1, min(int(n), 200))
    tile_h = FILMSTRIP_H
    tile_w = max(2, round(tile_h * src["width"] / src["height"] / 2) * 2)
    whole = t0 is None and t1 is None
    a = 0.0 if t0 is None else max(0.0, min(float(t0), src["duration"]))
    b = src["duration"] if t1 is None else max(a, min(float(t1), src["duration"]))
    if not whole and a == 0.0 and b == src["duration"]:
        whole = True
    # Window strips share the `{id}_` prefix, so delete_source's glob finds them.
    name = f"{src['id']}_{n}.jpg" if whole else f"{src['id']}_{n}_{round(a * 1000)}_{round(b * 1000)}.jpg"
    dest = db.CACHE_DIR / "filmstrips" / name
    meta = {"n": n, "tile_w": tile_w, "tile_h": tile_h, "t0": a, "t1": b,
            "times": [a + (b - a) * (i + 0.5) / n for i in range(n)]}
    if dest.is_file():
        return dest, meta
    with _strip_lock_for(dest):
        if dest.is_file():
            return dest, meta
        dest.parent.mkdir(parents=True, exist_ok=True)
        sheet = Image.new("RGB", (tile_w * n, tile_h))
        if src["kind"] == "image":
            im = grab_frame(src, 0.0, (tile_w, tile_h))
            tiles = [im] * n
        else:
            tiles = list(_tile_pool.map(lambda t: _tile(src, t, (tile_w, tile_h)), meta["times"]))
            if not any(tiles):
                raise MediaError("could not decode any filmstrip frame")
            # One undecodable seek (a corrupt stretch) gets a black tile, not a failed strip.
            tiles = [im or Image.new("RGB", (tile_w, tile_h)) for im in tiles]
        for i, im in enumerate(tiles):
            if im.size != (tile_w, tile_h):
                im = im.resize((tile_w, tile_h))
            sheet.paste(im, (i * tile_w, 0))
        tmp = dest.with_suffix(".tmp.jpg")
        try:
            sheet.save(tmp, quality=80)
            tmp.replace(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    return dest, meta


# ---------- raw decode for export ----------

class FrameReader:
    """Sequential RGB frames of `[in_t, in_t + dur)` at a fixed rate.

    A video is one ffmpeg process piping rawvideo; a still image is decoded
    once and handed back for every frame. Frames past the end of the stream
    repeat the last one, so the renderer never has to special-case a source
    that is a frame short of what its probed duration promised.

    `box=(x, y, w, h)` (source pixels) and `size=(w, h)` crop and scale every
    frame before it reaches Python, so a 4K source cropped to a 1080p output
    pipes 6 MB a frame instead of 25 MB and needs no resize here at all.
    `map_rect` turns a source-pixel rect into this reader's pixels.
    """

    def __init__(self, src: dict, in_t: float, dur: float, fps: float,
                 box: tuple[int, int, int, int] | None = None,
                 size: tuple[int, int] | None = None):
        self._last: np.ndarray | None = None
        self._proc = None
        if src["kind"] == "image":
            im = load_image(abs_path(src["path"]))
            # The probed size is what crop rects are computed against.
            sw, sh = src["width"], src["height"]
            if im.size != (sw, sh):
                im = im.resize((sw, sh), Image.Resampling.BICUBIC)
        bx, by, bw, bh = box or (0, 0, src["width"], src["height"])
        self.box = (bx, by, bw, bh)
        self.w, self.h = size or (bw, bh)
        if src["kind"] == "image":
            # Once, here: resizing a 24 MP still every output frame is the slow part.
            if (bx, by, bw, bh) != (0, 0, *im.size) or (self.w, self.h) != (bw, bh):
                im = im.resize((self.w, self.h), Image.Resampling.BICUBIC,
                               box=(bx, by, bx + bw, by + bh))
            self._last = np.asarray(im)
            return
        self._proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-ss", f"{in_t:.4f}", "-i", str(abs_path(src["path"])),
             "-t", f"{dur:.4f}", "-an", "-vf",
             f"fps={fps},scale={src['width']}:{src['height']},"
             f"crop={bw}:{bh}:{bx}:{by}:exact=1,scale={self.w}:{self.h}:flags=bicubic",
             "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        self._size = self.w * self.h * 3

    def map_rect(self, x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
        bx, by, bw, bh = self.box
        sx, sy = self.w / bw, self.h / bh
        return (x - bx) * sx, (y - by) * sy, w * sx, h * sy

    def read(self) -> np.ndarray:
        if self._proc is not None:
            buf = self._proc.stdout.read(self._size)
            if len(buf) == self._size:
                self._last = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
            elif self._last is None:
                self._last = np.zeros((self.h, self.w, 3), np.uint8)
        return self._last

    def close(self) -> None:
        if self._proc is not None:
            self._proc.stdout.close()
            self._proc.kill()
            self._proc.wait()
            self._proc = None
