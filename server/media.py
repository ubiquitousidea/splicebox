"""Everything that touches media bytes: probing, proxies, frames, filmstrips.

All decoding goes through the ffmpeg / ffprobe binaries (see README for the
`brew install ffmpeg` prerequisite), except still images, which PIL reads
directly. ffmpeg auto-rotates phone footage on decode, so `probe` reports the
*displayed* width and height — the same frame every other function here hands
back — rather than the coded one.
"""

import io
import json
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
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
                im = ImageOps.exif_transpose(im)
                w, h = im.size
        except Exception as exc:
            raise MediaError(f"invalid image: {exc}") from exc
        return dict(kind="image", width=w, height=h, duration=0.0, fps=0.0,
                    has_audio=False, browser_safe=path.suffix.lower() in _WEB_IMAGE_EXTS)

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
                has_audio=audio is not None, browser_safe=mp4_safe or webm_safe)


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


def grab_frame(src: dict, t: float) -> Image.Image:
    """One RGB frame of a source at time `t` (ignored for images)."""
    path = abs_path(src["path"])
    if src["kind"] == "image":
        return load_image(path)
    t = max(0.0, min(t, src["duration"] - 1.0 / max(src["fps"], 1)))
    out = _run(["ffmpeg", "-v", "error", "-ss", f"{t:.4f}", "-i", str(path),
                "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]).stdout
    if not out:
        # Seeking to the very tail can land past the last decodable frame.
        out = _run(["ffmpeg", "-v", "error", "-sseof", "-0.5", "-i", str(path),
                    "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"]).stdout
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
    frame = grab_frame(src, (clip["in_t"] + clip["out_t"]) / 2)
    frame.thumbnail((THUMB_H * 4, THUMB_H))
    dest = db.CACHE_DIR / "thumbs" / f"clip_{clip['id']}.jpg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame.save(dest, quality=85)
    return rel_path(dest)


# ---------- filmstrip ----------

_strip_locks_guard = threading.Lock()
_strip_locks: dict[Path, threading.Lock] = {}


def _strip_lock_for(dest: Path) -> threading.Lock:
    with _strip_locks_guard:
        lock = _strip_locks.get(dest)
        if lock is None:
            lock = threading.Lock()
            _strip_locks[dest] = lock
        return lock


def filmstrip(src: dict, n: int) -> tuple[Path, dict]:
    """A horizontal sprite of `n` evenly spaced frames, plus its geometry.

    One ffmpeg pass (fps → scale → tile) rather than n seeks. Cached per
    (source, n); the strip is a pure function of both.
    """
    n = max(1, min(int(n), 200))
    tile_h = FILMSTRIP_H
    tile_w = max(2, round(tile_h * src["width"] / src["height"] / 2) * 2)
    dest = db.CACHE_DIR / "filmstrips" / f"{src['id']}_{n}.jpg"
    meta = {"n": n, "tile_w": tile_w, "tile_h": tile_h,
            "times": [src["duration"] * (i + 0.5) / n for i in range(n)]}
    if dest.is_file():
        return dest, meta
    with _strip_lock_for(dest):
        if dest.is_file():
            return dest, meta
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src["kind"] == "image":
            im = load_image(abs_path(src["path"])).resize((tile_w, tile_h))
            sheet = Image.new("RGB", (tile_w * n, tile_h))
            for i in range(n):
                sheet.paste(im, (i * tile_w, 0))
            tmp = dest.with_suffix(".tmp.jpg")
            try:
                sheet.save(tmp, quality=80)
                tmp.replace(dest)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            return dest, meta
        rate = n / src["duration"]
        tmp = dest.with_suffix(".tmp.jpg")
        try:
            _run(["ffmpeg", "-y", "-v", "error", "-i", str(abs_path(src["path"])),
                  "-vf", f"fps={rate:.6f}:start_time=0,scale={tile_w}:{tile_h},tile={n}x1",
                  "-frames:v", "1", "-q:v", "4", str(tmp)])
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
    """

    def __init__(self, src: dict, in_t: float, dur: float, fps: float):
        self.w, self.h = src["width"], src["height"]
        self._last: np.ndarray | None = None
        self._proc = None
        if src["kind"] == "image":
            self._last = np.asarray(load_image(abs_path(src["path"])))
            self.h, self.w = self._last.shape[:2]
            return
        self._proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-ss", f"{in_t:.4f}", "-i", str(abs_path(src["path"])),
             "-t", f"{dur:.4f}", "-an", "-vf", f"fps={fps},scale={self.w}:{self.h}",
             "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        self._size = self.w * self.h * 3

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
