"""Object tracks in a video with Ultralytics YOLO + ByteTrack, and the frames
where new objects appear.

Optional: `ultralytics` (with torch) is not in requirements.txt but in
requirements-detect.txt, imported lazily, and run only when the user asks
(the Clipper's "Detect objects", or the library job with detection ticked).

Speed on Apple silicon (tuned for an M4 Pro):
- **CoreML first.** The checkpoint is exported once per input shape to an
  .mlpackage next to it in data/models; CoreML then schedules it on the Neural
  Engine and GPU. The export is `nms=False` because Ultralytics refuses to run
  pipelined (nms=True) CoreML models; NMS on a few hundred boxes in torch costs
  next to nothing. If the export or CoreML load fails, the .pt runs on MPS,
  else on the CPU. Whichever won is remembered for the process.
- **The shape follows the video**: a 16:9 source runs at 384×640 instead of
  being letterboxed into 640×640, which is ~40% fewer pixels per frame.
- **Decode stays off Python**: one ffmpeg process does `fps=` sampling and
  scales to the model's size, piping BGR frames. It runs ahead of inference
  in its own process, so the two overlap. Software decode on purpose:
  measured on an M4 Pro with 4K H.264, VideoToolbox (even scaling on the GPU
  with scale_vt) delivered 37–40 frames/s against 128 for ffmpeg's threaded
  decoder, because every full 4K frame crosses back from the GPU.

Measured there for YOLO11s + ByteTrack at 384×640: CoreML 153 frames/s, MPS
51, CPU 38. Decode is the floor, so a 1-hour video at 10 fps takes ~5 minutes.

"New object" means the birth of a ByteTrack track that then lives at least
`min_track_s` (shorter ones are flicker). Births close together share a frame.
"""

import functools
import importlib.util
import json
import math
import os
import subprocess
import tempfile
import threading
import zlib
from pathlib import Path

import numpy as np

from . import db, media

_VERSION = 1
_ENV_VAR = "SPLICEBOX_YOLO_MODEL"
DEFAULT_MODEL = "yolo11s.pt"
LONG_SIDE = 640
# COCO names that matter on a ride; the UI can change the list.
DEFAULT_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck",
                   "dog", "horse", "bird", "cat"]
INSTALL_HINT = "object detection needs `.venv/bin/pip install -r requirements-detect.txt`"


class Unavailable(RuntimeError):
    pass


# Never let Ultralytics pip-install into this venv at runtime: its CoreML export
# "auto-updates" numpy inside the running server. A missing requirement makes
# the CoreML step fail instead, and the model runs on MPS.
os.environ.setdefault("YOLO_AUTOINSTALL", "false")


def available() -> bool:
    return importlib.util.find_spec("ultralytics") is not None


def model_path() -> Path:
    name = os.environ.get(_ENV_VAR) or DEFAULT_MODEL
    p = Path(name)
    return p if p.is_absolute() or p.parent != Path(".") else db.MODELS_DIR / p


def imgsz_for(width: int, height: int) -> tuple[int, int]:
    """(h, w) for the model: long side LONG_SIDE, short side rounded up to 32."""
    if width >= height:
        return (min(LONG_SIDE, 32 * math.ceil(LONG_SIDE * height / width / 32)), LONG_SIDE)
    return (LONG_SIDE, min(LONG_SIDE, 32 * math.ceil(LONG_SIDE * width / height / 32)))


# ---------- model and backend ----------

_load_lock = threading.Lock()
_coreml_broken: set[str] = set()  # checkpoints whose CoreML export/load failed


def _device_backend() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def load(imgsz: tuple[int, int], on_phase=None):
    """A fresh YOLO model for one source (so its tracker starts empty), its
    backend name and the kwargs `track` needs."""
    if not available():
        raise Unavailable(INSTALL_HINT)
    from ultralytics import YOLO

    pt = model_path()
    pt.parent.mkdir(parents=True, exist_ok=True)
    with _load_lock:
        if str(pt) not in _coreml_broken:
            ml = pt.with_name(f"{pt.stem}_{imgsz[0]}x{imgsz[1]}.mlpackage")
            try:
                if not ml.exists():
                    if on_phase:
                        on_phase("exporting model to CoreML (one-time)")
                    out = Path(YOLO(str(pt)).export(format="coreml", imgsz=list(imgsz),
                                                    half=True, nms=False))
                    out.rename(ml)
                return YOLO(str(ml), task="detect"), "coreml", {"imgsz": list(imgsz)}
            except Exception as exc:  # no coremltools, unsupported op, …
                print(f"splicebox: CoreML unavailable for {pt.name}, using torch: {exc}")
                _coreml_broken.add(str(pt))
        device = _device_backend()
        return YOLO(str(pt)), device, {"imgsz": list(imgsz), "device": device}


# ---------- decode ----------

def _frames(src: dict, fps: float, size: tuple[int, int]):
    """(t, BGR frame) at `fps` from one ffmpeg process; size is (w, h)."""
    w, h = size
    nbytes = w * h * 3
    with tempfile.TemporaryFile() as err:
        try:
            proc = subprocess.Popen(
                ["ffmpeg", "-v", "error", "-i", str(media.abs_path(src["path"])),
                 "-an", "-sn", "-vf", f"fps={fps},scale={w}:{h}",
                 "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                stdout=subprocess.PIPE, stderr=err)
        except FileNotFoundError as exc:
            raise media.MediaError("ffmpeg not found; install it with `brew install ffmpeg`") from exc
        k = 0
        try:
            while True:
                buf = proc.stdout.read(nbytes)
                if len(buf) < nbytes:
                    break
                yield k / fps, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                k += 1
            proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
        if proc.returncode != 0 and k == 0:
            err.seek(0)
            tail = err.read().decode(errors="replace").strip().splitlines()[-3:]
            raise media.MediaError(f"ffmpeg failed: {' | '.join(tail)}")


def _decode_size(src: dict) -> tuple[int, int]:
    """(w, h) to decode at: the source's aspect, long side LONG_SIDE, even."""
    sw, sh = src["width"], src["height"]
    s = LONG_SIDE / max(sw, sh)
    return max(2, round(sw * s / 2) * 2), max(2, round(sh * s / 2) * 2)


# ---------- tracking ----------

def track(src: dict, *, fps: float = 10.0, conf: float = 0.35,
          classes: list[str] | None = None, on_progress=None, on_phase=None) -> dict:
    """Run YOLO + ByteTrack over a whole video at `fps` samples per second.

    Returns `{params, tracks: [{id, cls, t0, t1, conf, n}], samples: [[t,
    [[id, cls, conf, x0, y0, x1, y1], …]], …], names: {cls: name}}` with
    boxes as fractions of the frame. Only tracked boxes are kept (ByteTrack
    drops unconfirmed ones).
    """
    if src["kind"] != "video":
        raise ValueError("only videos can be searched for objects")
    imgsz = imgsz_for(src["width"], src["height"])
    model, backend, kw = load(imgsz, on_phase)
    names = model.names  # {index: name}
    class_ids = None
    if classes:
        wanted = {c.strip().lower() for c in classes if c.strip()}
        class_ids = sorted(i for i, n in names.items() if n.lower() in wanted)
        if not class_ids:
            raise ValueError(f"none of {sorted(wanted)} is a class this model knows")
    total = max(1, math.ceil(src["duration"] * fps))
    if on_phase:
        on_phase(f"detecting ({backend})")

    tracks: dict[int, dict] = {}
    samples = []
    size = _decode_size(src)

    n = 0
    for t, frame in _frames(src, fps, size):
        r = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=conf,
                        classes=class_ids, verbose=False, **kw)[0]
        boxes = []
        b = r.boxes
        if b is not None and b.id is not None and len(b):
            ids = b.id.int().tolist()
            cls = b.cls.int().tolist()
            cf = b.conf.tolist()
            xy = b.xyxyn.tolist()
            for tid, c, p, (x0, y0, x1, y1) in zip(ids, cls, cf, xy):
                boxes.append([tid, c, round(p, 3), round(x0, 4), round(y0, 4),
                              round(x1, 4), round(y1, 4)])
                tr = tracks.get(tid)
                if tr is None:
                    tracks[tid] = {"id": tid, "cls": names[c], "t0": t, "t1": t,
                                   "conf": p, "n": 1}
                else:
                    tr["t1"] = t
                    tr["conf"] = max(tr["conf"], p)
                    tr["n"] += 1
        samples.append([round(t, 4), boxes])
        n += 1
        if on_progress and n % 25 == 0:
            on_progress(n, total)
    if not samples:
        raise media.MediaError("could not decode any frame")
    params = {"model": model_path().name, "backend": backend, "fps": fps, "conf": conf,
              "classes": [names[i] for i in class_ids] if class_ids else None}
    used = sorted({b[1] for _, boxes in samples for b in boxes})
    return {"params": params, "tracks": sorted(tracks.values(), key=lambda t: t["t0"]),
            "samples": samples, "names": {str(i): names[i] for i in used}}


def pack(result: dict) -> bytes:
    return zlib.compress(json.dumps({k: result[k] for k in ("tracks", "samples", "names")}).encode())


def unpack(blob: bytes) -> dict:
    return json.loads(zlib.decompress(blob))


def births(tracks: list[dict], *, duration: float, min_track_s: float = 0.3,
           reacquire_s: float = 1.0, group_s: float = 0.5, pad_s: float = 0.5,
           max_len_s: float = 10.0) -> list[dict]:
    """Frames where new objects appear: `[{t, value: [class names], hint_in, hint_out}]`.

    A track counts if it lives at least `min_track_s`, and is not a hand-off:
    ByteTrack often loses an object and picks it up again under a new id, so
    a track whose class had another track end within `reacquire_s` before it
    began is taken to be that same object. (A same-class track still alive
    when it begins is a second object, and counts.) Births within `group_s`
    of the first in a group share its frame. The hint spans the group's tracks
    (first birth to last death) padded by `pad_s`, cut to `max_len_s` from the
    birth onward, since what follows the birth is what the flag is about.
    """
    long_enough = sorted((t for t in tracks if t["t1"] - t["t0"] >= min_track_s - 1e-9),
                         key=lambda t: t["t0"])
    # Each lost track explains at most one re-acquisition: the nearest one after it.
    used: set[int] = set()
    born = []
    for t in long_enough:
        lost = [o for o in long_enough
                if o is not t and id(o) not in used and o["cls"] == t["cls"]
                and o["t0"] < t["t0"] and t["t0"] - reacquire_s <= o["t1"] <= t["t0"] + 0.15]
        if lost:
            used.add(id(max(lost, key=lambda o: o["t1"])))
        else:
            born.append(t)
    out: list[dict] = []
    group: list[dict] = []

    def flush():
        if not group:
            return
        t = group[0]["t0"]
        end = max(g["t1"] for g in group)
        a = max(0.0, t - pad_s)
        b = min(duration, end + pad_s, a + max_len_s)
        out.append({"t": round(t, 4), "value": sorted({g["cls"] for g in group}),
                    "hint_in": round(a, 4), "hint_out": round(max(b, min(duration, t + pad_s)), 4)})

    for tr in born:
        if group and tr["t0"] - group[0]["t0"] > group_s:
            flush()
            group = []
        group.append(tr)
    flush()
    return out


def boxes_between(data: dict, t0: float, t1: float) -> list:
    """The stored samples with t in [t0, t1], for drawing boxes over a frame."""
    return [s for s in data["samples"] if t0 <= s[0] <= t1]
