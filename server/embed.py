"""CLIP image embeddings via onnxruntime, and clip vectors built from them.

The image side is picky's server/embed.py, kept faithful on the two points it
documents as easy to get wrong:

- **CLIP's normalization constants, applied to 0-1 floats** (not SAM's
  ImageNet-ish 0-255 ones). The wrong ones still yield plausible-looking vectors
  whose neighbourhoods are meaningless.
- **Outputs are L2-normalized**, so the Euclidean distance PCA/t-SNE see agrees
  with CLIP's cosine similarity.

A *clip* is embedded as the normalized mean of its sampled frames' vectors:
the centroid of unit vectors points toward what the frames share, which is
what "this clip is about X" means, and renormalizing keeps it on the sphere the
projection expects.
"""

import functools
import os
from pathlib import Path

import numpy as np
from PIL import Image

from . import db, media
from .models import download_model

# Qdrant/clip-ViT-B-32-vision at a pinned revision (same weights as picky).
_HF_URL = (
    "https://huggingface.co/Qdrant/clip-ViT-B-32-vision/resolve/"
    "e0c24ed0fa57fa3e4f97f30de74c51d944036ace/model.onnx"
)
_EXPECTED_SHA256 = "c68d3d9a200ddd2a8c8a5510b576d4c94d1ae383bf8b36dd8c084f94e1fb4d63"
_ENV_VAR = "SPLICEBOX_CLIP_MODEL"
_FILENAME = "clip_vit_b32_vision.onnx"

INPUT_SIZE = 224
_PIXEL_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_PIXEL_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def model_path() -> Path:
    override = os.environ.get(_ENV_VAR)
    return Path(override) if override else db.MODELS_DIR / _FILENAME


def ensure_model(on_progress=None) -> Path:
    path = model_path()
    if path.is_file():
        return path
    if os.environ.get(_ENV_VAR):
        raise FileNotFoundError(f"{_ENV_VAR} points at missing file {path}")
    download_model(_HF_URL, path, on_progress=on_progress, expected_sha256=_EXPECTED_SHA256)
    return path


@functools.lru_cache(maxsize=None)
def _session():
    import onnxruntime  # lazy: the editor must work without it

    return onnxruntime.InferenceSession(
        str(ensure_model()), providers=["CPUExecutionProvider"]
    )


def _preprocess(im: Image.Image) -> np.ndarray:
    """Shortest side to 224, centre crop, 0-1, CLIP-normalize, NCHW."""
    if im.mode != "RGB":
        im = im.convert("RGB")
    w, h = im.size
    scale = INPUT_SIZE / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    im = im.resize((new_w, new_h), Image.Resampling.BICUBIC)
    left = (new_w - INPUT_SIZE) // 2
    top = (new_h - INPUT_SIZE) // 2
    im = im.crop((left, top, left + INPUT_SIZE, top + INPUT_SIZE))
    x = np.asarray(im, dtype=np.float32) / 255.0
    x = (x - _PIXEL_MEAN) / _PIXEL_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def _pick_output(outputs: list[np.ndarray]) -> np.ndarray:
    """The pooled vector: the only rank-2 output, narrowest if several."""
    pooled = [o for o in outputs if o.ndim == 2]
    if not pooled:
        raise RuntimeError(
            f"CLIP export returned no rank-2 output; got {[o.shape for o in outputs]}"
        )
    return min(pooled, key=lambda o: o.shape[1])


def _unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return (vec / norm if norm > 0 else vec).astype(np.float32)


def compute_embedding(im: Image.Image) -> np.ndarray:
    session = _session()
    outputs = session.run(None, {session.get_inputs()[0].name: _preprocess(im)})
    return _unit(_pick_output(outputs)[0])


def embed_clip(clip_id: int) -> np.ndarray:
    """Compute, store and return a clip's vector."""
    clip = db.get_clip(clip_id)
    if clip is None:
        raise LookupError(f"clip {clip_id} is gone")
    src = db.get_source(clip["source_id"])
    if src is None:
        raise LookupError(f"source {clip['source_id']} is gone")
    times = [0.0] if src["kind"] == "image" else media.clip_sample_times(clip["in_t"], clip["out_t"])
    vecs = [compute_embedding(media.grab_frame(src, t)) for t in times]
    vec = _unit(np.mean(vecs, axis=0))
    db.set_clip_embedding_if_range(clip_id, clip["in_t"], clip["out_t"], vec.tobytes())
    return vec


# Key frames are grabbed scaled: CLIP sees 224 px on the short side and the
# thumbnail is THUMB_H tall, so piping full 4K frames would only cost time.
FRAME_GRAB_H = 480


def grab_key_frame(frame: dict) -> Image.Image:
    """The pixels of a key frame (a `db.get_frame` row), sized for embed_frame."""
    src = db.get_source(frame["source_id"])
    if src is None:
        raise LookupError(f"source {frame['source_id']} is gone")
    return media.grab_frame(src, frame["t"], (-2, min(FRAME_GRAB_H, src["height"])))


def embed_frame(frame_id: int, im: Image.Image | None = None) -> np.ndarray:
    """Compute and store a key frame's vector and thumbnail (one grab for both).

    `im` is the frame already grabbed (the embed job prefetches them)."""
    frame = db.get_frame(frame_id)
    if frame is None:
        raise LookupError(f"frame {frame_id} is gone")
    if im is None:
        im = grab_key_frame(frame)
    vec = compute_embedding(im)
    db.set_frame_embedding(frame_id, vec.tobytes(), media.write_frame_thumb(frame_id, im))
    return vec
