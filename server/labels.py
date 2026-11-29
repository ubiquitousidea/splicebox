"""Stock text phrases nearest a clip's CLIP vector, for the Clip map's
"Nearest text" list.

CLIP puts a caption and the picture it describes in the same 512-d space, so
the dot product of a clip's unit vector with a phrase's unit vector is their
cosine similarity, and the phrases with the highest cosine are the ones CLIP
thinks describe the clip best.

The phrases are a fixed vocabulary of ~850 scene and subject terms (Places365
categories plus a hand-written subject list) in `label_vectors.npz`, copied
from the sibling project picky. That project built it offline with the text
tower of the same checkpoint `embed.py` pins (Qdrant/clip-ViT-B-32, vision
revision e0c24ed…), each term averaged over seven prompt templates. Nothing
here loads a model. To change the vocabulary, edit picky's
`tools/label_words.txt`, re-run its `tools/build_label_vectors.py` and copy
the npz across.

Two caveats picky documents:
- A nearest-phrase lookup always answers with *something*, whether or not any
  phrase fits. Image-text cosines also sit in a narrow band (about 0.2–0.35),
  so read the scores comparatively rather than as confidence.
- The comparison is only meaningful in the joint space. A vector of a
  different width (a bare vision export's 768-d pooler output, say) gets None
  rather than a wrong answer.
"""

import functools
from pathlib import Path

import numpy as np

VECTORS_PATH = Path(__file__).resolve().parent / "label_vectors.npz"


@functools.lru_cache(maxsize=None)
def vocabulary() -> tuple[list[str], np.ndarray] | None:
    """`(names, unit float32 (L, D))`, or None if the file is missing or unreadable."""
    if not VECTORS_PATH.is_file():
        return None
    try:
        with np.load(VECTORS_PATH, allow_pickle=False) as data:
            names = [str(n) for n in data["names"]]
            vecs = data["vectors"].astype(np.float32)  # stored float16
    except Exception as exc:
        print(f"splicebox: ignoring unreadable {VECTORS_PATH.name}: {exc}")
        return None
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return names, vecs / np.where(norms > 0, norms, 1)


def nearest(vec: np.ndarray, n: int) -> list[tuple[str, float]] | None:
    """The `n` phrases with the highest cosine to `vec`, best first.

    None when there is no vocabulary or `vec` isn't in its space.
    """
    vocab = vocabulary()
    if vocab is None:
        return None
    names, vecs = vocab
    if vec.ndim != 1 or vec.shape[0] != vecs.shape[1]:
        return None
    norm = float(np.linalg.norm(vec))
    if norm == 0:
        return None
    scores = vecs @ (vec / norm)
    n = max(0, min(int(n), len(names)))
    top = np.argpartition(-scores, n - 1)[:n] if n else np.array([], dtype=int)
    top = top[np.argsort(-scores[top])]
    return [(names[i], float(scores[i])) for i in top]
