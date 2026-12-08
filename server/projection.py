"""2D and 3D layouts of the clip library from CLIP vectors (picky's
main._project and main._projected, moved into their own module), plus the
nearest clips to a clip by CLIP cosine.

t-SNE is the default because the map is opened to see what groups with what;
PCA stays available because it is stable as the library grows. Both are guarded
for tiny libraries, where sklearn's defaults raise.

The fit is cached keyed on a fingerprint of its exact input (method, ids,
vector bytes, version), so there is no invalidation logic anywhere: any change
that could move a point changes some byte of that input.
"""

import hashlib

import numpy as np

from . import db

METHODS = ("tsne", "pca")
DIMS = (2, 3)
_VERSION = 1


def project(vectors: np.ndarray, method: str, dims: int = 3) -> np.ndarray:
    """`(n, 3)` coordinates in the unit cube. A 2D fit leaves z at 0, so every
    layout has the same shape in the cache and on the wire."""
    from sklearn.decomposition import PCA

    n = len(vectors)
    if n == 1:
        return np.zeros((1, 3), dtype=np.float32)

    if method == "tsne" and n >= 4:
        from sklearn.manifold import TSNE

        # PCA first: t-SNE on 512 raw dims is slower and noisier.
        reduced = PCA(n_components=min(50, n, vectors.shape[1])).fit_transform(vectors)
        coords = TSNE(
            n_components=dims,
            random_state=0,
            init="pca",
            # sklearn needs 0 < perplexity < n; (n-1)/3 stays legal for every n.
            perplexity=min(30.0, max(1.0, (n - 1) / 3)),
        ).fit_transform(reduced)
    else:
        components = min(dims, n, vectors.shape[1])
        coords = PCA(n_components=components).fit_transform(vectors)

    if coords.shape[1] < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))

    # Into the unit cube the frontend frames.
    coords = coords - coords.mean(axis=0)
    extent = float(np.abs(coords).max())
    return coords / extent if extent > 0 else coords


def projected(
    vectors: np.ndarray, ids: list[int], method: str, dims: int = 3, subject: str = "clips"
) -> tuple[np.ndarray, str]:
    key = hashlib.blake2b(digest_size=16)
    # Clips hash as they did before frames existed, so their cached fits survive.
    tag = "" if subject == "clips" else f"{subject}:"
    key.update(f"{_VERSION}:{tag}{method}:{dims}:".encode())
    key.update(np.asarray(ids, dtype=np.int64).tobytes())
    key.update(vectors.tobytes())
    fingerprint = key.hexdigest()

    # One cached fit per (subject, method, dims). Clips in 3D keep the bare
    # method name they were stored under before 2D and frames existed.
    slot = method if dims == 3 else f"{method}-{dims}d"
    if subject != "clips":
        slot = f"{subject}-{slot}"
    row = db.get_projection(slot)
    if row and row["fingerprint"] == fingerprint:
        coords = np.frombuffer(row["coords"], dtype=np.float32).reshape(-1, 3)
        if len(coords) == len(vectors):
            return coords, fingerprint

    coords = np.ascontiguousarray(project(vectors, method, dims), dtype=np.float32)
    db.set_projection(slot, fingerprint, coords.tobytes())
    return coords, fingerprint


def nearest_clips(
    ids: list[int], vectors: np.ndarray, clip_id: int, n: int
) -> list[tuple[int, float]]:
    """The `n` clips (or key frames) most like `clip_id` by cosine, best first,
    itself left out.

    Vectors are stored L2-normalized (embed.py), so a dot product is the
    cosine. `clip_id` must be one of `ids`.
    """
    i = ids.index(clip_id)
    scores = vectors @ vectors[i]
    scores[i] = -np.inf
    k = min(n, len(ids) - 1)
    if k <= 0:
        return []
    top = np.argpartition(-scores, k - 1)[:k]
    top = top[np.argsort(-scores[top], kind="stable")]
    return [(ids[j], float(scores[j])) for j in top]
