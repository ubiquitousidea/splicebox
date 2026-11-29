"""3D layouts of the clip library from CLIP vectors (picky's main._project and
main._projected, moved into their own module).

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
_VERSION = 1


def project(vectors: np.ndarray, method: str) -> np.ndarray:
    from sklearn.decomposition import PCA

    n = len(vectors)
    if n == 1:
        return np.zeros((1, 3), dtype=np.float32)

    if method == "tsne" and n >= 4:
        from sklearn.manifold import TSNE

        # PCA first: t-SNE on 512 raw dims is slower and noisier.
        reduced = PCA(n_components=min(50, n, vectors.shape[1])).fit_transform(vectors)
        coords = TSNE(
            n_components=3,
            random_state=0,
            init="pca",
            # sklearn needs 0 < perplexity < n; (n-1)/3 stays legal for every n.
            perplexity=min(30.0, max(1.0, (n - 1) / 3)),
        ).fit_transform(reduced)
    else:
        components = min(3, n, vectors.shape[1])
        coords = PCA(n_components=components).fit_transform(vectors)

    if coords.shape[1] < 3:
        coords = np.pad(coords, ((0, 0), (0, 3 - coords.shape[1])))

    # Into the unit cube the frontend frames.
    coords = coords - coords.mean(axis=0)
    extent = float(np.abs(coords).max())
    return coords / extent if extent > 0 else coords


def projected(vectors: np.ndarray, ids: list[int], method: str) -> tuple[np.ndarray, str]:
    key = hashlib.blake2b(digest_size=16)
    key.update(f"{_VERSION}:{method}:".encode())
    key.update(np.asarray(ids, dtype=np.int64).tobytes())
    key.update(vectors.tobytes())
    fingerprint = key.hexdigest()

    row = db.get_projection(method)
    if row and row["fingerprint"] == fingerprint:
        coords = np.frombuffer(row["coords"], dtype=np.float32).reshape(-1, 3)
        if len(coords) == len(vectors):
            return coords, fingerprint

    coords = np.ascontiguousarray(project(vectors, method), dtype=np.float32)
    db.set_projection(method, fingerprint, coords.tobytes())
    return coords, fingerprint
