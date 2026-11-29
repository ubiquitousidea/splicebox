import numpy as np
import pytest

from server import db, projection


@pytest.fixture(autouse=True, scope="module")
def _db():
    db.init()


def unit_vectors(n, d=512, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 30])
@pytest.mark.parametrize("method", projection.METHODS)
def test_small_libraries_project_into_unit_cube(n, method):
    coords = projection.project(unit_vectors(n), method)
    assert coords.shape == (n, 3)
    assert np.isfinite(coords).all()
    assert np.abs(coords).max() <= 1 + 1e-6


def test_fit_is_cached_by_fingerprint(monkeypatch):
    vecs = unit_vectors(12)
    ids = list(range(12))
    first, fp1 = projection.projected(vecs, ids, "tsne")

    def boom(*a, **k):
        raise AssertionError("refit despite identical input")

    monkeypatch.setattr(projection, "project", boom)
    second, fp2 = projection.projected(vecs, ids, "tsne")
    assert fp1 == fp2
    np.testing.assert_array_equal(first, second)

    monkeypatch.undo()
    _, fp3 = projection.projected(vecs, ids[:-1] + [99], "tsne")
    assert fp3 != fp1
