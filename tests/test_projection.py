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
@pytest.mark.parametrize("dims", projection.DIMS)
def test_small_libraries_project_into_unit_cube(n, method, dims):
    coords = projection.project(unit_vectors(n), method, dims)
    assert coords.shape == (n, 3)
    assert np.isfinite(coords).all()
    assert np.abs(coords).max() <= 1 + 1e-6
    if dims == 2:
        assert (coords[:, 2] == 0).all()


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


def test_2d_and_3d_fits_cache_independently(monkeypatch):
    vecs = unit_vectors(10, seed=3)
    ids = list(range(100, 110))
    three, fp3 = projection.projected(vecs, ids, "pca", 3)
    two, fp2 = projection.projected(vecs, ids, "pca", 2)
    assert fp2 != fp3
    assert (two[:, 2] == 0).all() and not (three[:, 2] == 0).all()

    def boom(*a, **k):
        raise AssertionError("refit: the 2D fit evicted the 3D one")

    monkeypatch.setattr(projection, "project", boom)
    again, _ = projection.projected(vecs, ids, "pca", 3)
    np.testing.assert_array_equal(again, three)
    again, _ = projection.projected(vecs, ids, "pca", 2)
    np.testing.assert_array_equal(again, two)


def test_nearest_clips_best_first_without_itself():
    vecs = np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0.6, 0.6, 0], [-1, 0, 0]], np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    ids = [10, 11, 12, 13, 14]
    got = projection.nearest_clips(ids, vecs, 10, 3)
    assert [i for i, _ in got] == [11, 13, 12]
    assert got[0][1] == pytest.approx(float(vecs[0] @ vecs[1]))
    assert [i for i, _ in projection.nearest_clips(ids, vecs, 10, 99)] == [11, 13, 12, 14]
    assert projection.nearest_clips([10], vecs[:1], 10, 5) == []
