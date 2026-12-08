"""Motion peaks (server/peaks.py): the regression slope kernel and peak picking."""

import numpy as np
import pytest

from server import peaks


@pytest.mark.parametrize("m", [1, 2, 5])
def test_slope_of_a_line_is_exact(m):
    step = 0.2
    x = 3.0 + 0.7 * np.arange(40)
    d = peaks.slope(x, m, step)
    # Edge padding biases the first and last m samples; the interior is exact.
    assert np.allclose(d[m:-m], 0.7 / step)


def test_slope_matches_polyfit():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    m = 4
    d = peaks.slope(x, m)
    for i in range(m, len(x) - m, 17):
        window = x[i - m:i + m + 1]
        fit = np.polyfit(np.arange(-m, m + 1), window, 1)[0]
        assert d[i] == pytest.approx(fit)


def test_kernel_is_reversed_regression_weights():
    k = peaks.slope_kernel(2)
    assert np.allclose(k, np.array([2, 1, 0, -1, -2]) / 10)


def _bumps(centres, heights, n=600, step=0.1, width=0.6, base=0.01, noise=0.0, seed=0):
    t = np.arange(n) * step
    v = np.full(n, base)
    for c, h in zip(centres, heights):
        v += h * np.exp(-0.5 * ((t - c) / width) ** 2)
    if noise:
        v *= np.exp(np.random.default_rng(seed).normal(scale=noise, size=n))
    return v, step


def test_peaks_at_bump_centres():
    v, step = _bumps([10, 25, 45], [0.2, 0.3, 0.25], noise=0.05)
    found = peaks.find_peaks(v, step, window_s=1.0, min_prominence=0.5)
    assert [round(p["t"]) for p in found] == [10, 25, 45]
    for p in found:
        assert p["hint_in"] < p["t"] < p["hint_out"]


def test_prominence_drops_small_bumps():
    v, step = _bumps([10, 30], [0.3, 0.004])
    found = peaks.find_peaks(v, step, min_prominence=0.5)
    assert [round(p["t"]) for p in found] == [10]
    assert found[0]["score"] > 2


def test_wiggle_on_a_hump_keeps_the_hump():
    # Two close peaks on one broad hump: the higher one gets the hump's height.
    v, step = _bumps([20, 21.5], [0.3, 0.25], width=0.5)
    found = peaks.find_peaks(v, step, window_s=0.3, min_prominence=0.5, min_gap_s=0)
    best = max(found, key=lambda p: p["score"])
    assert round(best["t"]) == 20
    assert best["score"] > 2


def test_min_gap_keeps_the_stronger_peak():
    v, step = _bumps([20, 21.5], [0.3, 0.25], width=0.4)
    near = peaks.find_peaks(v, step, window_s=0.3, min_prominence=0.1, min_gap_s=0)
    assert len(near) == 2
    spaced = peaks.find_peaks(v, step, window_s=0.3, min_prominence=0.1, min_gap_s=3)
    assert [round(p["t"]) for p in spaced] == [20]


def test_hint_respects_max_len():
    v, step = _bumps([20.0], [0.3], width=5, n=400)
    (p,) = peaks.find_peaks(v, step, min_prominence=0.5, max_len_s=4)
    assert p["hint_out"] - p["hint_in"] == pytest.approx(4)
    assert p["hint_in"] <= p["t"] <= p["hint_out"]


def test_hint_stays_inside_the_source():
    v, step = _bumps([39.0], [0.3], width=0.8, n=400)
    (p,) = peaks.find_peaks(v, step, min_prominence=0.2, duration=39.5)
    assert 0 <= p["hint_in"] <= p["t"] <= p["hint_out"] <= 39.5


def test_zero_samples_are_not_pits():
    # Frame 0 and duplicated frames measure exactly 0; they must not make peaks.
    v, step = _bumps([], [], n=300, base=0.02, noise=0.05)
    v[0] = 0
    v[[50, 51, 120, 200]] = 0
    assert peaks.find_peaks(v, step, min_prominence=0.3) == []


def test_long_zero_runs_are_real_stillness():
    # A static shot decodes to identical frames: still, then moving, then still.
    v = np.zeros(300)
    v[100:140] = 0.05
    found = peaks.find_peaks(v, 0.1, min_prominence=0.5)
    assert len(found) == 1 and 9.5 <= found[0]["t"] <= 14.5


@pytest.mark.parametrize("values", [[], [0.1], [0.0, 0.0], np.zeros(100), np.full(100, 0.3)])
def test_degenerate_series(values):
    assert peaks.find_peaks(values, 0.1) == []
