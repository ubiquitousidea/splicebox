import pytest

from server import timing


def items(*spec):
    """spec: (duration, xfade_in) pairs."""
    return [{"in_t": 1.0, "out_t": 1.0 + d, "xfade_in": x} for d, x in spec]


def test_starts_and_total_with_cuts():
    s, total = timing.starts(items((2, 0), (3, 0), (1, 0)))
    assert s == [0, 2, 5]
    assert total == 6


def test_crossfades_overlap_and_shorten():
    s, total = timing.starts(items((2, 0), (3, 1), (2, 0.5)))
    assert s == pytest.approx([0, 1, 3.5])
    assert total == pytest.approx(5.5)


def test_empty():
    assert timing.starts([]) == ([], 0.0)


def test_clamp_first_is_always_cut_and_caps_to_shorter_clip():
    its = items((2, 5), (1, 5), (4, 0.25))
    x = timing.clamp_xfades(its, fps=10)
    assert x[0] == 0
    assert x[1] == pytest.approx(1 - 0.1)          # capped by the 1 s clip
    # Clip 1 already spends 0.9 s fading in, so it has 0.1 s left; minus a frame = 0.
    assert x[2] == pytest.approx(0.0)


def test_clamp_negative():
    assert timing.clamp_xfades(items((2, 0), (2, -1)), fps=30) == [0, 0]


def test_active_alpha_across_fade():
    its = items((2, 0), (2, 1))
    s, _ = timing.starts(its)
    (only,) = timing.active(its, s, 0.5)
    assert (only.index, only.weight) == (0, 1.0)

    back, front = timing.active(its, s, 1.25)
    assert (back.index, front.index) == (0, 1)
    assert front.weight == pytest.approx(0.25)
    assert back.weight + front.weight == pytest.approx(1)
    assert front.local_t == pytest.approx(0.25)
    assert back.local_t == pytest.approx(1.25)

    (only,) = timing.active(its, s, 2.0)  # the first item ends exactly here
    assert only.index == 1


def test_active_past_end_is_empty():
    its = items((1, 0))
    s, total = timing.starts(its)
    assert timing.active(its, s, total) == []
