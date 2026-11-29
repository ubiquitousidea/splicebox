import json
import shutil
import subprocess
from pathlib import Path

import pytest

from server import timing

ROOT = Path(__file__).resolve().parent.parent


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


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_active_matches_python():
    """web/timing.js must agree with timing.py on active layers and weights."""
    its = items((2.0, 0.0), (3.0, 1.0), (2.0, 0.5), (1.5, 0.0))
    starts, total = timing.starts(its)
    js_items = [
        {"start": st, "duration": timing.item_duration(it), "xfade_in": it["xfade_in"]}
        for it, st in zip(its, starts)
    ]
    times = [-0.1, 0.0, 0.5, 1.0, 1.25, 1.999, 2.0, 3.5, 3.75, 4.0, 5.5, 6.0, total - 1e-4, total]
    script = """
      import { active } from %s;
      const items = %s;
      const times = %s;
      console.log(JSON.stringify(times.map(t => active(items, t))));
    """ % (json.dumps((ROOT / "web" / "timing.js").as_uri()),
           json.dumps(js_items),
           json.dumps(times))
    out = subprocess.run(["node", "--input-type=module", "-e", script],
                         capture_output=True, text=True, check=True).stdout
    for t, js_layers in zip(times, json.loads(out)):
        py_layers = timing.active(its, starts, t)
        assert len(js_layers) == len(py_layers), f"t={t}"
        for jl, pl in zip(js_layers, py_layers):
            assert jl["index"] == pl.index
            assert jl["localT"] == pytest.approx(pl.local_t, abs=1e-9)
            assert jl["weight"] == pytest.approx(pl.weight, abs=1e-9)
