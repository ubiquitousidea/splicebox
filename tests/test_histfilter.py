"""Pure helpers of the Filter clips histograms (web/histfilter.js)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _run_js(body: str):
    script = "import * as m from %s;\n%s" % (json.dumps((ROOT / "web" / "histfilter.js").as_uri()), body)
    out = subprocess.run(["node", "--input-type=module", "-e", script],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def test_log_domain_spans_positive_values_with_padding():
    lo, hi = _run_js("console.log(JSON.stringify(m.logDomain([0, -3, 10, 1000, NaN])))")
    assert 8 < lo < 10 and 1000 < hi < 1250
    # Nothing usable, or one value: still a real interval.
    assert _run_js("console.log(JSON.stringify(m.logDomain([])))") == [1, 10]
    lo, hi = _run_js("console.log(JSON.stringify(m.logDomain([5, 5])))")
    assert lo < 5 < hi


def test_frac_round_trip_and_clamping():
    got = _run_js("""
      const d = [1, 1000];
      console.log(JSON.stringify([
        m.toFrac(1, d), m.toFrac(1000, d), m.toFrac(10 ** 1.5, d),
        m.fromFrac(0.5, d), m.fromFrac(m.toFrac(42, d), d),
        m.toFrac(0.001, d), m.toFrac(1e9, d), m.toFrac(0, d),
      ]));""")
    assert got[:3] == pytest.approx([0, 1, 0.5])
    assert got[3] == pytest.approx(10 ** 1.5)
    assert got[4] == pytest.approx(42)
    assert got[5:] == [0, 1, 0]


def test_log_counts_bins_evenly_on_a_log_axis():
    counts = _run_js("console.log(JSON.stringify(m.logCounts([1, 9, 11, 99, 101, 999, 5000], 3, [1, 1000])))")
    assert counts == [2, 2, 3]  # 5000 is past the end and lands in the last bin


def test_round_sig():
    got = _run_js("console.log(JSON.stringify([m.roundSig(123.456, 2), m.roundSig(0.04567, 2), m.roundSig(7, 2), m.roundSig(0, 2)]))")
    assert got == [120, 0.046, 7, 0]
