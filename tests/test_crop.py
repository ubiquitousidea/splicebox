import json
import shutil
import subprocess
from pathlib import Path

import pytest

from server import crop

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = json.loads((Path(__file__).parent / "crop_fixture.json").read_text())


@pytest.mark.parametrize("case,expected", list(zip(FIXTURE["cases"], FIXTURE["expected"])),
                         ids=[c["note"] for c in FIXTURE["cases"]])
def test_python_matches_fixture(case, expected):
    w, h = case["src"]
    got = crop.crop_at(case["keys"], case["t"], w, h, case["aspect"])
    assert got == pytest.approx(expected, abs=1e-6)


def test_rect_has_timeline_aspect():
    for case in FIXTURE["cases"]:
        w, h = case["src"]
        _, _, rw, rh = crop.crop_at(case["keys"], case["t"], w, h, case["aspect"])
        assert rw / rh == pytest.approx(case["aspect"])
        assert rw <= w + 1e-9 and rh <= h + 1e-9


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_javascript_matches_fixture():
    """web/crop.js must agree with crop.py, since the preview uses one and export the other."""
    script = """
      import { cropAt } from %s;
      import fs from "node:fs";
      const fx = JSON.parse(fs.readFileSync(%s, "utf8"));
      const out = fx.cases.map(c => cropAt(c.keys, c.t, c.src[0], c.src[1], c.aspect));
      console.log(JSON.stringify(out));
    """ % (json.dumps((ROOT / "web" / "crop.js").as_uri()),
           json.dumps(str(Path(__file__).parent / "crop_fixture.json")))
    out = subprocess.run(["node", "--input-type=module", "-e", script],
                         capture_output=True, text=True, check=True).stdout
    for got, expected in zip(json.loads(out), FIXTURE["expected"]):
        assert got == pytest.approx(expected, abs=1e-6)
