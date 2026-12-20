"""Plateau marks in the Live graphs (gui/static/app.js: plateaus) and the two numbers they need in the light records
of finished runs (gui/overview.py: dH, gs). The JS function is run with Node on hand-made runs."""

import json
import re
import shutil
import subprocess

import pytest

from hpcqc import paths
from hpcqc.gui.overview import gshare, slim

APP = paths.ROOT / "src" / "hpcqc" / "gui" / "static" / "app.js"


def _plateaus(run):
    src = APP.read_text(encoding="utf-8")
    code = re.search(r"const PLATEAU = .*?\n}\n", src[src.index("const PLATEAU"):], re.S).group(0)
    js = f"{code}\nconsole.log(JSON.stringify(plateaus({json.dumps(run)})));"
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)


def _run(E, dH, share, E0=-10.0):
    """Steps 0..n-1; the ranking logged at step k is taken at the state of step k-1 (none at step 0)."""
    steps = []
    for k, (e, h) in enumerate(zip(E, dH)):
        s = {"step": k, "E": e, "dH": h}
        if k and share[k - 1] is not None:
            s["selection"] = {"max_grad": 2 * h * share[k - 1], "dH": h}
        steps.append(s)
    return {"steps": steps, "header": {"problem": {"E0": E0}}}


node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


@node
def test_a_trap_is_marked_where_it_starts():
    # falls fast, then sits 20 % above the exact energy with vanishing gradients
    E = [0, -4, -7, -8, -8.0005, -8.0008, -8.0009, -8.001]
    dH = [3, 2, 1, 0.6, 0.6, 0.6, 0.6, 0.6]
    share = [0.5, 0.4, 0.3, 0.005, 0.004, 0.003, 0.002, None]
    p = _plateaus(_run(E, dH, share))
    assert p["marks"] == [{"i": 3, "kind": "stuck"}]
    assert [3, 6, True] in p["bands"]
    assert "stuck" in p["note"][3] and p["note"][1] == ""


@node
def test_one_low_ranking_is_not_a_trap_and_converged_runs_are_not_marked():
    # one dip of the gradient that recovers (a new cost layer opened a direction): no mark
    p = _plateaus(_run([0, -4, -7, -9, -9.5], [3, 2, 1, 0.5, 0.3], [0.5, 0.005, 0.4, 0.3, None]))
    assert p["marks"] == []
    # converged: the energy spread is below 1 % of the start, flat or not
    p = _plateaus(_run([0, -9.9, -9.99, -9.999, -9.9999, -9.99999], [3, 0.02, 0.01, 0.005, 0.001, 0.0005],
                       [0.5, 0.001, 0.001, 0.001, 0.001, None]))  # fmt: skip
    assert p["marks"] == [] and p["bands"] == []


@node
def test_stuck_from_the_first_step_and_flat_without_gradients():
    p = _plateaus(_run([0, -1e-4, -2e-4], [3, 3, 3], [1e-4, 1e-4, None]))
    assert p["marks"] == [{"i": 0, "kind": "start"}]
    assert "barren-plateau-like" in p["note"][0]
    # no ranking logged (feedback methods, layerwise QAOA): only the energy decides
    p = _plateaus(_run([0, -5, -8, -8.01, -8.012, -8.013, -8.014], [3, 2, 1, 1, 1, 1, 1], [None] * 7))
    assert p["marks"] == [] and p["bands"] and not p["bands"][0][2]


def test_light_records_keep_the_spread_and_the_share():
    assert gshare({"selection": {"max_grad": 0.3, "dH": 1.5}}) == pytest.approx(0.1)
    assert gshare({"selection": {"max_rel": 0.02, "max_grad": 9.0, "dH": 1.0}}) == 0.02  # relative rule: exact share
    assert gshare({"selection": None}) is None and gshare({"selection": {"rule": "random"}}) is None
    ev = [{"type": "start", "header": {}},
          {"type": "step", "rec": {"step": 0, "E": 0.0, "dH": 2.0, "selection": None}},
          {"type": "step", "rec": {"step": 1, "E": -1.0, "dH": 1.0, "selection": {"max_grad": 0.5, "dH": 2.0},
                                   "opt": {"nit": 7, "nfev": 9, "njev": 9, "units": 40, "fun": -1.0,
                                           "message": "Optimization terminated successfully."}}},
          {"type": "end", "final": {}}]  # fmt: skip
    recs = [e["rec"] for e in slim(ev) if e["type"] == "step"]
    assert recs[0] == {"step": 0, "E": 0.0, "dH": 2.0, "metrics": {}}
    assert recs[1]["gs"] == pytest.approx(0.125)
    assert recs[1]["opt"] == {"nit": 7, "nfev": 9, "message": "Optimization terminated successfully."}
