"""`hpcqc export` / `hpcqc plot`: runs from two separate directories merge into one CSV and one figure."""

import csv
import os

from hpcqc.analysis.export import export
from hpcqc.analysis.figures import make_figures
from hpcqc.analysis.plot import plot
from hpcqc.experiments.demo import run_inprocess


def test_two_directories_merge(tmp_path):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    run_inprocess("qaoa_layerwise", "maxcut6", verbosity=0, dla=False, device="cpu", out=a)
    run_inprocess("random_adapt", "maxcut6", {"p_max": 5}, verbosity=0, dla=False, device="cpu", out=b, seeds=[0, 1])
    out, n, rows = export([a, b], str(tmp_path / "all.csv"))
    assert n == 3 and rows > 3
    rs = list(csv.DictReader(open(out)))
    assert {r["method"] for r in rs} == {"qaoa_layerwise", "random_adapt"}
    assert {r["seed"] for r in rs if r["method"] == "random_adapt"} == {"0", "1"}
    assert "m_r" in rs[0] and "budget" in rs[0]
    fig = plot([a, b], x="budget", y="r", facet="none", out=str(tmp_path / "cmp.png"))
    assert os.path.exists(fig) and os.path.exists(str(tmp_path / "cmp.csv"))
    fig2 = plot([out], x="step", y="r", facet="problem", out=str(tmp_path / "from_csv.png"))  # CSV input too
    assert os.path.exists(fig2)
    assert "cnots" in rs[0] and rs[-1]["cnots"] not in ("", None)  # circuit cost is logged per step
    figs = make_figures([a, b], out_dir=str(tmp_path / "dash"))  # standard dashboard, two directories
    assert figs and all(os.path.exists(f) for f in figs)
    assert os.path.exists(str(tmp_path / "dash" / "runs.csv"))
