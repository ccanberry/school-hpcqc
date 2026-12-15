"""Explore view data and the four diagnostic panels (gradient split, energy gain, margin, stops)."""

import json
import math
import os

import pytest

from hpcqc.analysis.explore import explore_data
from hpcqc.analysis.figures import make_figures, stop_class
from hpcqc.experiments.demo import run_inprocess


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("xp")
    a, b = str(root / "a"), str(root / "b")  # run_inprocess owns its output folder: one per method
    run_inprocess("adapt_qaoa", "maxcut6", {"p_max": 4}, verbosity=0, dla=False, device="cpu", out=a)
    run_inprocess("random_adapt", "maxcut6", {"p_max": 4}, verbosity=0, dla=False, device="cpu", out=b, seeds=[0, 1])
    return [a, b]


def _one(dirs, method):
    for d in dirs:
        for f in sorted(os.listdir(d)):
            if f.endswith(".json") and f"-{method}" in f:
                return json.load(open(os.path.join(d, f)))
    raise AssertionError(method)


def test_split_is_logged_and_bounded(runs):
    js = _one(runs, "adapt_qaoa")
    steps = [s for s in js["steps"] if s.get("selection")]
    assert steps and all(s.get("dH") is not None for s in js["steps"])
    for s in steps:
        sel = s["selection"]
        assert 0.0 <= sel["s_chosen"] <= 1.0 + 1e-9  # Robertson bound |g| <= 2 dH ||G||
        g = abs(sel["top"][0][2])
        assert math.isclose(g, 2 * sel["dH"] * 1.0 * sel["s_chosen"], rel_tol=1e-9)  # Pauli strings: ||G|| = 1
    # diagnostic only: the absolute stop rule charged nothing extra (budget = the run without the split, spec 5.3)
    assert js["method"]["params"]["stop_rule"] == "abs"


def test_explore_columns(runs):
    d = explore_data(runs)
    keys = {c["key"]: c for c in d["steps"]["cols"]}
    for k in ("step", "budget", "E", "dE", "dH", "dH_rel", "s_chosen", "sel_margin", "m_r", "method", "stop_class"):
        assert k in keys, k
    assert keys["method"]["kind"] == "cat" and keys["budget"]["kind"] == "num"
    assert keys["dH_rel"]["label"] == "dH / dH_0"
    n = d["steps"]["n"]
    assert all(len(v) == n for v in d["steps"]["data"].values())
    dr = d["steps"]["data"]["dH_rel"]
    first = [dr[i] for i, s in enumerate(d["steps"]["data"]["step"]) if s == 0]
    assert all(abs(x - 1) < 1e-12 for x in first)
    assert d["runs"]["n"] == 3 and "target_budget" in {c["key"] for c in d["runs"]["cols"]}
    assert set(d["steps"]["data"]["experiment"]) == {"a", "b"}  # one folder per method in the fixture
    assert set(d["runs"]["data"]["experiment"]) == {"a", "b"}
    json.dumps(d)  # the API sends it as JSON: no NaN / numpy types left


def test_stop_classes():
    assert stop_class("max|g| < 0.001", True) == "target"
    assert stop_class("max|g| < 0.001", False) == "converged"
    assert stop_class("stalled: Z0Z1 wins again", False) == "stalled"
    assert stop_class("p_max=12", False) == "step limit"
    assert stop_class("budget", False) == "budget"
    assert stop_class("p=2 optimised", False) == "fixed ansatz"
    assert stop_class("p_max=12", False, wall="pool") == "pool"


def test_dashboard_has_new_panels(runs, tmp_path):
    figs = make_figures(runs, out_dir=str(tmp_path))
    assert figs and all(os.path.exists(f) for f in figs)
    import csv

    rs = list(csv.DictReader(open(tmp_path / "steps.csv")))
    assert {"dE", "dH", "sel_dH", "s_chosen", "sel_margin", "stop_reason"} <= set(rs[0])
    runs_csv = list(csv.DictReader(open(tmp_path / "runs.csv")))
    assert all(r["stop_class"] for r in runs_csv)


def test_delete_moves_to_trash(tmp_path, monkeypatch):
    """The GUI's delete moves a result folder to results/_deleted/ (restorable) and refuses anything else."""
    from hpcqc import paths
    from hpcqc.gui import server

    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    exp = tmp_path / "results" / "group" / "old_exp"
    exp.mkdir(parents=True)
    (exp / "r.json").write_text("{}")
    out = server.delete_experiment({"dir": "results/group/old_exp"})
    assert out["ok"] and not exp.exists()
    moved = tmp_path / out["moved_to"]
    assert moved.parent.name == "_deleted" and (moved / "r.json").exists()
    assert all("_deleted" not in e["dir"] for e in server.experiments())
    for bad in ("results", "configs", "results/_deleted/" + moved.name, "../x"):
        with pytest.raises(PermissionError):
            server.delete_experiment({"dir": bad})


# ------------------------------------------------------------------------------------------ cache and packed tables
def _unpack(t):
    import base64

    import numpy as np

    out = {}
    for k, c in t["data"].items():
        if "levels" in c:
            out[k] = [c["levels"][i] for i in np.frombuffer(base64.b64decode(c["ix"]), "<u4")]
        else:
            a = np.frombuffer(base64.b64decode(c["v"]), "<f4" if c["f"] == 4 else "<f8").astype(float)
            out[k] = [None if x != x else float(x) for x in a]
    return out


def test_packed_explore_equals_the_plain_tables(runs):
    from hpcqc.analysis.explore import explore_json

    plain, packed = explore_data(runs), json.loads(explore_json(runs))
    assert packed["packed"] is True
    for lv in ("steps", "runs"):
        assert packed[lv]["n"] == plain[lv]["n"] and packed[lv]["cols"] == plain[lv]["cols"]
        got = _unpack(packed[lv])
        for c in plain[lv]["cols"]:
            a, b = plain[lv]["data"][c["key"]], got[c["key"]]
            if c["kind"] == "cat":
                assert a == b, c["key"]
            else:  # float32 where that is exact for whole numbers, else float64: equal to float32 precision
                assert [x is None for x in a] == [x is None for x in b], c["key"]
                assert all(x is None or math.isclose(x, y, rel_tol=1.2e-7) for x, y in zip(a, b)), c["key"]


def test_analysis_cache_equals_a_fresh_read_and_follows_the_files(runs, tmp_path, monkeypatch):
    """The cached step / run tables are the tables read from the run files; a changed, new or deleted run file (or
    another code key) rebuilds them."""
    import shutil

    import pandas as pd

    from hpcqc.analysis import cache, plot, results

    monkeypatch.setenv("HPCQC_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(cache, "MIN_BYTES", 0)
    monkeypatch.setenv("HPCQC_NO_ANALYSIS_CACHE", "1")
    fresh_steps, fresh_runs = plot.load_rows(runs), results.load(runs)
    monkeypatch.delenv("HPCQC_NO_ANALYSIS_CACHE")
    for _ in range(2):  # build, then from the cache
        pd.testing.assert_frame_equal(plot.load_rows(runs), fresh_steps)
        pd.testing.assert_frame_equal(results.load(runs), fresh_runs)
    assert len(list((tmp_path / "cache" / "analysis").glob("steps-*.pkl"))) == 2  # one per folder

    calls = []
    d = tmp_path / "d"
    shutil.copytree(runs[0], d)
    f = sorted(d.glob("*.json"))[0]
    build = lambda: calls.append(1) or len(calls)  # noqa: E731
    get = lambda key="k": cache.cached("t", str(d), sorted(map(str, d.glob("*.json"))), key, build)  # noqa: E731
    assert get() == 1 and get() == 1  # second time from the cache
    f.write_text(f.read_text() + " ")  # changed file
    assert get() == 2
    (d / "new.json").write_text("{}")  # new file
    assert get() == 3
    (d / "new.json").unlink()  # deleted file
    assert get() == 4
    assert get("other code") == 5
    monkeypatch.setenv("HPCQC_NO_ANALYSIS_CACHE", "1")
    assert get("other code") == 6  # switched off: always built
