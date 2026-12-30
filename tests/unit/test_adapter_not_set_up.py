"""A Family 4 method whose official code is not installed must fail, not record the start state as a result
(found 2026-12-21 in a fresh clone: conditional_gqe "finished" in 0.1 s with r = 0.61)."""

import pytest
import yaml

import hpcqc.methods.search.adapter_base as ab
from hpcqc import paths

CFG = {
    "name": "nosetup",
    "problems": [{"preset": "maxcut6"}],
    "methods": [{"name": "conditional_gqe", "params": {"budget_evals": 10}}, {"name": "qaoa_layerwise"}],
}


def test_run_fails_with_the_setup_hint(monkeypatch, tmp_path):
    from hpcqc.experiments.runner import run_config

    monkeypatch.setattr(ab.AdapterPolicy, "is_set_up", lambda self: False)
    cfg = dict(CFG, trace={"verbosity": 0, "file": False}, output={"dir": str(tmp_path / "{name}"), "plots": False},
               diagnostics={"dla": {"enabled": False}})
    run_config(cfg, plots=False)
    log = (tmp_path / "nosetup" / "errors.log").read_text()
    assert "conditional_gqe is not set up" in log and "setup.sh" in log
    names = [f.name for f in (tmp_path / "nosetup").glob("*.json")]
    assert not [n for n in names if "conditional_gqe" in n]  # no fake result
    assert [n for n in names if "qaoa_layerwise" in n]  # the other runs go on


def test_gui_review_warns_before_the_run(monkeypatch):
    from hpcqc.gui.server import validate_cfg

    monkeypatch.setattr(ab.AdapterPolicy, "is_set_up", lambda self: False)
    v = validate_cfg(dict(CFG))
    assert v["ok"] and len(v["warnings"]) == 1 and "conditional_gqe" in v["warnings"][0]
    monkeypatch.setattr(ab.AdapterPolicy, "is_set_up", lambda self: True)
    assert validate_cfg(dict(CFG))["warnings"] == []


@pytest.mark.parametrize("f", ["families_maxcut10.yaml"])
def test_demo_config_loads_in_the_wizard(f):
    """the GUI fills steps 1-4 from the parsed file: it must be a plain mapping with the keys the wizard knows"""
    cfg = yaml.safe_load(open(paths.ROOT / "tests" / "data" / f))
    assert set(cfg) <= {"name", "seeds_policy", "problems", "methods", "optimizers", "backend", "budget",
                        "diagnostics", "output"}
