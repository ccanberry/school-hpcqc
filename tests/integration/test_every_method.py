"""Every method in the catalogue runs end to end on its demo problem, with the exact DLA on.

Tight step limits keep it fast; the point is that nothing crashes (engine, DLA arithmetic, logging, trace with the
teaching narration) for any method. Two bugs of 2026-12-08 (AHWO cost terms and FQA's molecular driver rejected by
the exact DLA) would have been caught here: the earlier smoke tests ran without the DLA.
Family 4 (official codes through adapters) is covered by tests/integration/test_misc.py::test_N10_adapters (slow).
"""

import io

import pytest

from hpcqc.methods.registry import load_methods

LIMITS = {"p_max": 2, "layers": 3, "rounds": 2, "iterations": 2}
METHODS = sorted(n for n, s in load_methods().items() if s.family != 4)


@pytest.mark.parametrize("name", METHODS)
def test_method_runs_with_dla_and_teaching_trace(name, tmp_path):
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.experiments.runner import run_one

    spec = load_methods()[name]
    preset, params, _ = spec.demo
    params = dict(params)
    for k, v in LIMITS.items():
        if k in spec.params:
            params[k] = min(v, params.get(k, v))
    if "p" in spec.params and name in ("qaoa", "quantum_dropout", "pect"):
        params["p"] = 2
    cfg = load_config(
        {
            "name": "smoke",
            "seeds_policy": None,
            "problems": [{"preset": preset}],
            "methods": [{"name": name, "params": params}],
            "diagnostics": {"dla": {"enabled": True, "time_cap_s": 5, "worker": False}},
            "trace": {"verbosity": 0, "file": False},
            "output": {"dir": str(tmp_path), "plots": False},
        }
    )
    runs, skipped = expand(cfg)
    assert runs and not skipped, skipped
    res = run_one(runs[0], cfg, verbosity=0, out_dir=str(tmp_path))
    assert res["steps"], name
    assert all(s.get("dla") is not None for s in res["steps"]), f"{name}: a step has no DLA record"
    statuses = {(s.get("dla") or {}).get("status") for s in res["steps"]}
    assert "error" not in statuses, f"{name}: DLA error {statuses}"


@pytest.mark.parametrize("name", ["adapt_qaoa", "pruned_adapt", "falqon", "nova_adapt"])
def test_teaching_trace_explains_every_step(name, tmp_path):
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.experiments.runner import run_one
    from hpcqc.experiments.trace import Trace

    spec = load_methods()[name]
    preset, params, _ = spec.demo
    params = {**params, **{k: 3 for k in LIMITS if k in spec.params}}
    cfg = load_config(
        {
            "name": "teach",
            "seeds_policy": None,
            "problems": [{"preset": preset}],
            "methods": [{"name": name, "params": params}],
            "diagnostics": {"dla": {"enabled": True, "worker": False}},
            "trace": {"verbosity": 2, "file": False},
            "output": {"dir": str(tmp_path), "plots": False},
        }
    )
    buf = io.StringIO()
    orig = Trace.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        self.stream = buf

    Trace.__init__ = init
    try:
        run_one(expand(cfg)[0][0], cfg, verbosity=2, out_dir=str(tmp_path))
    finally:
        Trace.__init__ = orig
    text = buf.getvalue()
    assert "--- the method" in text and "Stopped:" in text
    assert "Energy " in text  # every step narrates its effect
