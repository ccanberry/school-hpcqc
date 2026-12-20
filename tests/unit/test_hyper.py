"""The hyperparameter catalogue (methods/hyper.py) describes every parameter of every method, and nothing else."""

import numpy as np
import pytest

from hpcqc.methods import hyper
from hpcqc.methods.registry import load_methods

METHODS = load_methods()


def test_every_parameter_is_described_once():
    names = {k for s in METHODS.values() for k in s.params}
    assert names == set(hyper.H)
    for m, p in [*hyper.SPECIAL, *hyper.AUTO]:
        assert p in METHODS[m].params, (m, p)


@pytest.mark.parametrize("name", sorted(METHODS))
def test_records_fit_the_method(name):
    spec = METHODS[name]
    recs = hyper.describe(spec)
    assert [r["name"] for r in recs] == list(spec.params)
    for r in recs:
        default = spec.params[r["name"]]
        assert r["label"] and r["group"] in hyper.GROUPS and r["src"] in (hyper.P, hyper.C, hyper.O), r
        assert set(r.get("when", {})) <= set(spec.params), r
        if r["kind"] == "switch":
            assert isinstance(default, bool), r
        if r["unused"] or any(spec.params[k] not in v for k, v in r.get("when", {}).items()):
            continue  # not shown with the default rules
        if r["kind"] == "choice":
            assert any(c == default and type(c) is type(default) for c, _ in r["choices"]), r
        elif default is None and r["kind"] != "pool":
            assert r.get("auto"), r


def test_published_values_are_the_defaults():
    """The values quoted as "paper" in the catalogue, checked against the PDFs on 2026-12-16."""
    want = {
        ("adapt_qaoa", "gamma0"): 0.01,
        ("geo_adapt", "geo_kappa"): 5,
        ("pruned_adapt", "prune_m"): 4,
        ("pruned_adapt", "prune_kappa"): 0.1,
        ("pruned_adapt", "prune_alpha"): 10.0,
        ("ha_adapt", "ha_eps"): 1e-4,
        ("ha_adapt", "ha_tol0"): 5e-4,
        ("ha_adapt", "ha_dE"): 1e-7,
        ("ha_adapt", "p_max"): 120,
        ("dynamic_adapt_qaoa", "dyn_gamma"): 0.1,
        ("pect", "delta"): 0.1,
        ("pect", "H0"): 0.01,
        ("quantum_dropout", "R"): 0.5,
        ("nova_adapt", "nova_eta"): 1.0,
        ("fqa", "dt"): 0.01,
        ("falqon_c", "dt"): 0.02,
    }
    for (m, p), v in want.items():
        r = next(x for x in hyper.describe(METHODS[m]) if x["name"] == p)
        assert METHODS[m].params[p] == v and r["src"] == hyper.P, (m, p, METHODS[m].params[p], r["src"])


def test_thesis_switches_say_where_they_do_not_apply():
    for name, spec in METHODS.items():
        recs = {r["name"]: r for r in hyper.describe(spec)}
        missing = {r["name"]: r for r in hyper.not_for(spec)}
        assert set(missing) == {k for k in hyper.SWITCHES if k not in spec.params}
        assert all(r["na"] and r["label"] for r in missing.values()), name
        assert not any(recs[k]["unused"] for k in hyper.SWITCHES if k in recs), name  # greyed out, never hidden


def _off(spec, name):
    """Greyed out with the method's default settings (the stop rule set to relative)."""
    r = next(r for r in hyper.describe(spec) if r["name"] == name)
    p = dict(spec.params, stop_rule="relative")
    return "na" in r or any(all(p[k] in vs for k, vs in b["if"].items()) for b in r.get("block", []))


ADAPT = sorted(n for n, s in METHODS.items() if "stall_escape" in s.params and n != "adapt_dla_capped")


@pytest.mark.parametrize("name", ADAPT)
def test_every_offered_switch_runs(name):
    """No switch that the page offers may end in an error (2026-12-16: two crashes, on tours and random growth)."""
    from hpcqc.core.policy import Ctx, grow
    from hpcqc.dla.tracker import AlgebraTracker
    from hpcqc.methods.registry import make_policy
    from hpcqc.problems import make_problem

    spec = METHODS[name]
    presets = ["maxcut6", "tsp4f"]
    if spec.applies_to == {"molecule"}:
        presets = ["h2"]
    elif spec.applies_to == {"onehot"}:
        presets = ["tsp4xy"]
    elif spec.params["select"] in ("dla_weight", "algebra_aware"):
        presets = ["tsp4f"]  # one closure per operator: slow on the large MaxCut pool
    values = {
        "stop_rule": [{"stop_rule": "relative"}],
        "gamma0_unit": [{"gamma0_unit": "dH0"}],
        "opt_unit": [{"opt_unit": "dH0"}],
        "pool_filter": [{"pool_filter": "auto"}],
        "sat_stop": [{"sat_stop": m, "sat_s": 1, "sat_fb_max": 2} for m in ("reuse", "feedback")],
        "stall_escape": [{"stall_escape": "energy", "stop_rule": "relative", "stall_tau": 1.0, "stop_delta": 0.0}],
    }
    for preset in presets:
        pr = make_problem({"preset": preset})
        for switch in hyper.SWITCHES:
            for kw in [] if _off(spec, switch) else values[switch]:
                tracker = AlgebraTracker(pr, worker=False, time_cap_s=0.5) if switch == "sat_stop" else None
                s = grow(make_policy(name, **{**kw, "p_max": 2}), Ctx(pr, tracker=tracker))
                assert np.isfinite(s.E) and s.history, (preset, kw)
