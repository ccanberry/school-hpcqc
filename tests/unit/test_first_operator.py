"""first_operator = "drawn": a growing run that always goes the same way can start again another way. The first operator
is drawn with a chance proportional to its slope, everything after it is the published method."""

import collections

import numpy as np
import pytest

from hpcqc.core.policy import Ctx
from hpcqc.methods.registry import load_methods, make_policy
from hpcqc.problems.base import make_problem

load_methods()
GRAPH = {"type": "maxcut", "n": 6, "graph": "3regular", "weighted": True, "seed": 9001}


def _select(method, **p):
    pr = make_problem(dict(GRAPH))
    pol, ctx = make_policy(method, pool="multi_qubit_z2", **p), Ctx(pr)
    s = pol.init_state(ctx)
    s.refresh(ctx)
    cands = pol.propose(s, ctx)
    chosen, _ = pol.select(s, cands, pol.score(s, cands, ctx), ctx)
    return chosen, s.info["selection"], np.abs(pol._g), [c.name for c in cands]


@pytest.mark.parametrize("method", ["adapt_qaoa", "dynamic_adapt_qaoa", "adapt_vqe", "tetris_adapt"])
def test_published_choice_is_the_default(method):
    chosen, sel, g, names = _select(method, ties="first")
    assert g[names.index(chosen[0].name)] == pytest.approx(g.max())
    assert "drawn" not in sel["rule"]


@pytest.mark.parametrize("method", ["adapt_qaoa", "dynamic_adapt_qaoa", "adapt_vqe"])
def test_chance_is_proportional_to_the_slope(method):
    n, count = 400, collections.Counter()
    for seed in range(n):
        chosen, sel, g, names = _select(method, ties="first", first_operator="drawn", seed=seed)
        assert sel["top"][0][0] == chosen[0].name and "drawn" in sel["rule"]
        count[chosen[0].name] += 1
    p = g / g.sum()
    assert len(count) > 5  # not always the best one, also for Dynamic-ADAPT, which gives a score to its best only
    for name, want in zip(names, p):
        assert abs(count[name] - n * want) < 5 * np.sqrt(n * want + 1), name


def test_only_the_first_operator_is_drawn(tmp_path):
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.experiments.runner import run_one

    p = {"pool": "multi_qubit_z2", "ties": "first", "first_operator": "drawn", "p_max": 4}
    cfg = load_config({"name": "t", "problems": [GRAPH],
                       "methods": [{"name": "adapt_vqe", "params": p, "seeds": [0, 1, 2]}],
                       "trace": {"verbosity": 0, "file": False},
                       "diagnostics": {"dla": {"enabled": False}, "metric_rank": False},
                       "output": {"dir": str(tmp_path), "plots": False, "events": False}})  # fmt: skip
    first = set()
    for r in expand(cfg)[0]:
        rules = [s["selection"] for s in run_one(r, cfg)["steps"] if s.get("selection")]
        assert "drawn" in rules[0]["rule"] and not any("drawn" in x["rule"] for x in rules[1:])
        first.add(rules[0]["top"][0][0])
    assert len(first) > 1
