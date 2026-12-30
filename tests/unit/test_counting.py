"""The quick counts of CNOTs and generators (only new layers) equal the slow ones over the circuit, at every step."""

from collections import Counter

import pytest

from hpcqc.core import policy as P
from hpcqc.core.circuit_cost import circuit_cnots
from hpcqc.experiments.config import expand, load_config
from hpcqc.experiments.runner import run_one

CASES = [("falqon", "maxcut6", {"layers": 25}), ("bls_falqon", "maxcut6", {"layers": 25, "dt": 0.12}),
         ("fqa_pool", "maxcut6", {"layers": 10}), ("adapt_qaoa", "maxcut6", {"p_max": 6}),
         ("pruned_adapt", "maxcut6", {"p_max": 8}), ("dynamic_adapt_qaoa", "maxcut6", {"p_max": 5}),
         ("vans", "tfim4", {}), ("pect", "h2", {}), ("falqon", "tsp4f", {"layers": 10})]  # fmt: skip


@pytest.mark.parametrize("name, problem, params", CASES)
def test_same_counts(name, problem, params, monkeypatch):
    seen, quick, cnots = [0], P.State.gen_counter, P.State.cnots

    def gens(s):
        fast, objs = quick(s), set(s.gen_objs)
        with monkeypatch.context() as m:
            m.setattr(P.State, "_feedback_counter", lambda self: None)
            slow = quick(s)
        assert fast == slow and isinstance(fast, Counter) and objs == set(s.gen_objs)
        seen[0] += 1
        return fast

    def count(s):
        n = cnots(s)
        assert n == circuit_cnots(s.ops())
        return n

    monkeypatch.setattr(P.State, "gen_counter", gens)
    monkeypatch.setattr(P.State, "cnots", count)
    cfg = load_config({"name": "t", "problems": [{"preset": problem}], "methods": [{"name": name, "params": params}],
                       "backend": {"device": "cpu"}, "diagnostics": {"dla": {"enabled": False}}})  # fmt: skip
    run_one(expand(cfg)[0][0], cfg)
    assert seen[0] > 2
