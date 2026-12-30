"""Every method on every kind of problem: is every decision the one that its paper asks for?

A second calculator (tests/audit) runs each method for a few steps and calculates everything again: energies, slopes, choices, new angles, removals,
stops and prices. A method can be right on the example of its paper and wrong elsewhere (VAns, SO-FALQON, TETRIS and NoVa-ADAPT were, found on
28 December 2026), so the test takes all kinds of problems, not only those of the papers. A new method is tested here without any new code."""

import os
import sys

import pytest

from hpcqc.methods.registry import compatible, load_methods
from hpcqc.problems import make_problem

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "audit"))
from audit_rules import check_run  # noqa: E402

PROBLEMS = {
    "graph, random weights": {"type": "maxcut", "n": 6, "graph": "3regular", "weighted": True, "seed": 9001},
    "graph, equal weights": {"type": "maxcut", "n": 6, "graph": "3regular", "weighted": False, "seed": 9002},
    "spin glass": {"type": "maxcut", "n": 6, "graph": "spin_glass", "seed": 9003},
    "single-variable terms": {"type": "qubo", "n": 5, "seed": 9004},
    "valid tours": {"type": "tsp", "cities": 5, "encoding": "feasible", "seed": 9005},
    "usual encoding, penalties": {"type": "tsp", "cities": 3, "encoding": "onehot_penalty", "penalty": 2.0, "seed": 9006},
    "usual encoding, valid start": {"type": "tsp", "cities": 4, "encoding": "onehot_ring_xy", "seed": 9007},
    "independent sets": {"type": "mis", "n": 6, "seed": 9008},
    "independent sets, penalties": {"type": "mis_qubo", "n": 5, "graph": "er", "seed": 9009},
    "Ising chain": {"type": "tfim", "n": 5, "h": 1.0, "coupling": "X"},
    "Heisenberg chain": {"type": "heisenberg", "n": 4, "delta": 0.5},
    "molecule": {"type": "molecule", "name": "H2", "bond": 1.0},
}
# our own rules, or rules that need the size of the algebra, or an official program of its own
NOT_HERE = ("adapt_dla", "adapt_algebra", "adapt_sat", "adapt_visibility", "geo_adapt_spec", "ahwo_adapt", "pruned_adapt_spec", "pruned_adapt_algebraic",
            "ha_adapt_placeholder", "quantum_dropout", "qdropout", "fqa_pool", "adapt_stall", "nova_adapt_linesearch")  # fmt: skip
MORE = {  # settings that make the case interesting
    "falqon": {"dt": 0.05, "layers": 40}, "so_falqon": {"dt": 0.15, "layers": 40}, "bls_falqon": {"dt": 0.2, "layers": 40},
    "falqon_c": {"dt": 0.1, "layers": 20}, "fqa": {"dt": 0.1, "layers": 20}, "pect": {"rounds": 4, "p": 4}, "vans": {"iterations": 4},
    "nova_adapt": {"nova_eta": 0.2}, "nova_adapt_newton": {"nova_eta": 0.2}, "hva": {"p_max": 2}, "ma_qaoa": {"p_max": 1}, "xqaoa": {"p_max": 1},
    "qaoa": {"p": 2},
}  # fmt: skip
GROW = {"ties": "first", "p_max": 4}
MUST_ACT = {("tetris_adapt", "valid tours"), ("tetris_adapt", "graph, equal weights"), ("dynamic_adapt_qaoa", "graph, random weights"),
            ("bls_falqon", "spin glass"), ("so_falqon", "spin glass"), ("nova_adapt_newton", "molecule")}  # fmt: skip


def cells():
    made = {k: make_problem(dict(s)) for k, s in PROBLEMS.items() if k != "molecule"}  # the molecule only where it is needed (slow)
    out = []
    for name, spec in sorted(load_methods().items()):
        if spec.family == 4 or name.startswith(NOT_HERE):
            continue
        for kind in PROBLEMS:
            if kind == "molecule":
                ok = "molecule" in spec.applies_to
            else:
                ok = compatible(spec, made[kind])[0]
            if (name, kind) == ("vans", "usual encoding, valid start"):  # an entangled start: VAns refuses it (test_vans_rules.py)
                continue
            if ok:
                out.append(pytest.param(name, kind, id=f"{name}-{kind}"))
    return out


@pytest.mark.parametrize("name, kind", cells())
def test_every_decision_is_the_one_of_the_paper(name, kind):
    pr = make_problem(dict(PROBLEMS[kind]))
    spec = load_methods()[name]
    params = dict(MORE.get(name, {}))
    if {"p_max", "ties"} <= set(spec.params):
        params = {**GROW, **params}
    run = {"problem_spec": PROBLEMS[kind], "problem": pr.summary(), "method": {"name": name, "params": params}, "budget_B": 20000,
           "optimizer": {"name": "bfgs", "gtol": 1e-5, "maxiter": 200}}  # fmt: skip
    r = check_run(run, steps=4)
    assert r["wrong"] == 0, r["notes"]
    assert r["decisions"] > 1
    if (name, kind) in MUST_ACT:
        assert r["acts"] > 0, "the special idea of the method never acts here"
