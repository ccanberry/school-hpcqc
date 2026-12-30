"""The Lie-algebra logger, and the tool that adds dim(DLA) to finished runs, ask a method for its operators before the
first step. XQAOA crashed there on 2026-12-28 (it built them in the first step). The integration test
test_every_method.py runs every method; this one asks only this question, in a few seconds."""

import pytest

from hpcqc.core.policy import Ctx
from hpcqc.experiments.config import expand, load_config
from hpcqc.methods.registry import load_methods, make_policy
from hpcqc.problems.base import make_problem

METHODS = sorted(n for n, s in load_methods().items() if s.demo)


def ask(name, params, preset):
    cfg = load_config(
        {
            "name": "t",
            "problems": [{"preset": preset}],
            "methods": [{"name": name, "params": params}],
            "diagnostics": {"dla": {"enabled": True, "worker": False}},
            "trace": {"verbosity": 0, "file": False},
        }
    )
    (run, *_), _ = expand(cfg)
    problem = make_problem(run["problem"])
    return problem, make_policy(name, **run["method"]["params"]).hint_generators(Ctx(problem))


@pytest.mark.parametrize("name", METHODS)
def test_operators_are_known_before_the_first_step(name):
    preset, params, _ = load_methods()[name].demo
    assert len(ask(name, dict(params), preset)[1]) > 0


@pytest.mark.parametrize("mixer,cost", [("x=y", True), ("xy", True), ("y", True), ("x=y", False)])
def test_xqaoa_names_the_gates_of_its_circuit(mixer, cost):
    problem, named = ask("xqaoa", dict(mixer=mixer, cost=cost), "maxcut6")
    policy = make_policy("xqaoa", mixer=mixer, cost=cost)
    policy.init_state(Ctx(problem))
    assert [str(g) for g in named] == [str(g) for g, *_ in policy.gates]
    assert len(named) == cost * len(problem.meta["edges"]) + problem.n * (1 if mixer == "y" else 2)
