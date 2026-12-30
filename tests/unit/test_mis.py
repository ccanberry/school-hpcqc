"""Largest independent set and AMA-QAOA+ (Ni et al. 2024)."""

import itertools

import numpy as np
import pytest

from hpcqc.experiments.config import expand, load_config
from hpcqc.experiments.runner import run_one
from hpcqc.methods.grow.ama import AmaPolicy
from hpcqc.problems.base import make_problem


def test_best_set_and_moves():
    p = make_problem({"type": "mis", "n": 8, "seed": 9700})
    E = p.meta["graph_edges"]
    top = max(len(c) for k in range(9) for c in itertools.combinations(range(8), k)
              if not any(a in c and b in c for a, b in E))  # fmt: skip
    assert p.meta["best_size"] == top and p.E0 + p.offset == pytest.approx(-top)
    rng, psi = np.random.default_rng(0), p.psi0
    for g in p.pool() * 2:
        psi = g.expm(rng.uniform(0, 6), psi)
    m = p.metrics(psi)
    assert m["feas"] == pytest.approx(1) and p.energy(psi) + p.offset == pytest.approx(-m["size"])


def test_scores_are_the_energy_and_its_slope():
    """the score of the first added move, once more with differences of energies"""
    p = make_problem({"type": "mis", "n": 6, "seed": 9701})
    pol = AmaPolicy(seed=3)
    pol.rng, pol.pool = np.random.default_rng(3), p.pool()

    class S:
        step, psi = 1, p.pool()[2].expm(0.7, p.pool()[0].expm(0.4, p.psi0))

    class C:
        problem = p
        budget = type("B", (), {"charge": staticmethod(lambda *a: None)})

    take, log = pol._layer(S, C)
    B, h, best = np.random.default_rng(3).uniform(0, 2 * np.pi, 10), 1e-5, []
    for g in p.pool():
        E = [p.energy(g.expm(b, S.psi)) for b in B]
        D = [abs(p.energy(g.expm(b + h, S.psi)) - p.energy(g.expm(b - h, S.psi))) / (2 * h) for b in B]
        best.append(-2 / 3 * np.mean(E) + np.mean(D) / 3)
    assert take[0] == int(np.argmax(best)) and log[0][1] == pytest.approx(max(best), abs=1e-6)
    assert 1 <= len(take) <= 3


@pytest.mark.parametrize("train", ["paper", "full"])
def test_run(train):
    cfg = load_config({"name": "t", "problems": [{"type": "mis", "n": 8, "seed": 9700}], "backend": {"device": "cpu"},
                       "methods": [{"name": "ama_qaoa_plus", "params": {"train": train, "seed": 1}}],
                       "diagnostics": {"dla": {"enabled": False}, "metric_rank": False}})  # fmt: skip
    r = run_one(expand(cfg)[0][0], cfg)
    assert r["final"]["metrics"]["feas"] == pytest.approx(1) and r["final"]["metrics"]["r"] > 0.6
