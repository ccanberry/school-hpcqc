"""XQAOA (Vijendran 2024, 2302.04479) against its closed formula for one layer, and how its runs end."""

import itertools

import numpy as np
import pytest

from hpcqc.core.policy import Ctx
from hpcqc.experiments.config import expand, load_config
from hpcqc.experiments.runner import run_one
from hpcqc.methods.registry import load_methods, make_policy
from hpcqc.problems.base import make_problem

GRAPHS = [
    dict(type="maxcut", n=6, graph="er", p=0.7, weighted=True, seed=9000),
    dict(type="maxcut", n=7, graph="spin_glass", seed=9001),
    dict(type="maxcut", n=8, graph="3regular", weighted=False, seed=9002),
]


def theorem3(n, edges, w, gamma, beta, alpha):
    """Eq. 22 of the paper: the average cut after one layer (XY mixer)"""
    g = np.zeros((n, n))
    for (u, v), a, c in zip(edges, w, gamma):
        g[u, v] = g[v, u] = a * c
    N = [{v for v in range(n) if (min(u, v), max(u, v)) in {tuple(sorted(e)) for e in edges}} for u in range(n)]
    c, s = np.cos, np.sin
    total = 0.0
    for (u, v), a in zip(edges, w):
        e, d = N[v] - {u}, N[u] - {v}
        F = e & d
        one = lambda q, S: np.prod([c(g[q, x]) for x in S])  # noqa: E731
        plus = np.prod([c(g[u, f] + g[v, f]) for f in F])
        minus = np.prod([c(g[u, f] - g[v, f]) for f in F])
        rest = one(v, e - F) * one(u, d - F)
        cu, cv, su, sv = c(2 * alpha[u]), c(2 * alpha[v]), s(2 * alpha[u]), s(2 * alpha[v])
        bu, bv, tu, tv = c(2 * beta[u]), c(2 * beta[v]), s(2 * beta[u]), s(2 * beta[v])
        x = cu * cv * s(g[u, v]) * (bu * tv * one(v, e) + tu * bv * one(u, d))
        x += -0.5 * su * sv * rest * (plus + minus) + 0.5 * cu * tu * cv * tv * rest * (plus - minus)
        total += a / 2 + a / 2 * x
    return total


def circuit(pr, mixer, x):
    """the program's circuit with the angles x: energy of the state"""
    load_methods()
    pol = make_policy("xqaoa", mixer=mixer)
    ctx = Ctx(pr)
    s = pol.init_state(ctx)
    from hpcqc.core.policy import Layer

    s.add_layer(Layer(list(pol.gates), list(x), name="x1", kind="qaoa", meta={"cost": True}))
    s.refresh(ctx)
    return s


@pytest.mark.parametrize("spec", GRAPHS)
@pytest.mark.parametrize("mixer", ["xy", "x=y", "y"])
def test_closed_formula(spec, mixer):
    pr = make_problem(spec)
    edges, w = [tuple(e) for e in pr.meta["edges"]], np.array(pr.meta["weights"], float)
    rng = np.random.default_rng(3)
    for _ in range(3):
        gamma = rng.uniform(0, 2 * np.pi, len(edges))
        beta, alpha = rng.uniform(0, np.pi, (2, pr.n))
        if mixer == "x=y":
            alpha = beta
        if mixer == "y":
            beta = np.zeros(pr.n)
        # the paper turns by exp(-i gamma w (1 - ZZ) / 2), the program by exp(-i theta w ZZ): theta = -gamma / 2
        x = np.r_[-gamma / 2, beta, alpha] if mixer == "xy" else np.r_[-gamma / 2, alpha]
        cut = circuit(pr, mixer, x).problem.metrics(circuit(pr, mixer, x).psi)["cut"]
        assert cut == pytest.approx(theorem3(pr.n, edges, w, gamma, beta, alpha), abs=1e-9)


def solve(tmp_path, spec, params):
    cfg = load_config(
        {
            "name": "t",
            "problems": [spec],
            "methods": [dict(name="xqaoa", params=params)],
            "trace": {"verbosity": 0, "file": False},
            "optimizers": [{"name": "bfgs", "gtol": 1e-6, "maxiter": 500}],
            "diagnostics": {"dla": {"enabled": False}, "metric_rank": False},
            "output": {"dir": str(tmp_path), "plots": False, "events": False},
        }
    )
    return run_one(expand(cfg)[0][0], cfg)


@pytest.mark.parametrize("seed", range(4))
def test_an_end_with_one_cut_is_stable_against_two_moves(tmp_path, seed):
    """statement: neither moving one node nor moving both nodes of an edge improves the cut that is left"""
    spec = dict(type="maxcut", n=8, graph="3regular", weighted=True, seed=9003)
    r, pr = solve(tmp_path, spec, dict(seed=seed)), make_problem(spec)
    assert r["steps"][-1]["cnots"] <= r["steps"][-1]["cnots_all_gates"] == 2 * len(pr.meta["edges"])
    edges, w = [tuple(e) for e in pr.meta["edges"]], np.array(pr.meta["weights"], float)
    cut = lambda z: sum(a for (u, v), a in zip(edges, w) if z[u] != z[v])  # noqa: E731
    best = max(itertools.product((0, 1), repeat=8), key=lambda z: -abs(cut(z) - r["final"]["metrics"]["cut"]))
    if abs(cut(best) - r["final"]["metrics"]["cut"]) > 1e-6:
        return  # more than one cut is left
    flip = lambda z, S: tuple(b ^ (q in S) for q, b in enumerate(z))  # noqa: E731
    assert all(cut(flip(best, S)) <= cut(best) + 1e-9 for S in [{q} for q in range(8)] + [set(e) for e in edges])


def test_classical_control_has_no_two_qubit_gate(tmp_path):
    r = solve(tmp_path, dict(type="maxcut", n=8, graph="3regular", weighted=True, seed=9003), dict(cost=False))
    assert r["steps"][-1]["cnots"] == 0 and r["final"]["n_params"] == 8
