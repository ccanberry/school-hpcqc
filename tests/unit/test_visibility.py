"""Visibility selection (adapt_visibility, FINDINGS 19): score_j = |g_j| / dG_j with dG_j = sqrt(Var G_j), and
c_j = score_j / (2 dH) in [0, 1] by Robertson's inequality, on random states (MaxCut qubit pool and TSP tour
pools). Operators the state is an eigenvector of score 0."""

import numpy as np

from hpcqc.core.policy import Ctx
from hpcqc.methods.grow.rules.select import visibility_scores
from hpcqc.methods.registry import make_policy
from hpcqc.problems import make_problem
from hpcqc.sim import numpy_sv as sv


def _random_state(d, rng):
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    return psi / np.linalg.norm(psi)


def test_visibility_is_gradient_over_spread_and_bounded():
    rng = np.random.default_rng(9300)
    for spec, pool in (({"preset": "maxcut6"}, None), ({"preset": "tsp5f"}, "city"), ({"preset": "tsp5f"}, "two_opt")):
        pr = make_problem(spec)
        pol = make_policy("adapt_visibility")
        ctx = Ctx(pr)
        gens = pr.pool(pool) if pool else pr.pool()
        H = pr.H
        for _ in range(3):
            psi = _random_state(pr.d, rng)
            g = np.asarray(sv.cand_grads(psi, H, gens), dtype=float)
            sc = visibility_scores(pol, psi, gens, g, ctx)
            E = np.real(np.vdot(psi, H.matvec(psi)))
            dH = np.sqrt(np.real(np.vdot(H.matvec(psi), H.matvec(psi))) - E**2)
            for G, gj, s in zip(gens, g, sc):
                Gp = G.matvec(psi)
                var = np.real(np.vdot(Gp, Gp)) - np.real(np.vdot(psi, Gp)) ** 2
                assert np.isclose(s, abs(gj) / np.sqrt(var), rtol=1e-9)
                assert s <= 2 * dH * (1 + 1e-9)  # Robertson: c_j <= 1
            assert 0 < pol._geo_info["c_max"] <= 1 + 1e-9


def test_eigenstate_operators_score_zero():
    pr = make_problem({"preset": "maxcut6"})
    pol = make_policy("adapt_visibility")
    gens = pr.pool()
    psi = pr.psi0  # |+>^n: an eigenvector of every X_i and of sumX
    g = np.asarray(sv.cand_grads(psi, pr.H, gens), dtype=float)
    sc = visibility_scores(pol, psi, gens, g, Ctx(pr))
    for G, s in zip(gens, sc):
        if G.name == "sumX" or (G.name.startswith("X") and len(G.name) == 2):
            assert s == 0.0
