"""Rules of the papers on kinds of problems that the papers do not have (audit of 28 December 2026, FINDINGS 25.79).

Each of these cases was wrong or missing in our program and could not be seen on the example of the paper:
VAns (its own file, test_vans_rules.py), SO-FALQON with a negative curvature, TETRIS and Dynamic-ADAPT-QAOA on valid
tours, NoVa-ADAPT with a curvature of zero."""

import itertools

import numpy as np
import pytest

from hpcqc.core.policy import Ctx, grow
from hpcqc.methods.registry import make_policy
from hpcqc.problems import make_problem
from hpcqc.problems.tsp_circuits import operator_circuit

BFGS = {"name": "bfgs", "gtol": 1e-5, "maxiter": 200}


def tours(cities, seed=9000):
    return make_problem({"type": "tsp", "cities": cities, "encoding": "feasible", "seed": seed})


# ---------------------------------------------------------------- SO-FALQON
@pytest.mark.parametrize("spec", [
    {"type": "tsp", "cities": 5, "encoding": "feasible", "seed": 9003},
    {"type": "maxcut", "n": 6, "graph": "3regular", "weighted": True, "seed": 9001},
])  # fmt: skip
def test_so_falqon_steps_down_for_every_sign_of_the_curvature(spec):
    """Arai 2024, Eq. 8: the energy changes by dt beta (A + dt C) + dt^2 B beta^2. The step must make this negative"""
    pr = make_problem(spec)
    seen = {"up": 0, "down": 0}
    for seed in range(4):  # random real starts: there the curvature B has both signs
        v = np.random.default_rng(seed).normal(size=pr.d)
        pr.psi0 = (v / np.linalg.norm(v)).astype(complex)
        dt = 0.1
        s = grow(make_policy("so_falqon", dt=dt, layers=40), Ctx(pr))
        for h in s.history[1:]:
            f = h["feedback"]
            A, B, C, beta = f["A"], f["B"], f["C"], f["beta_next"]
            seen["down" if B < 0 else "up"] += 1
            if f["rule"] == "second":
                assert dt * beta * (A + dt * C) + dt**2 * B * beta**2 <= 1e-12
                assert abs(beta) <= abs(A) + 1e-12
            else:
                assert beta == pytest.approx(-A)
    assert seen["down"] and seen["up"]  # both cases were really there


# ---------------------------------------------------------------- the qubits of a move
@pytest.mark.parametrize("cities", [4, 5, 6])
def test_support_of_a_move_is_what_its_circuit_touches(cities):
    pr = tours(cities)
    ancilla = pr.space.m**2
    for pool in ("city", "pos", "adj", "two_opt", "G_all"):
        for g in pr.pool(pool):
            wires = {w for _, ws, _ in operator_circuit(pr, g, 0.3)[0] for w in ws} - {ancilla}
            assert set(g.support) == wires, g.name


@pytest.mark.parametrize("cities", [5, 6])
def test_tetris_puts_swaps_of_different_cities_side_by_side(cities):
    pr = tours(cities)
    s = grow(make_policy("tetris_adapt", ties="first", p_max=3), Ctx(pr, opt_spec=BFGS))
    for L in s.layers:
        pairs = [g.meta["uv"] for g in L.gens() if g.name != "HC"]
        assert len(pairs) == 2
        assert all(not set(a) & set(b) for a, b in itertools.combinations(pairs, 2))


# ---------------------------------------------------------------- Dynamic-ADAPT-QAOA
def test_the_test_for_the_cost_layer_holds_for_a_swap():
    """Yanakiev 2024, App. B, Eq. B10 with H+ = (H - P H P) / 2: E(beta, gamma) = <H-> + cos(2 beta) <H+>
    + sin(2 beta) <i P H+ exp(-2 i gamma H+)>"""
    pr = tours(5)
    rng = np.random.default_rng(3)
    psi = rng.normal(size=pr.d) + 1j * rng.normal(size=pr.d)
    psi /= np.linalg.norm(psi)
    for P in pr.pool("city"):
        h = pr.H.diag
        plus = (h - h[P.perm]) / 2
        minus = h - plus
        for beta, gamma in rng.uniform(-2, 2, (5, 2)):
            w = P.expm(beta, pr.H.expm(gamma, psi))
            E = np.vdot(w, h * w).real
            B = (1j * np.vdot(P.matvec(psi), plus * np.exp(-2j * gamma * plus) * psi)).real
            want = np.vdot(psi, minus * psi).real + np.cos(2 * beta) * np.vdot(psi, plus * psi).real
            assert E == pytest.approx(want + np.sin(2 * beta) * B, abs=1e-12)


def test_dyn_swaps_is_off_as_in_the_paper():
    pr = tours(5)
    p = dict(ties="first", p_max=3)
    for on in (False, True):
        s = grow(make_policy("dynamic_adapt_qaoa", dyn_swaps=on, **p), Ctx(pr, opt_spec=BFGS))
        notes = [h["extra"]["dynamic"] for h in s.history[1:]]
        assert all(("B=" in t) == on for t in notes)


# ---------------------------------------------------------------- NoVa-ADAPT, rule with the second derivative
@pytest.mark.parametrize("spec", [
    {"type": "tsp", "cities": 5, "encoding": "feasible", "seed": 9000},  # the first curvature is exactly zero
    {"type": "maxcut", "n": 6, "graph": "spin_glass", "seed": 9001},
    {"type": "qubo", "n": 6, "seed": 9002},
    {"preset": "h4"},
])  # fmt: skip
def test_nova_divides_by_the_size_of_the_curvature_and_never_by_rounding(spec):
    pr = make_problem(spec)
    s = grow(make_policy("nova_adapt_newton", ties="first", p_max=12, nova_eta=0.05), Ctx(pr, opt_spec=BFGS))
    psi, seen = np.asarray(pr.psi0, complex), set()
    for L, i in zip(s.layers, range(len(s.layers))):
        x, gen = s.layer_params(i), L.ops[-1][0]
        if L.meta.get("cost"):
            psi = pr.HC.expm(x[0], psi)
        e = [np.vdot(v, pr.H.matvec(v)).real for v in (gen.expm(a, psi) for a in (-2e-3, -1e-3, 0, 1e-3, 2e-3))]
        slope = (8 * (e[3] - e[1]) - (e[4] - e[0])) / 12e-3
        bend = (-e[4] + 16 * e[3] - 30 * e[2] + 16 * e[1] - e[0]) / 12e-6
        flat = abs(bend) < 2e-5
        seen.add("flat" if flat else "up" if bend > 0 else "down")
        if not 0.5e-5 < abs(bend) < 1e-3:  # in between, a difference of energies is not exact enough
            assert x[-1] == pytest.approx(-0.05 * slope if flat else -slope / abs(bend), rel=1e-4, abs=1e-8)
        psi = gen.expm(x[-1], psi)
    if spec.get("type") == "tsp":
        assert "flat" in seen
