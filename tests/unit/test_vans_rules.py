"""VAns simplifier (qvans rules, Bilkis 2023 Sec. II C): every rule keeps the prepared state from |0..0> (up to a
global phase); rule 5 compiles a rotation run into RZ RX RZ with the same unitary. Until 2026-12-28 this was tested on
a chain that starts in |0..0> only, and on every other start the rules destroyed the state."""

import numpy as np
import pytest

from hpcqc.core.policy import Ctx
from hpcqc.methods.grow.vans import _rot, simplify, to_zero, zxz_angles
from hpcqc.methods.registry import make_policy
from hpcqc.problems.base import make_problem

STARTS = {
    "|0..0>": {"preset": "tfim4"},
    "|+..+>": {"preset": "maxcut6"},
    "Hartree-Fock": {"preset": "h4"},
    "Neel": {"type": "heisenberg", "n": 6, "periodic": False},
}


@pytest.mark.parametrize("start", STARTS)
def test_every_round_keeps_the_state_until_it_is_trained(start):
    """inserted blocks change the energy a little (angles 0.1), the simplification after them changes nothing"""
    pr = make_problem(STARTS[start])
    pol, ctx = make_policy("vans", seed=1), Ctx(pr)
    s = pol.init_state(ctx)
    assert abs(pol._build(pr, [], ctx).psi[0]) == pytest.approx(1)  # an empty circuit gives |0..0>
    for _ in range(15):
        new = [list(g) for g in pol.gates]
        pol._insert(new, 1.0)
        before = pol._build(pr, new, ctx).psi
        simplify(new, pr.n)
        after = pol._build(pr, new, ctx)
        assert abs(np.vdot(before, after.psi)) == pytest.approx(1, abs=1e-9)
        assert abs(after.E - s.E) < 0.5 * abs(s.E) + 1e-9


def test_entangled_start_is_refused():
    pr = make_problem({"type": "tsp", "cities": 4, "encoding": "onehot_ring_xy", "seed": 9000})
    assert to_zero(pr.psi0, pr.n) is None
    with pytest.raises(ValueError, match="entangled"):
        make_policy("vans").init_state(Ctx(pr))


def test_later_rounds_can_improve_a_cut():
    """with the wrong start no round after the first training ever improved anything on graphs"""
    from hpcqc.core.policy import grow

    better = 0
    for seed in (9001, 9003):  # the first training ends in a cut that is not the best one
        pr = make_problem({"type": "maxcut", "n": 8, "graph": "spin_glass", "seed": seed})
        ctx = Ctx(pr, opt_spec={"name": "bfgs", "gtol": 1e-5, "maxiter": 200})
        s = grow(make_policy("vans", iterations=40, seed=0), ctx)
        E = [h["E"] for h in s.history]
        better += min(E[1:]) < E[0] - 1e-6
    assert better >= 1


def test_the_first_angles_are_random_on_the_circle():
    """Alg. 1: "Randomly initialize the parameters". With +-0.1 every seed began at the same point of a graph"""
    pr = make_problem({"type": "maxcut", "n": 8, "graph": "3regular", "weighted": True, "seed": 9003})
    cuts = set()
    for seed in range(8):
        s = make_policy("vans", seed=seed).init_state(Ctx(pr, opt_spec={"name": "bfgs", "gtol": 1e-5, "maxiter": 200}))
        cuts.add(round(s.E, 4))
    assert len(cuts) > 1


def _state(gates, n):
    from hpcqc.methods.grow.vans import VansPolicy
    from hpcqc.problems.base import make_problem

    pol = VansPolicy.__new__(VansPolicy)
    pol.n, pol._rot = n, {}
    pr = make_problem({"preset": "tfim4"})
    return pol._build(pr, gates).psi


def test_zxz_euler_angles():
    rng = np.random.default_rng(2026)
    for _ in range(200):
        U = np.eye(2, dtype=complex)
        for _ in range(int(rng.integers(3, 7))):
            U = _rot(str(rng.choice(["rx", "rz"])), rng.uniform(-np.pi, np.pi)) @ U
        c, b, a = zxz_angles(U)
        V = _rot("rz", a) @ _rot("rx", b) @ _rot("rz", c)
        assert abs(abs(np.trace(V.conj().T @ U)) - 2) < 1e-9


def test_simplify_keeps_state():
    rng = np.random.default_rng(2027)
    n = 4
    for _ in range(30):
        gates = []
        for q in range(n):
            gates += [["rz", (q,), rng.normal()], ["rx", (q,), rng.normal()], ["rz", (q,), rng.normal()]]
        for _ in range(12):
            if rng.random() < 0.4:
                i, j = (int(x) for x in rng.choice(n, 2, replace=False))
                gates.insert(int(rng.integers(len(gates) + 1)), ["cx", (i, j), 0.0])
            else:
                gates.insert(
                    int(rng.integers(len(gates) + 1)),
                    [str(rng.choice(["rx", "rz"])), (int(rng.integers(n)),), rng.normal()],
                )
        before = _state([list(g) for g in gates], n)
        g2 = [list(g) for g in gates]
        simplify(g2, n)
        after = _state(g2, n)
        assert abs(abs(np.vdot(before, after)) - 1) < 1e-9


def test_qubit_minimal_pool_is_complete():
    """Tang 2021 App. B/C: the 2n - 2 operators are complete, i.e. they can rotate any real state into any other
    (transitive action on the real unit sphere; not the full so(2^n)). Check: at a random real state psi the
    tangent vectors {A psi : A in the (exact, string-closure) Lie algebra} span d - 1 dimensions."""
    from hpcqc.core.generators import PauliSum
    from hpcqc.dla.pauli import string_closure
    from hpcqc.problems.pools import qubit_minimal

    rng = np.random.default_rng(2028)
    for n in (2, 3, 4):
        gens = [(int(x), int(z)) for g in qubit_minimal(n) for _, x, z in g.terms]
        assert len(gens) == 2 * n - 2
        S, _ = string_closure(gens)
        d = 2**n
        psi = rng.normal(size=d) + 0j
        V = np.array([PauliSum("P", n, [(1.0, x, z)]).matvec(psi) for x, z in S])
        assert np.allclose(V.real, 0) or np.allclose(V.imag, 0)  # odd-Y strings: i P is real
        assert np.linalg.matrix_rank(np.hstack([V.real, V.imag]), tol=1e-9) == d - 1, (n, len(S))
