"""T1, N1, N2, T9, T20: engine correctness."""

import numpy as np
import pytest
from scipy.linalg import expm

from hpcqc.core.ir import FixedGate, Op
from hpcqc.problems import make_problem
from hpcqc.problems import pools as P
from hpcqc.sim import numpy_sv as sv


def random_circuit(n, rng, L=8):
    pool = P.multi_qubit(n) + P.exchange(n)
    ops = []
    k = 0
    for _ in range(L):
        g = pool[rng.integers(len(pool))]
        ops.append(Op(g, k, 1.0))
        k += 1
        if rng.random() < 0.4:
            a, b = rng.choice(n, 2, replace=False)
            ops.append(Op(FixedGate(rng.choice(["cx", "cz"]), (int(a), int(b)), n), None))
        if rng.random() < 0.3:
            ops.append(Op(FixedGate("h", (int(rng.integers(n)),), n), None))
    return ops, rng.normal(size=k)


def dense_run(ops, x, psi0):
    psi = psi0.copy()
    for op in ops:
        if isinstance(op.gen, FixedGate):
            psi = op.gen.dense() @ psi
        else:
            psi = expm(-1j * op.theta(x) * op.gen.dense()) @ psi
    return psi


def test_N1_engine_vs_dense():
    rng = np.random.default_rng(1)
    for n in (2, 3, 4, 5):
        ops, x = random_circuit(n, rng)
        psi0 = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        psi0 /= np.linalg.norm(psi0)
        assert np.allclose(sv.run(ops, x, psi0), dense_run(ops, x, psi0), atol=1e-10)


def test_N1_fermionic_exp_and_adjoint_fd():
    pr = make_problem({"preset": "h2"})
    pool = pr.pool("fermionic")
    for g in pool:
        assert np.allclose(g.expm(0.37, pr.psi0), expm(-1j * 0.37 * g.dense()) @ pr.psi0, atol=1e-12)
    rng = np.random.default_rng(2)
    ops, x = random_circuit(4, rng, L=6)
    H = pr.H
    E, gr = sv.energy_grad(ops, x, pr.psi0, H)
    fd = np.array(
        [
            (sv.energy(ops, x + 1e-6 * e, pr.psi0, H) - sv.energy(ops, x - 1e-6 * e, pr.psi0, H)) / 2e-6
            for e in np.eye(len(x))
        ]
    )
    assert np.max(np.abs(gr - fd)) < 1e-7


def test_N2_T9_candidate_gradients_fd():
    pr = make_problem({"preset": "maxcut6"})
    pool = pr.pool()[:40]
    psi = pr.HC.expm(0.3, pr.psi0)
    psi = P.sum_x(6).expm(0.2, psi)
    g = sv.cand_grads(psi, pr.H, pool)
    fd = np.array([(pr.energy(G.expm(1e-6, psi)) - pr.energy(G.expm(-1e-6, psi))) / 2e-6 for G in pool])
    assert np.max(np.abs(g - fd)) < 1e-6
    # FALQON signal is the same formula with (H_p, H_d): A = <i[H_d, H_p]>
    Hd = P.sum_x(6)
    A = 2 * np.imag(np.vdot(pr.H.matvec(psi), Hd.matvec(psi)))
    Hm, Dm = pr.H.dense(), Hd.dense()
    assert abs(A - np.real(np.vdot(psi, 1j * (Dm @ Hm - Hm @ Dm) @ psi))) < 1e-10


def test_T9_single_tour_zero_gradients():
    pr = make_problem({"preset": "tsp4f"})
    psi = np.zeros(pr.d, complex)
    psi[0] = 1
    for pool in ("city", "pos", "G_all"):
        assert np.allclose(sv.cand_grads(psi, pr.H, pr.pool(pool)), 0)


def test_T20_adapt_vqe_gradient():
    for name in ("h2", "h4"):
        pr = make_problem({"preset": name})
        pool = pr.pool("fermionic")
        g = sv.cand_grads(pr.psi0, pr.H, pool)
        fd = np.array([(pr.energy(G.expm(1e-6, pr.psi0)) - pr.energy(G.expm(-1e-6, pr.psi0))) / 2e-6 for G in pool])
        assert np.max(np.abs(g - fd)) < 1e-6
        singles = [i for i, G in enumerate(pool) if G.name.startswith("s")]
        assert np.allclose(g[singles], 0, atol=1e-7)  # Brillouin, up to HF convergence
        # spec 4.1: g_j = 2 psi^T H A_j psi (real form)
        A = [G.A for G in pool]
        psi = np.real(pr.psi0)
        g2 = np.array([2 * psi @ (pr.H.dense().real @ (a @ psi)) for a in A])
        assert np.allclose(np.abs(g), np.abs(g2), atol=1e-10)


def test_T1_pennylane_equals_numpy():
    pytest.importorskip("pennylane")
    from hpcqc.sim.pennylane_backend import PennyLaneEngine

    rng = np.random.default_rng(3)
    pr = make_problem({"preset": "maxcut6"})
    eng = PennyLaneEngine("default.qubit")
    for _ in range(3):
        ops, x = random_circuit(6, rng, L=6)
        E1, g1 = sv.energy_grad(ops, x, pr.psi0, pr.H)
        E2, g2 = eng.energy_grad(ops, x, pr.psi0, pr.H)
        assert abs(E1 - E2) < 1e-10
        assert np.max(np.abs(g1 - g2)) < 1e-9


def test_N1_metric_rank_cached_equals_recomputed():
    """Incremental forward-mode tangents (policy logging) give the same metric rank as the O(L^2) recomputation,
    for circuits that only grow and after the old angles change (cache invalidation)."""
    rng = np.random.default_rng(11)
    pr = make_problem({"preset": "maxcut6"})
    ops, x = random_circuit(6, rng, L=14)
    cache = sv.TangentCache()
    for L in range(1, len(ops) + 1):
        sub = ops[:L]
        n_p = 1 + max([op.param for op in sub if op.param is not None], default=-1)
        assert sv.metric_rank_cached(cache, sub, x, pr.psi0, n_p) == sv.metric_rank(sub, x, pr.psi0, n_params=n_p)
    x2 = x + 0.1
    n_p = len(x)
    assert sv.metric_rank_cached(cache, ops, x2, pr.psi0, n_p) == sv.metric_rank(ops, x2, pr.psi0, n_params=n_p)
