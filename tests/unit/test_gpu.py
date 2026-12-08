"""N12: the GPU engine (CuPy) equals the CPU engine on every generator kind. Skipped without CuPy/CUDA."""

import numpy as np
import pytest
from test_engine import random_circuit

from hpcqc.core.ir import Op
from hpcqc.problems import make_problem
from hpcqc.sim import device as D
from hpcqc.sim import numpy_sv as sv

pytestmark = pytest.mark.skipif(D.cupy() is None, reason="CuPy / CUDA not available")


def both(fn):
    """Run fn() on the CPU and on the GPU; restore the mode."""
    old = D.mode()
    try:
        D.configure("cpu")
        a = fn()
        D.configure("gpu")
        b = fn()
    finally:
        D.configure(old)
    return a, b


def _check(ops, x, psi0, H, gens):
    def f():
        E, g = sv.energy_grad(ops, x, psi0, H)
        return (
            E,
            g,
            sv.run(ops, x, psi0),
            sv.cand_grads(sv.run(ops, x, psi0), H, gens),
            sv.metric_rank(ops, x, psi0),
            sv.pool_metric(sv.run(ops, x, psi0), gens[:6]),
        )

    (E1, g1, p1, c1, r1, m1), (E2, g2, p2, c2, r2, m2) = both(f)
    assert isinstance(p2, np.ndarray) and isinstance(g2, np.ndarray)
    assert abs(E1 - E2) < 1e-10
    assert np.allclose(g1, g2, atol=1e-10)
    assert np.allclose(p1, p2, atol=1e-10)
    assert np.allclose(c1, c2, atol=1e-10)
    assert np.allclose(m1, m2, atol=1e-10)
    assert r1 == r2


def test_N12_gpu_pauli_gates_and_cost():
    """Pauli exponentials (commuting and not), Pauli-diagonal cost, CX/CZ/H fixed gates, a molecular H."""
    rng = np.random.default_rng(5)
    pr = make_problem({"preset": "maxcut6"})
    ops, x = random_circuit(6, rng, L=12)
    ops = [Op(pr.HC, len(x), 1.0)] + ops
    x = np.append(x, 0.3)
    _check(ops, x, pr.psi0, pr.H, pr.pool("multi_qubit"))
    h2 = make_problem({"preset": "h2"})
    ops, x = random_circuit(4, rng, L=10)
    _check(ops, x, h2.psi0, h2.H, h2.pool("qubit"))


def test_N12_gpu_fermionic_and_feasible():
    """Antisymmetric (fermionic) generators; feasible-subspace permutations, diagonal cost and dense H_M."""
    rng = np.random.default_rng(6)
    h4 = make_problem({"preset": "h4"})
    pool = h4.pool("fermionic")
    ops = [Op(pool[int(i)], k, 1.0) for k, i in enumerate(rng.choice(len(pool), 8, replace=False))]
    _check(ops, rng.normal(size=8) * 0.3, h4.psi0, h4.H, pool)
    t = make_problem({"preset": "tsp5f"})
    pool = t.pool("city")
    ops = [Op(t.HC, 0, 1.0), Op(t.mixer, 1, 1.0)] + [
        Op(pool[int(i)], 2 + k, 1.0) for k, i in enumerate(rng.choice(len(pool), 5, replace=False))
    ]
    _check(ops, rng.normal(size=7) * 0.5, t.psi0, t.H, pool)


def test_N12_auto_threshold():
    old = D.mode()
    try:
        D.configure("auto", min_dim=1 << 17)
        assert not D.use_gpu(1 << 10) and D.use_gpu(1 << 18)
    finally:
        D.configure(old, min_dim=1 << 15)
