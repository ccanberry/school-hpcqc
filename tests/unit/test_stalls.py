"""Stall classification (hpcqc.diagnostics.stalls): the identities it rests on and its block/floor pieces."""

import numpy as np

from hpcqc.diagnostics import stalls as ST
from hpcqc.problems.base import make_problem


def _herm_basis(d):
    """HS-orthonormal Hermitian basis of u(d)."""
    B = []
    for i in range(d):
        M = np.zeros((d, d), complex)
        M[i, i] = 1
        B.append(M)
        for j in range(i + 1, d):
            M = np.zeros((d, d), complex)
            M[i, j] = M[j, i] = 2**-0.5
            B.append(M)
            M = np.zeros((d, d), complex)
            M[i, j], M[j, i] = -1j * 2**-0.5, 1j * 2**-0.5
            B.append(M)
    return np.array(B)


def test_full_gradient_norm_is_twice_the_variance():
    rng = np.random.default_rng(9000)
    d = 5
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = (A + A.conj().T) / 2
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    E = np.vdot(psi, H @ psi).real
    var = np.vdot(H @ psi, H @ psi).real - E * E
    a = np.array([2 * np.imag(np.vdot(H @ psi, X @ psi)) for X in _herm_basis(d)])
    assert np.isclose(np.sum(a * a), 2 * var)
    # and each a_k is the derivative of the energy along exp(-i t X_k)
    X = _herm_basis(d)[3]
    t = 1e-6
    from scipy.linalg import expm

    p2 = expm(-1j * t * X) @ psi
    assert np.isclose((np.vdot(p2, H @ p2).real - E) / t, a[3], atol=1e-5)


def test_float_block_matches_exact_block():
    pr = make_problem({"preset": "tsp4f"})
    gens = pr.pool("city") + [pr.HC]
    info = ST.exact_block_algebra(pr.psi0, gens, time_cap_s=60)
    Q = ST.float_block(pr.psi0, gens)
    assert info["block_size"] == Q.shape[1]
    assert np.allclose(Q.conj().T @ Q, np.eye(Q.shape[1]), atol=1e-10)


def test_tsp_city_pool_block_holds_a_ground_state():
    # the uniform start lies in the reversal-symmetric sector, and so does (tour + reversed tour) of an optimal tour
    r = ST.pool_floor({"preset": "tsp5f"}, "city", True, time_cap_s=60)
    assert r["ground_in_block"] and abs(r["floor_minus_E0"]) < 1e-9
    assert r["block_size"] == r["block_size_float"] == 12  # R+ sector of the 24 tours
    # the algebra on the block is NOT necessarily all of u(12): on this instance it is 79-dimensional, so the floor
    # is only a lower bound here (floor_exact False)
    assert r["floor_exact"] == r["algebra_full_on_block"]


def test_classify_order():
    base = {"reached": False, "var_rel": 0.1, "width": 1.0, "floor_exact": True, "E_minus_floor": 0.3}
    assert ST.classify({**base, "reached": True}) == "target"
    assert ST.classify({**base, "var_rel": 0.0}) == "eigenstate"
    assert ST.classify({**base, "f_alg": 0.0, "E_minus_floor": 0.0}) == "algebra"
    assert ST.classify({**base, "f_alg": 0.0}) == "trapped"
    assert ST.classify({**base, "f_alg": 0.0, "floor_exact": False}) == "stationary"
    assert ST.classify({**base, "f_alg": 0.5, "f_pool": 0.0, "f_layer": 0.0}) == "pool"
    assert ST.classify({**base, "f_alg": 0.5, "f_pool": 0.0, "f_layer": 0.2}) == "visible"
