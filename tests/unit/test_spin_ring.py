"""TFIM on a ring, with the coupling along X: the exact energy of the free-fermion solution."""

import numpy as np
import pytest

from hpcqc.problems import make_problem


@pytest.mark.parametrize("n,J", [(4, 0.5), (8, 1.0), (8, 1.5)])
def test_ring_energy_by_formula(n, J):
    """E0 = -sum_k sqrt(1 + J^2 + 2 J cos k), k = (2 m + 1) pi / n (even number of spins, field 1)"""
    k = (2 * np.arange(n) + 1) * np.pi / n
    want = -np.sqrt(1 + J * J + 2 * J * np.cos(k)).sum()
    for c in "XZ":
        p = make_problem({"type": "tfim", "n": n, "h": 1.0, "J": J, "coupling": c, "periodic": True})
        assert p.E0 == pytest.approx(want, abs=1e-9)


def test_the_plain_chain_is_unchanged():
    a, b = make_problem({"preset": "tfim4"}), make_problem({"type": "tfim", "n": 4, "h": 0.5})
    assert a.E0 == b.E0 == pytest.approx(-3.42703408890808) and b.name == "tfim4"
    assert b.meta == {"h": 0.5, "start": "zero"}
