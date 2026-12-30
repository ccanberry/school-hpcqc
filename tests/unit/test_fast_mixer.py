"""The mixer on many qubits at once gives the same state as qubit by qubit."""

import numpy as np
import pytest

from hpcqc.core import generators as G
from hpcqc.problems.pools import sum_x


@pytest.mark.parametrize("n", [13, 14, 15, 16])
def test_same_as_qubit_by_qubit(n, monkeypatch):
    rng = np.random.default_rng(1)
    psi = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
    psi /= np.linalg.norm(psi)
    fast = sum_x(n)
    odd = G.PauliSum("w", n, [(0.3 * (q + 1), 1 << (n - 1 - q), 0) for q in range(n) if q != 5])
    monkeypatch.setattr(G, "FAST_FROM", 99)
    for g, slow in ((fast, sum_x(n)), (odd, G.PauliSum("w", n, odd.terms))):
        assert g._single_x is not None and slow._single_x is None
        assert np.abs(g.expm(0.37, psi) - slow.expm(0.37, psi)).max() < 1e-14
        assert np.abs(g.matvec(psi) - slow.matvec(psi)).max() < 1e-13


def test_cost_layer_is_the_same():
    d = G.PauliSum("zz", 13, [(0.7, 0, 3), (-1.3, 0, 6), (0.2, 0, 4096)])
    assert np.abs(d._phase(0.83) - np.exp(-0.83j * d.diag)).max() < 1e-15


def test_other_sums_keep_the_old_path():
    assert sum_x(12)._single_x is None  # finished runs repeat to the last digit
    assert G.PauliSum("zz", 13, [(1.0, 0, 3), (1.0, 0, 6)])._single_x is None
    assert G.PauliSum("xx", 13, [(1.0, 3, 0), (1.0, 6, 0)])._single_x is None
