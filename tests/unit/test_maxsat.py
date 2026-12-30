"""MaxSAT from a list of clauses (problems/maxsat.py)."""

import numpy as np
import pytest

from hpcqc.problems.base import make_problem

C = [[1, -2, 3], [-1, 2, 4], [2, 3, -4], [-3, -4, 1], [-1, -2, -3]]


def by_hand(b):
    return sum(not any((b[abs(v) - 1] == 1) == (v > 0) for v in c) for c in C)


def test_energy_is_the_number_of_broken_clauses():
    p = make_problem({"type": "maxsat", "n": 4, "clauses": C})
    d = np.real(np.diag(p.H.dense())) + p.offset
    want = [by_hand([z >> (3 - q) & 1 for q in range(4)]) for z in range(16)]
    assert np.allclose(d, want)
    assert p.E0 + p.offset == pytest.approx(min(want))
    psi = np.zeros(16, complex)
    psi[int(np.argmin(want))] = 1
    assert p.metrics(psi)["p1"] == 1 and p.metrics(psi)["r"] == pytest.approx(1)


def test_wrong_clauses_are_refused():
    for bad in ([[1, 1, 2]], [[0, 1, 2]], [[1, 2, 5]], []):
        with pytest.raises(ValueError, match="maxsat needs clauses"):
            make_problem({"type": "maxsat", "n": 4, "clauses": bad})
