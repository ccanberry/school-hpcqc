"""VAns must go on when its simplification leaves fewer gates than qubits (H6 from Hartree-Fock, 2026-12-16)."""

import pytest

from hpcqc.core.policy import Ctx, grow
from hpcqc.methods.registry import make_policy
from hpcqc.problems import make_problem


@pytest.mark.parametrize("left", [0, 1, 3])
def test_insertion_into_a_short_circuit(left):
    pr = make_problem({"preset": "h4"})
    pol = make_policy("vans", iterations=1, seed=0)
    grow(pol, Ctx(pr))
    assert pol.n == 8
    for _ in range(20):
        gates = [["rx", (q,), 0.1] for q in range(left)]
        first = [list(g) for g in gates]
        pol._insert(gates, 1.0)
        assert gates[:left] == first and len(gates) >= left + 3
