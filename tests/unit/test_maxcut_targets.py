"""The spin glass and the second target of MaxCut (chance of the best cut instead of the average cut)."""

import numpy as np
import pytest

from hpcqc.problems import make_problem


def test_spin_glass_has_every_edge_and_both_signs():
    p = make_problem({"type": "maxcut", "n": 8, "graph": "spin_glass", "seed": 9000})
    w = np.array(p.meta["weights"])
    assert len(w) == 28 and (w < 0).any() and (w > 0).any()
    assert p.E0 == pytest.approx(p.meta["W"] - 2 * p.meta["C_max"])  # the best cut is the ground state
    assert p.meta["C_max"] >= p.meta["greedy"] > 0


def test_a_mix_of_two_cuts_passes_r_but_not_the_best_cut():
    spec = {"type": "maxcut", "n": 3, "edges": [[0, 1, 1.0], [1, 2, 0.05]]}  # cutting only the strong edge: r = 0.952
    a, b = make_problem(spec), make_problem({**spec, "target": "best_cut"})
    psi = np.zeros(8, complex)
    psi[0b010] = psi[0b011] = 2**-0.5  # best cut (1.05) and second best (1.00), half of the shots each
    m = a.metrics(psi)
    assert m["r"] > 0.95 and m["p1"] == pytest.approx(0.5) and m["p_opt"] == pytest.approx(0.5)
    assert a.reached(m) and not b.reached(m)
    psi[0b011], psi[0b010] = 0.4, 0.84**0.5
    assert b.reached(b.metrics(psi))
    with pytest.raises(ValueError, match="target"):
        make_problem({**spec, "target": "x"})


def test_near_best_cuts_count_for_p1():
    p = make_problem({"type": "maxcut", "n": 3, "edges": [[0, 1, 1.0], [1, 2, 0.005]], "target": "best_cut"})
    psi = np.zeros(8, complex)
    psi[0b011] = 1  # misses 0.5 % of the best cut
    m = p.metrics(psi)
    assert m["p_opt"] == 0 and m["p1"] == 1 and p.reached(m)
