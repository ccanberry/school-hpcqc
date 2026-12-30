"""Not-all-equal 3-SAT and quantum dropout on whole clauses (Wang et al. 2023)."""

import numpy as np
import pytest

from hpcqc.methods.grow.dropout import DropoutPolicy, kept_clauses
from hpcqc.problems.base import make_problem
from hpcqc.problems.nae3sat import cooling


@pytest.mark.parametrize("hard", [True, False])
def test_the_puzzle_has_one_solution(hard):
    p = make_problem({"type": "nae3sat", "n": 8, "seed": 9700, "hard": hard})
    d, m = np.real(np.diag(p.H.dense())), len(p.meta["clauses"])
    best = np.flatnonzero(d < d.min() + 1e-9)
    assert d.min() == pytest.approx(-m) and sorted(best) == [0b00001111, 0b11110000]
    assert np.allclose(sum(np.real(np.diag(c.dense())) for c in p.clauses), d)


def test_dropout_leaves_out_whole_clauses():
    p = make_problem({"type": "nae3sat", "n": 8, "seed": 9701})
    pol = DropoutPolicy(n_ex=6)
    cand, ex, _ = pol._candidates(p.HC, p.clauses)
    vals = np.array([np.real(np.diag(c.dense()))[ex] for c in p.clauses])
    assert set(np.unique(vals)) <= {-1.0, 3.0}
    assert set(cand) == set(np.flatnonzero((vals < 0).all(1)))  # no low wrong answer breaks a clause that may go
    mask = np.ones(len(p.clauses), bool)
    mask[0] = False
    g = kept_clauses(p.clauses, p.HC, mask, "x")
    assert np.allclose(np.diag(g.dense()) + np.diag(p.clauses[0].dense()), np.diag(p.H.dense()))


def test_cooling_finds_easy_puzzles():
    p = make_problem({"type": "nae3sat", "n": 8, "seed": 9702, "hard": False})
    assert cooling(8, p.meta["clauses"], trials=200, steps=3000) > 0.8
