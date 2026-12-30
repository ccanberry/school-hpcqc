"""ties: first (core/ties.py): equally good operators are taken in the order of the pool, whatever the rounding."""

import numpy as np
import pytest

from hpcqc.core.policy import Ctx, grow
from hpcqc.core.ties import best, not_smaller, ranking
from hpcqc.methods.registry import make_policy
from hpcqc.problems import make_problem
from hpcqc.sim import numpy_sv as sv


def test_rounding_does_not_change_the_order():
    s = np.array([0.5, 1.5, 0.2, 1.5, 0.5, 1.5])
    rng = np.random.default_rng(0)
    for _ in range(50):
        noisy = s + rng.normal(size=6) * 1e-15
        assert ranking(noisy, "first").tolist() == [1, 3, 5, 0, 4, 2] and best(noisy, "first") == 1
    assert {best(s + rng.normal(size=6) * 1e-15) for _ in range(50)} == {1, 3, 5}  # without the switch rounding decides


def test_real_differences_and_empty_cases():
    s = np.array([1.0, 1.0 + 1e-6, -np.inf, -np.inf])
    assert ranking(s, "first").tolist() == [1, 0, 2, 3]
    assert ranking([], "first").size == 0 and ranking(np.zeros(3), "first").tolist() == [0, 1, 2]
    assert not_smaller(1.0, 1.0 + 1e-15, "first") and not not_smaller(1.0, 1.1, "first")
    assert not not_smaller(1.0, 1.0 + 1e-15)
    with pytest.raises(ValueError, match="ties"):
        ranking([1.0, 2.0], "last")


class Rounded:
    """Our simulator with other rounding errors: every slope is off by up to 1e-15."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def __getattr__(self, name):
        f = getattr(sv, name)
        if name != "cand_grads":
            return f
        return lambda *a: f(*a) * (1 + 1e-15 * self.rng.normal(size=len(a[2])))


@pytest.mark.parametrize(
    "method,problem,params",
    [
        ("adapt_vqe", {"preset": "maxcut6"}, {"p_max": 4}),
        ("tetris_adapt", {"preset": "maxcut6"}, {"p_max": 3}),
        ("dynamic_adapt_qaoa", {"preset": "maxcut6"}, {"p_max": 4}),
        ("qubit_adapt", {"preset": "h2"}, {"p_max": 2}),
        ("pruned_adapt", {"preset": "h4"}, {"p_max": 4}),
    ],
)
def test_same_run_with_other_rounding(method, problem, params):
    runs = []
    for seed in range(4):
        pr = make_problem(problem)
        s = grow(make_policy(method, ties="first", **params), Ctx(pr, engine=Rounded(seed)))
        runs.append(([L.name for L in s.layers], s.E))
    assert all(r[0] == runs[0][0] and abs(r[1] - runs[0][1]) < 1e-7 for r in runs)


def test_random_draws_every_equally_good_operator_equally_often():
    s, rng, n = np.array([0.5, 1.5, 0.2, 1.5 + 3e-9, 1.5]), np.random.default_rng(1), 3000
    first = [best(s, "random", rng.permutation(5)) for _ in range(n)]
    assert set(first) == {1, 3, 4} and all(abs(first.count(k) / n - 1 / 3) < 0.05 for k in (1, 3, 4))
    assert best([1.0, 1.0 + 1e-4], "random", [0, 1]) == 1  # a real difference
    order = ranking(s, "random", rng.permutation(5)).tolist()
    assert sorted(order[:3]) == [1, 3, 4] and order[3:] == [0, 2]
    with pytest.raises(ValueError, match="random order"):
        ranking(s, "random")


CHOOSING = "adapt_vqe adapt_qaoa dynamic_adapt_qaoa tetris_adapt geo_adapt_diag nova_adapt pruned_adapt".split()


@pytest.mark.parametrize("method", CHOOSING)
def test_random_depends_only_on_the_seed(method):
    def run(seed, ties="random", problem=None):
        pr = make_problem(problem or {"type": "maxcut", "n": 8, "graph": "ring", "weighted": False})
        return [L.name for L in grow(make_policy(method, ties=ties, seed=seed, p_max=4), Ctx(pr)).layers]

    runs = [run(k) for k in range(5)]
    assert run(0) == runs[0] and len({tuple(r) for r in runs}) > 1  # repeatable, and different with another seed
    weighted = {"preset": "maxcut6"}  # different weights: only operators with the same effect are equally good
    assert len(run(1, problem=weighted)) == len(run(1, "first", weighted))


def test_one_group_or_several_on_a_ring():
    """Growing without cost layers on a ring: "first" lets one group grow (best cut), chance starts several groups."""
    def end(ties, seed):
        pr = make_problem({"type": "maxcut", "n": 10, "graph": "ring", "weighted": False})
        s = grow(make_policy("adapt_vqe", ties=ties, seed=seed, p_max=20), Ctx(pr))
        return s.E - pr.E0

    assert abs(end("first", 0)) < 1e-6
    assert np.mean([end("random", k) > 1e-6 for k in range(6)]) >= 0.5
