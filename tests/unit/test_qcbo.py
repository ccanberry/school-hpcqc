"""Yes/no problems with constraints, and FALQON-C on the example of its paper (Rahman 2025, Section 4 and Figure 2)."""

import numpy as np
import pytest

from hpcqc.problems.base import make_problem

PAPER = {"type": "qcbo", "linear": [-2, -5, -3], "quadratic": [[0, 1, -2]], "equalities": [[1, -1, -3, -1]]}


def _diag(g, off):
    return np.real(np.diag(g.dense())) + off


def test_the_example_of_the_paper():
    p = make_problem(PAPER)
    assert p.meta["penalty"] == 3 and p.meta["scale"] == 1
    assert np.allclose(_diag(p.H, p.offset), [3, -3, 7, 19, -2, -2, 18, 36])
    assert np.allclose(_diag(p.parts["cost"], p.parts["offsets"][0]), [0, -3, -5, -8, -2, -5, -9, -12])
    assert np.allclose(_diag(p.parts["penalty"], p.parts["offsets"][1]), [1, 0, 4, 9, 0, 1, 9, 16])
    psi = np.zeros(8, complex)
    psi[1] = 1
    m = p.metrics(psi)
    assert m["p_opt"] == m["feas"] == m["r"] == 1 and abs(m["err"]) < 1e-12 and p.reached(m)


@pytest.mark.parametrize("seed", range(9700, 9706))
def test_random_problems(seed):
    n = 3 + seed % 4
    p = make_problem({"type": "qcbo", "n": n, "seed": seed, "spread": 39})
    d, q = _diag(p.H, p.offset), p.parts
    assert np.ptp(d) == pytest.approx(39)
    F, W = _diag(q["cost"], q["offsets"][0]), _diag(q["penalty"], q["offsets"][1])
    assert np.allclose(d, F + q["penalty_weight"] * W) and W.min() == pytest.approx(0, abs=1e-9)
    ok = W < 1e-9
    assert d[~ok].min(initial=np.inf) > F[ok].min() and p.E0 + p.offset == pytest.approx(F[ok].min())


def test_one_problem_in_a_config_is_not_a_sweep():
    from hpcqc.experiments.config import expand_problems, problem_id

    assert expand_problems([PAPER]) == [PAPER]
    two = expand_problems([{**PAPER, "linear": [[1, 2, 3], [4, 5, 6]]}])
    assert [p["linear"] for p in two] == [[1, 2, 3], [4, 5, 6]] and len({problem_id(p) for p in two}) == 2


def test_wrong_input_is_refused():
    for bad in ({"linear": [1, 2], "equalities": [[1, 1]]}, {"linear": [1, 2], "quadratic": [[0, 2, 1]]},
                {"linear": [1, 2], "equalities": [[5, 1, 1]]}, {}):  # fmt: skip
        with pytest.raises(ValueError):
            make_problem({"type": "qcbo", **bad})


def test_exchanges_keep_valid_answers_valid():
    from hpcqc.problems.qcbo import exchange_operator, exchanges

    eq = [[-4, 1, 1, 2, 3, 0]]  # x0 + x1 + 2 x2 + 3 x3 = 4, x4 is free
    names = {(I, J) for I, J in exchanges(5, eq, sparse=False)}
    assert ((), (4,)) in names and ((0,), (1,)) in names  # a plain X, and a swap of equal weights
    assert any(set(I) | set(J) == {0, 1, 2} for I, J in names) and any(set(I) | set(J) == {0, 2, 3} for I, J in names)
    assert not any({0, 1} <= set(I) | set(J) and len(set(I) | set(J)) == 3 and 3 in set(I) | set(J) for I, J in names)
    p = make_problem({"type": "qcbo", "linear": [1, -2, 3, -4, 5], "equalities": eq, "start": "valid", "seed": 9700})
    assert "feasible_start" in p.tags and p.metrics(p.psi0)["feas"] == 1
    rng = np.random.default_rng(0)
    for pool in ("hw_chain", "hw_all"):
        psi = p.psi0
        for g in p.pool(pool):
            psi = g.expm(rng.uniform(-1, 1), psi)
        assert p.metrics(psi)["feas"] == pytest.approx(1) and len(p.pool(pool)) >= 3
    g = exchange_operator(5, (0,), (1,))
    v = np.zeros(32, complex)
    v[0b10000] = 1
    assert abs(g.matvec(v)[0b01000]) == 1


def test_one_angle_per_term():
    from hpcqc.methods.static.qaoa import single_terms

    p = make_problem({"preset": "maxcut6"})
    assert len(single_terms(p.HC)) == 9 and len(single_terms(p.mixer)) == 6
    psi, a = p.psi0, p.psi0
    for t in single_terms(p.HC) + single_terms(p.mixer):
        psi = t.expm(0.3, psi)
    assert np.allclose(psi, p.mixer.expm(0.3, p.HC.expm(0.3, a)))  # equal angles = plain QAOA


@pytest.mark.parametrize("I, J, cnots", [((0,), (1,), 4), ((0, 1), (2,), 16), ((0, 1), (2, 3), 48)])
def test_cnots_of_an_exchange(I, J, cnots):  # noqa: E741
    """an exchange of k variables = 2^(k-1) Pauli strings of length k, 2 (k - 1) CNOTs each"""
    from hpcqc.core.circuit_cost import generator_cnots
    from hpcqc.problems.qcbo import exchange_operator

    assert generator_cnots(exchange_operator(5, I, J)) == cnots
