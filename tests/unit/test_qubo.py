"""Problems with single-variable terms (QUBO), independent sets with a penalty, and UCCSD."""

import itertools
import math

import numpy as np
import pytest

from hpcqc.core.circuit_cost import generator_cnots
from hpcqc.experiments import replay as R
from hpcqc.experiments.config import expand, load_config
from hpcqc.experiments.runner import run_one
from hpcqc.methods.catalog import AdaptPolicy  # noqa: F401  (registration)
from hpcqc.problems.base import make_problem
from hpcqc.problems.qcbo import bits_table


def _state(d, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)


def _runs(tmp_path, problem, methods):
    cfg = load_config(
        {
            "name": "t",
            "problems": [problem],
            "methods": methods,
            "trace": {"verbosity": 0, "file": False},
            "optimizers": [{"name": "bfgs", "gtol": 1e-7, "maxiter": 300}],
            "diagnostics": {"dla": {"enabled": False}, "metric_rank": False},
            "output": {"dir": str(tmp_path), "plots": False, "events": False},
        }
    )
    return [run_one(r, cfg) for r in expand(cfg)[0]]


def test_energy_is_the_cost_as_drawn():
    p = make_problem({"type": "qubo", "n": 6, "seed": 9700})
    x, raw = bits_table(6).astype(float), p.meta["raw"]
    F = x @ np.array(raw["linear"]) + sum(c * x[:, i] * x[:, j] for i, j, c in raw["quadratic"])
    assert len(raw["quadratic"]) == 15 and max(map(abs, raw["linear"])) <= 1
    psi = _state(64)
    m, w = p.metrics(psi), np.abs(psi) ** 2
    assert m["E_abs"] == pytest.approx(w @ F) and p.E0 + p.offset == pytest.approx(F.min())
    near = F <= F.min() + 0.01 * np.ptp(F)
    assert m["p1"] == pytest.approx(w[near].sum()) and m["p_opt"] == pytest.approx(w[np.argmin(F)])


def test_only_the_single_terms_break_the_mirror():
    with_terms = make_problem({"type": "qubo", "n": 5, "seed": 9700})
    without = make_problem({"type": "qubo", "n": 5, "seed": 9700, "single": 0})
    diagonal = lambda p: np.array([p.energy(e) for e in np.eye(32, dtype=complex)])  # noqa: E731
    a, b = diagonal(with_terms), diagonal(without)
    assert np.allclose(b, b[::-1]) and not np.allclose(a, a[::-1])


@pytest.mark.parametrize("graph", ["3regular", "er"])
def test_penalty_gives_the_largest_independent_sets(graph):
    p = make_problem({"type": "mis_qubo", "n": 8, "graph": graph, "seed": 9700})
    E = p.meta["edges"]
    same = make_problem({"type": "mis", "n": 8, "graph": graph, "seed": 9700})
    assert sorted(map(tuple, E)) == sorted(map(tuple, same.meta["graph_edges"]))
    sets = [
        c for k in range(9) for c in itertools.combinations(range(8), k) if not any(a in c and b in c for a, b in E)
    ]
    top = max(map(len, sets))
    assert p.meta["largest_set"] == top == same.meta["best_size"] and p.E0 + p.offset == pytest.approx(-top)
    best = [sum(1 << (7 - i) for i in c) for c in sets if len(c) == top]
    psi = np.zeros(256, dtype=complex)
    psi[best] = len(best) ** -0.5
    assert p.metrics(psi)["p1"] == pytest.approx(1) and p.energy(psi) + p.offset == pytest.approx(-top)


def test_list_without_the_sum_of_all_y():
    p = make_problem({"type": "qubo", "n": 5, "seed": 9700})
    a, b = ([g.name for g in p.pool(k)] for k in ("multi_qubit", "multi_qubit_no_sum_y"))
    assert set(a) - set(b) == {"sumY"} and len(a) == len(b) + 1


def test_operator_lists_of_tetris():
    """Anastasiou 2024, Sec. II D: every combination of qubits that keeps the spin"""
    p = make_problem({"type": "molecule", "name": "H4"})
    qe, strings = p.pool("qeb_sz"), p.pool("qubit_even")
    pairs, mixed, equal = 2 * math.comb(4, 2), math.comb(4, 2) ** 2, 2 * math.comb(4, 4)
    assert len(qe) == pairs + 2 * mixed + 3 * equal and len(strings) == 2 * pairs + 8 * (mixed + equal)
    assert {g.name for g in p.pool("qeb_sz")} <= {g.name for g in p.pool("qeb_all")}
    assert {g.name for g in p.pool("qubit")} <= {g.name for g in strings}
    assert {generator_cnots(g) for g in strings} == {2, 6}


def test_uccsd_is_one_fixed_circuit(tmp_path):
    a, b = (_runs(tmp_path / x, {"preset": "h4"}, [{"name": m}])[0] for x, m in (("a", "uccsd"), ("b", "adapt_vqe")))
    pool = make_problem({"preset": "h4"}).pool("fermionic")
    names = [o["gen"] for o in a["circuit"]["ops"]]
    kinds = [{g.name: g.meta["type"] for g in pool}[k] for k in names]
    assert sorted(names) == sorted(g.name for g in pool) and len(a["steps"]) <= 2
    assert kinds == sorted(kinds)  # doubles before singles
    assert 0 <= a["final"]["metrics"]["err"] < 1.6e-3 and a["circuit"]["params"] != [0.0] * len(names)
    assert abs(b["final"]["metrics"]["err"]) < 1.6e-3


CASES = {
    "qubo": (
        {"type": "qubo", "n": 5, "seed": 9000},
        [
            {"name": "adapt_qaoa", "params": {"pool": "multi_qubit", "p_max": 2}},
            {"name": "falqon", "params": {"layers": 3}},
        ],
    ),
    "no_single_terms": ({"type": "qubo", "n": 5, "seed": 9000, "single": 0}, [{"name": "qaoa", "params": {"p": 1}}]),
    "sets": (
        {"type": "mis_qubo", "n": 6, "seed": 9000},
        [{"name": "qaoa", "params": {"p": 1}}, {"name": "tetris_adapt", "params": {"pool": "multi_qubit", "p_max": 1}}],
    ),
    "uccsd": (
        {"preset": "h2"},
        [
            {"name": "uccsd"},
            {"name": "tetris_adapt", "params": {"pool": "qubit_even", "p_max": 1}},
            {"name": "tetris_adapt", "params": {"pool": "qeb_sz", "p_max": 1}},
        ],
    ),
}


@pytest.mark.parametrize("case", CASES)
def test_pennylane_gets_the_same_numbers(tmp_path, case):
    pytest.importorskip("pennylane")
    _runs(tmp_path, *CASES[case])
    rows = R.replay([str(tmp_path)], "pennylane", jobs=2)
    assert len(rows) == len(CASES[case][1])
    assert [r["verdict"] for r in rows] == ["same"] * len(rows), R.table(rows)


@pytest.mark.parametrize("pool", ["fermionic_gen", "fermionic_singlet"])
def test_sums_of_excitations_are_applied_exactly(pool):
    """the short formula with the levels of the operator against the general routine"""
    import scipy.sparse.linalg as spla

    p = make_problem({"type": "molecule", "name": "H4"})
    combined = [g for g in p.pool(pool) if not g._cubic]
    assert len(combined) >= 14 and all(g.levels() is not None and len(g.levels()) <= 6 for g in combined)
    psi, rng = _state(256, 3), np.random.default_rng(4)
    for g in combined[::3]:
        t = rng.uniform(-6, 6)
        assert np.allclose(g.expm(t, psi), spla.expm_multiply(t * g.A, psi), atol=1e-11)


def test_singlet_list_keeps_the_total_spin():
    """Vaquero-Sabater 2025, Eq. S1 to S6: every operator commutes with the spin ladder operator, and has norm 1/sqrt 2
    on the start"""
    import pennylane as qml

    from hpcqc.problems import molecules as M

    p = make_problem({"type": "molecule", "name": "H4"})
    up = [qml.FermiC(2 * k) * qml.FermiA(2 * k + 1) for k in range(4)]
    S = sum(M._sentence_matrix(M._jw_dict(qml.jordan_wigner(o, ps=True), 8), 8) for o in up).tocsr()
    P = p.pool("fermionic_singlet")
    assert len(P) == 14  # 4 singles; 4 + 2 + 2 + 2 doubles
    for g in P:
        assert abs(g.A @ S - S @ g.A).max() < 1e-12 and np.linalg.norm(g.A @ p.psi0) == pytest.approx(0.5**0.5)


def test_big_sums_as_one_table():
    """a Hamiltonian with many strings is applied as one sparse table: same numbers"""
    import hpcqc.core.generators as G

    n, rng = 10, np.random.default_rng(5)
    terms = [(float(rng.normal()), int(x), int(z)) for x, z in rng.integers(0, 1 << n, (300, 2))]
    H, psi = G.PauliSum("H", n, terms), _state(1 << n, 6)
    slow = sum(c * H.term_apply(k, psi) for k, c in enumerate(H.c))
    assert len(H.terms) >= G.TABLE_FROM and np.allclose(H.matvec(psi), slow, atol=1e-11) and H._table is not None
