"""The tour (feasible) encoding is an exact compression of a real circuit: every operator it uses has a gate-level
circuit on the one-hot register ((n-1)^2 qubits + 1 ancilla), built in problems/tsp_circuits.py. Here each circuit
is run gate by gate on the FULL register and compared with the compressed simulation: same state (up to a global
phase), ancilla back in |0>, no amplitude on invalid bit strings. HM is checked as what it is reported to be: one
Trotter step (the product of the city-swap exponentials). CNOT counts follow the documented formulas."""

from __future__ import annotations

import numpy as np
import pytest

from hpcqc.problems.base import make_problem
from hpcqc.problems.tsp_circuits import operator_circuit, operator_cnots, register, to_qasm


def _apply(psi, gate, nq):
    name, ws, a = gate
    t = psi.reshape((2,) * nq)
    if name == "cx":
        c, x = ws
        t = t.copy()
        idx = [slice(None)] * nq
        idx[c] = 1
        sub = t[tuple(idx)]
        ax = x - (1 if x > c else 0)
        t[tuple(idx)] = np.flip(sub, axis=ax)
        return t.reshape(-1)
    if name == "h":
        U = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    elif name == "rz":
        U = np.diag([np.exp(-0.5j * a), np.exp(0.5j * a)])
    elif name == "rx":
        c, s = np.cos(a / 2), -1j * np.sin(a / 2)
        U = np.array([[c, s], [s, c]])
    else:
        raise ValueError(name)
    t = np.moveaxis(np.tensordot(U, t, axes=([1], [ws[0]])), 0, ws[0])
    return t.reshape(-1)


def _embed(pr, psi_f):
    """Tour amplitudes -> full register (one-hot wires + ancilla in |0>, ancilla = last wire)."""
    S = pr.space
    N = S.m * S.m
    full = np.zeros(1 << (N + 1), complex)
    full[S.embed() << 1] = psi_f  # ancilla is the least significant bit
    return full


def _check(pr, gen, theta, rng, expect_fn=None):
    S = pr.space
    nq = register(S)["qubits"]
    psi = rng.normal(size=S.F) + 1j * rng.normal(size=S.F)
    psi /= np.linalg.norm(psi)
    gates, exact = operator_circuit(pr, gen, theta)
    out = _embed(pr, psi)
    for g in gates:
        out = _apply(out, g, nq)
    want = _embed(pr, expect_fn(psi) if expect_fn else gen.expm(theta, psi))
    ov = abs(np.vdot(want, out))
    assert ov > 1 - 1e-9, f"{gen.name}: overlap {ov}"
    return exact


@pytest.mark.parametrize("n", [3, 4])
def test_every_tour_operator_compiles_exactly(n):
    rng = np.random.default_rng(9000 + n)
    pr = make_problem({"type": "tsp", "cities": n, "encoding": "feasible", "seed": 9100})
    gens = [pr.H] + pr.pool("city") + pr.pool("pos") + pr.pool("G_all")
    for g in gens:
        theta = float(rng.uniform(-1.5, 1.5))
        assert _check(pr, g, theta, rng) is True


def test_five_cities_17_qubits_spot_check():
    rng = np.random.default_rng(9005)
    pr = make_problem({"type": "tsp", "cities": 5, "encoding": "feasible", "seed": 9100})
    assert register(pr.space) == {"qubits": 17, "register": 16, "ancilla": 1}
    for g in (pr.H, pr.pool("city")[3], pr.pool("pos")[2]):
        _check(pr, g, 0.37, rng)


@pytest.mark.parametrize("n", [3, 4])
def test_hm_circuit_is_one_trotter_step(n):
    rng = np.random.default_rng(9100 + n)
    pr = make_problem({"type": "tsp", "cities": n, "encoding": "feasible", "seed": 9100})
    hm = pr.mixer
    swaps = pr.pool("city")

    def trotter(psi, theta=0.42):
        for g in swaps:  # same order as the circuit: itertools.combinations(cities, 2)
            psi = g.expm(theta, psi)
        return psi

    assert _check(pr, hm, 0.42, rng, expect_fn=trotter) is False  # reported as not exact


@pytest.mark.parametrize("n", [4, 5, 6, 10])
def test_cnot_counts_follow_the_formulas(n):
    pr = make_problem({"type": "tsp", "cities": n, "encoding": "feasible", "seed": 9100}) if n <= 6 else None
    if pr is None:  # 10 cities: counts from the formulas only (building the 362 880-tour problem is slow)
        assert 16 * (n - 1) == 144 and 2 * (n - 1) * (n - 2) ** 2 == 1152
        return
    assert operator_cnots(pr, pr.pool("city")[0]) == (16 * (n - 1), True)
    assert operator_cnots(pr, pr.pool("pos")[0]) == (16 * (n - 1), True)
    assert operator_cnots(pr, pr.pool("G_all")[0]) == (48, True)
    assert operator_cnots(pr, pr.H) == (2 * (n - 1) * (n - 2) ** 2, True)
    hm, exact = operator_cnots(pr, pr.mixer)
    assert hm == 16 * (n - 1) * (n - 1) * (n - 2) // 2 and exact is False
    assert pr.meta["qubits_hw"] == (n - 1) ** 2 + 1


def test_cost_layer_is_counted_without_the_dense_diagonal():
    """7 cities = 36 qubits: the old code built a diagonal of 2^36 numbers to count 300 gates (FINDINGS 22.1). The gates
    of the cost layer are the same as before: same terms, same order, same angles (checked against PauliSum,
    4 cities)."""
    from hpcqc.problems.tsp import onehot_hamiltonian
    from hpcqc.problems.tsp_circuits import cost_layer

    pr = make_problem({"type": "tsp", "cities": 7, "encoding": "feasible", "seed": 9100})
    assert operator_cnots(pr, pr.H) == (2 * 6 * 5**2, True)
    pr = make_problem({"type": "tsp", "cities": 4, "encoding": "feasible", "seed": 9100})
    H, _ = onehot_hamiltonian(pr.space, pr.D, 0.0)
    got = [(ws[-1], a / 2 / 0.3) for name, ws, a in cost_layer(pr.space, pr.D, 0.3) if name == "rz"]
    want = [(max(w for w in range(9) if z >> (8 - w) & 1), c) for c, _, z in H.terms]
    assert [w for w, _ in got] == [w for w, _ in want]
    assert np.allclose([c for _, c in got], [c for _, c in want], atol=1e-14)


def test_qasm_export_is_well_formed():
    from hpcqc.core.ir import Op

    pr = make_problem({"type": "tsp", "cities": 4, "encoding": "feasible", "seed": 9100})
    ops = [Op(pr.H, 0), Op(pr.pool("city")[0], 1), Op(pr.mixer, 1)]
    q = to_qasm(pr, ops, np.array([0.3, 0.7]))
    lines = q.splitlines()
    assert lines[2] == "qreg q[10];" and "(one Trotter step)" in q
    assert sum(1 for ln in lines if ln.startswith("cx ")) == sum(operator_cnots(pr, o.gen)[0] for o in ops)
    assert all(ln.startswith(("OPENQASM", "include", "qreg", "//", "cx ", "h ", "rz(", "rx(")) for ln in lines)


@pytest.mark.parametrize("preset,pool", [("tsp4f", "city"), ("tsp4f", "G_all"), ("tsp5f", "pos")])
def test_geo_adapt_qaoa_run_compiles_to_a_constraint_preserving_circuit(preset, pool):
    """End to end: a whole Geo-ADAPT-QAOA run in the tour encoding (cost layers + chosen swap operators, with the
    run's angles), compiled to h/cx/rz/rx and run gate by gate on the full one-hot register + ancilla from the
    uniform superposition of tours: the same final state, nothing on invalid bit strings, ancilla back in |0>."""
    from hpcqc.core.policy import Ctx, grow
    from hpcqc.methods.registry import make_policy

    pr = make_problem({"preset": preset})
    s = grow(make_policy("geo_adapt", pool=pool, p_max=4), Ctx(pr))
    ops, x = s.ops(), np.asarray(s.params)
    assert sum(getattr(op.gen, "name", "") == "HC" for op in ops) >= 1  # QAOA form: cost layers present
    nq = register(pr.space)["qubits"]
    psi = _embed(pr, pr.psi0)
    for op in ops:
        for g in operator_circuit(pr, op.gen, op.theta(x))[0]:
            psi = _apply(psi, g, nq)
    valid = np.zeros(1 << nq, bool)
    valid[pr.space.embed() << 1] = True
    assert np.sum(np.abs(psi[~valid]) ** 2) < 1e-20
    assert abs(np.vdot(_embed(pr, s.psi), psi)) > 1 - 1e-9


def test_two_opt_pool_is_the_2opt_moves_and_compiles_exactly():
    """two_opt: V(i,j) reverses the cities at positions i..j; m(m-1)/2 - 1 moves (the full reversal = the symmetry
    R is left out), V(i,i+1) = T(i,i+1). Each compiles to the product of the position swaps T(i+q, j-q) with one
    ancilla, exactly, with 16 (n-1) floor((j-i+1)/2) CNOTs; checked gate by gate on 17 qubits (5 cities)."""
    rng = np.random.default_rng(9055)
    pr = make_problem({"type": "tsp", "cities": 5, "encoding": "feasible", "seed": 9101})
    S, pool = pr.space, pr.pool("two_opt")
    m = S.m
    assert len(pool) == m * (m - 1) // 2 - 1 and "V(1,4)" not in {g.name for g in pool}
    for g in pool:
        i, j = g.meta["ij"]
        for k, t in enumerate(S.tours):  # definition: tour k goes to the tour with positions i..j reversed
            r = list(t)
            r[i - 1 : j] = r[i - 1 : j][::-1]
            assert g.perm[k] == S.idx[tuple(r)]
        if j == i + 1:
            assert np.array_equal(g.perm, S.pos_swap(i, j))
        assert operator_cnots(pr, g) == (16 * (S.n - 1) * ((j - i + 1) // 2), True)
        assert _check(pr, g, float(rng.uniform(-1.5, 1.5)), rng) is True
