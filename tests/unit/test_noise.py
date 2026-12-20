"""Noisy simulation of finished circuits: off by default, exact without errors, right on average."""

import itertools

import numpy as np
import pytest

from hpcqc.core.circuit_cost import circuit_cnots
from hpcqc.core.ir import FixedGate, Op
from hpcqc.diagnostics.noise import evaluate, gates_of
from hpcqc.experiments.config import ConfigError, expand, load_config
from hpcqc.experiments.runner import run_one
from hpcqc.problems import make_problem
from hpcqc.sim import noise as N
from hpcqc.sim import numpy_sv as SV

P = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}
GATES = [("h", (0,), None), ("cx", (0, 1), None), ("rz", (1,), 0.7), ("rx", (2,), 1.1), ("cx", (2, 0), None),
         ("ry", (1,), -0.4), ("cz", (1, 2), None), ("s", (0,), None), ("x", (1,), None), ("cx", (1, 2), None),
         ("h", (2,), None)]  # fmt: skip


def _kron(ops):
    out = np.eye(1)
    for o in ops:
        out = np.kron(out, o)
    return out


def _full(name, w, a, n):
    """the gate as a matrix, built independently of the engines"""
    one = {"h": np.array([[1, 1], [1, -1]]) / 2**0.5, "s": np.diag([1, 1j]), "x": P["X"]}
    if name in ("cx", "cz"):
        p0, p1, t = np.diag([1.0, 0.0]), np.diag([0.0, 1.0]), P["X"] if name == "cx" else P["Z"]
        f = lambda m: _kron([m.get(q, P["I"]) for q in range(n)])  # noqa: E731
        return f({w[0]: p0}) + f({w[0]: p1, w[1]: t})
    if name[0] == "r":
        one[name] = np.cos(a / 2) * P["I"] - 1j * np.sin(a / 2) * P[name[1].upper()]
    return _kron([one[name] if q == w[0] else P["I"] for q in range(n)])


def _density(noise, n=3):
    rho = np.zeros((2**n, 2**n), complex)
    rho[0, 0] = 1
    for g in GATES:
        U, p = _full(*g, n), float(N.rates([g], noise)[0])
        rho = U @ rho @ U.conj().T
        strings = [s for s in itertools.product("IXYZ", repeat=len(g[1])) if set(s) != {"I"}]
        K = [_kron([dict(zip(g[1], map(P.get, s))).get(q, P["I"]) for q in range(n)]) for s in strings]
        rho = (1 - p) * rho + p / len(K) * sum(k @ rho @ k.conj().T for k in K)
    return np.diag(rho).real


def test_mean_of_the_runs_is_the_exact_noisy_distribution():
    noise, B = N.Noise(0.1, 0.05, 0.0), 40000
    psi0 = np.eye(8)[0]
    q0, errs = N.sample_errors(GATES, noise, B, np.random.default_rng(1))
    assert q0 == pytest.approx(0.9**4 * 0.95**5)  # rz and s are free
    noisy = np.abs(N.run_dense(GATES, 3, psi0, errs, B)) ** 2
    got = q0 * np.abs(N.run_dense(GATES, 3, psi0)[0]) ** 2 + (1 - q0) * noisy.mean(0)
    assert np.abs(got - _density(noise)).max() < 4 * 0.5 / B**0.5
    assert np.abs(_density(noise) - _density(N.Noise(0, 0, 0))).max() > 0.02  # the errors are visible


def test_dense_and_sparse_engine_agree_with_the_same_errors():
    errs = N.sample_errors(GATES, N.Noise(0.3, 0.3, 0), 50, np.random.default_rng(2))[1]
    a = N.run_dense(GATES, 3, np.eye(8)[0], errs, 50)
    run, idx, amp = N.run_sparse(GATES, 3, [0], [1.0], errs, 50)
    b = np.zeros((50, 8), complex)
    b[run, idx] = amp
    assert np.abs(np.abs((a.conj() * b).sum(1)) - 1).max() < 1e-12


def test_wrong_readings():
    p, r, n = np.random.default_rng(3).dirichlet(np.ones(16)), 0.07, 4
    M = _kron([np.array([[1 - r, r], [r, 1 - r]])] * n)
    assert np.allclose(N.flip_readout(p, r), M @ p)
    for rr in (0.0, r):
        assert np.allclose(N.read_as(np.arange(16), p, [3, 9, 15], n, rr), N.flip_readout(p, rr)[[3, 9, 15]])


@pytest.mark.parametrize(
    "preset, pool",
    [("maxcut6", "multi_qubit"), ("h4", "fermionic"), ("h4", "qubit"), ("tsp4f", "city"), ("tsp5f", "pos")],
)
def test_without_errors_the_gate_list_is_the_simulated_circuit(preset, pool):
    pr, rng = make_problem({"preset": preset}), np.random.default_rng(4)
    gens = pr.pool(pool)
    ops = [Op(gens[int(k)], i) for i, k in enumerate(rng.choice(len(gens), 4))]
    if pr.kind != "molecule":
        ops.insert(1, Op(pr.HC, 4))
    x = rng.normal(size=5)
    psi = SV.run(ops, x, pr.psi0)
    r = evaluate(pr, ops, x, p2=0, p1=0, readout=0, psi=psi)
    assert r["compile_error"] < 1e-10 and r["p_no_gate_error"] == 1
    assert r["metrics"]["E"] == pytest.approx(pr.energy(psi), abs=1e-9)
    logged = pr.circuit_cnots(ops)[0] if pr.kind == "feasible" else circuit_cnots(ops)
    assert r["cnots"] == logged
    worse = evaluate(pr, ops, x, p2=0.02, p1=0, readout=0, trajectories=20, psi=psi)
    assert worse["p_no_gate_error"] == pytest.approx(0.98 ** r["cnots"])
    if pr.kind == "feasible":
        assert r["valid"] == pytest.approx(1) and worse["valid"] < 0.99


def test_the_tsp_mixer_is_reported_as_not_exact():
    """H_M has no exact short circuit: the gate list (one Trotter step) gives another state, and the result says so"""
    pr = make_problem({"preset": "tsp4f"})
    ops, x = [Op(pr.HC, 0), Op(pr.mixer, 1)], np.array([1.3, 0.4])
    psi = SV.run(ops, x, pr.psi0)
    r = evaluate(pr, ops, x, p2=0, p1=0, readout=0, psi=psi)
    assert r["compile_error"] > 1e-3
    assert r["no_error"]["E"] == pytest.approx(r["metrics"]["E"]) and abs(r["no_error"]["E"] - pr.energy(psi)) > 1e-4


def test_guards_for_time_and_memory(monkeypatch):
    from hpcqc.diagnostics import noise as D

    pr = make_problem({"preset": "tsp4f"})
    ops, x = [Op(pr.HC, 0), Op(pr.pool("city")[0], 1)], np.array([1.3, 0.4])
    r = evaluate(pr, ops, x, p2=0.05, trajectories=50, time_cap_s=1e-9)
    assert r["trajectories_done"] == 2 and "metrics" in r
    assert evaluate(pr, ops, x, p2=0.05, trajectories=5, time_cap_s=None)["trajectories_done"] == 5
    monkeypatch.setattr(D, "MAX_STATES", 3)
    assert "basis states" in evaluate(pr, ops, x, p2=0.05, trajectories=5)["skipped"]


def test_fixed_gates_and_operators_without_a_gate_list():
    pr = make_problem({"preset": "maxcut6"})
    ops = [Op(FixedGate("swap", (0, 3), 6)), Op(FixedGate("cnot", (1, 2), 6)), Op(FixedGate("h", (4,), 6))]
    psi = SV.run(ops, np.zeros(0), pr.psi0)
    assert evaluate(pr, ops, np.zeros(0), 0, 0, 0, psi=psi)["compile_error"] < 1e-12
    assert len(gates_of(pr, ops, [])[0]) == 5


def test_switch_is_off_by_default_and_changes_nothing_else(tmp_path):
    base = {
        "name": "t",
        "problems": [{"preset": "maxcut6"}],
        "methods": [{"name": "adapt_qaoa", "params": {"p_max": 2}}],
        "diagnostics": {"dla": {"enabled": False}},
        "output": {"dir": "x", "events": False},
        "trace": {"file": False},
    }
    out = []
    for nz in (None, {"enabled": True, "trajectories": 20, "every_step": True}):
        cfg = load_config(base, {"diagnostics.noise": nz} if nz else None)
        cfg["output"]["dir"] = str(tmp_path / f"run{len(out)}")
        out.append(run_one(expand(cfg)[0][0], cfg, verbosity=0))
    off, on = out
    assert "noise" not in off["final"] and all("noise" not in s for s in off["steps"])
    assert on["circuit"] == off["circuit"] and on["final"]["E"] == off["final"]["E"]
    assert on["final"]["budget"] == off["final"]["budget"]
    nz = on["final"]["noise"]
    assert nz == on["steps"][-1]["noise"] and len([s for s in on["steps"] if "noise" in s]) == len(on["steps"])
    assert nz["metrics"]["r"] < on["final"]["metrics"]["r"] and nz["compile_error"] < 1e-10


def test_config_refuses_impossible_values():
    base = {"name": "t", "problems": [{"preset": "maxcut6"}], "methods": [{"name": "qaoa"}]}
    for k, v in (("p2", 1.5), ("readout", -0.1), ("trajectories", 1), ("pp", 1)):
        with pytest.raises(ConfigError):
            load_config({**base, "diagnostics": {"noise": {k: v}}})
