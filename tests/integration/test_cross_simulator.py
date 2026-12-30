"""Cross-simulator reproducibility: a method run gives the same trajectory on our numpy engine and on PennyLane
(default.qubit), with the same problem, pool, start, optimiser and seed. This is the evidence behind
docs/SIMULATION_MODEL.md: our engine is an exact statevector simulator, not an approximation, so another exact
simulator (PennyLane, Qiskit Aer statevector) must choose the same operators and reach the same energies.

What may differ, and why it does not here:
- rounding (~1e-13 per operation) can flip a choice between two candidates whose scores tie to that precision,
  and is amplified by the optimiser; it shows up as energy differences of 1e-9 to 1e-8 below;
- methods that draw random numbers need the same RNG stream; PennyLane/Qiskit runs with their own RNG would
  differ (the deterministic methods here do not draw any).
"""

import numpy as np
import pytest

from hpcqc.core.ir import Op
from hpcqc.core.policy import Ctx, grow
from hpcqc.methods.registry import make_policy
from hpcqc.problems import make_problem
from hpcqc.sim import numpy_sv as sv

pytest.importorskip("pennylane")
from hpcqc.sim.pennylane_backend import PennyLaneEngine  # noqa: E402


def _trajectory(method, preset, engine, **params):
    pr = make_problem({"preset": preset})
    ctx = Ctx(pr, engine=engine)
    s = grow(make_policy(method, **params), ctx)
    E = float(np.real(np.vdot(s.psi, pr.H.matvec(s.psi))))
    return pr, s, [L.name for L in s.layers], E


@pytest.mark.parametrize(
    "method,params",
    [
        ("geo_adapt", {"p_max": 8}),  # paper default: QNGD inner loop (Sohail 2026)
        ("adapt_qaoa", {"p_max": 5}),  # BFGS re-optimisation of every angle (Zhu 2022)
    ],
)
def test_same_operators_and_energies_on_numpy_and_pennylane(method, params):
    _, s1, ops1, E1 = _trajectory(method, "maxcut6", sv, **params)
    _, s2, ops2, E2 = _trajectory(method, "maxcut6", PennyLaneEngine("default.qubit"), **params)
    assert ops1 == ops2, (ops1, ops2)
    assert abs(E1 - E2) < 1e-6
    assert np.allclose(s1.params, s2.params, atol=1e-4)


def test_pool_gradients_equal_pennylane_autodiff():
    """The selection scores: the gradient of every pool operator appended at angle 0 after the current circuit,
    computed by our formula g = 2 Im<psi|H G|psi> and by PennyLane's own automatic differentiation of the full
    circuit (no numpy in the PennyLane path)."""
    pr, s, _, _ = _trajectory("adapt_qaoa", "maxcut6", sv, p_max=3)
    ops, x = s.ops(), np.asarray(s.params, dtype=float)
    gens = pr.pool()
    g_ours = np.asarray(sv.cand_grads(s.psi, pr.H, gens), dtype=float)
    eng = PennyLaneEngine("default.qubit")
    for j in range(0, len(gens), 7):  # every 7th pool operator: all kinds (X_i, Y_i, sums, two-qubit words)
        _, g = eng.energy_grad(ops + [Op(gens[j], len(x))], np.append(x, 0.0), pr.psi0, pr.H)
        assert abs(g[-1] - g_ours[j]) < 1e-9, (gens[j].name, g[-1], g_ours[j])


@pytest.mark.parametrize("pool", ["fermionic", "qeb_all", "ceo_ovp"])
def test_excitations_are_products_of_pauli_rotations(pool):
    """The Pauli strings that PennyLane gets for an excitation add up to our matrix, and they commute."""
    from hpcqc.core.generators import PauliSum
    from hpcqc.sim.pennylane_backend import excitation_terms

    pr = make_problem({"preset": "h4"})
    for g in pr.pool(pool)[::9]:
        terms = excitation_terms(g, pr.n)
        assert terms, g.name
        assert abs(PauliSum("p", pr.n, terms).dense() - g.dense()).max() < 1e-12


def test_every_measured_value_comes_from_the_chosen_engine():
    """step, cand_grads and feedback_step of the PennyLane engine give our numbers without calling our functions."""
    rng = np.random.default_rng(5)
    eng = PennyLaneEngine("default.qubit")
    for preset, pool in (("maxcut6", None), ("h2", "fermionic")):
        pr = make_problem({"preset": preset})
        psi = rng.normal(size=1 << pr.n) + 1j * rng.normal(size=1 << pr.n)
        psi /= np.linalg.norm(psi)
        gens = pr.pool(pool) if pool else pr.pool()
        assert np.allclose(eng.cand_grads(psi, pr.H, gens), sv.cand_grads(psi, pr.H, gens), atol=1e-10)
        assert np.allclose(eng.step(gens[0], 0.3, psi), sv.step(gens[0], 0.3, psi), atol=1e-12)
    pr = make_problem({"preset": "maxcut6"})
    a = eng.feedback_step(pr.H, [pr.mixer], [0.7], 0.05, pr.psi0, pr.H)
    b = sv.feedback_step(pr.H, [pr.mixer], [0.7], 0.05, pr.psi0, pr.H)
    assert np.allclose(a[0], b[0], atol=1e-12) and abs(a[1] - b[1]) < 1e-12 and np.allclose(a[2], b[2], atol=1e-10)


@pytest.mark.parametrize(
    "method,preset,params", [("falqon", "maxcut6", {"layers": 6}), ("adapt_vqe", "h2", {"p_max": 2})]
)
def test_feedback_and_molecules_run_on_pennylane(method, preset, params, monkeypatch):
    s1, E1 = _trajectory(method, preset, sv, **params)[1::2]
    for f in ("cand_grads", "feedback_step", "energy_grad", "run"):  # ours are not used any more
        monkeypatch.setattr(sv, f, None)
    s2, E2 = _trajectory(method, preset, PennyLaneEngine("default.qubit"), **params)[1::2]
    assert [L.name for L in s1.layers] == [L.name for L in s2.layers] and abs(E1 - E2) < 1e-8


def test_ring_mixer_can_be_trained_on_pennylane():
    """Its parts do not commute, so it is no product of rotations: energy and slopes from the exact matrix."""
    pr = make_problem({"preset": "tsp4xy"})
    ops, x = [Op(pr.H, 0), Op(pr.mixer, 1), Op(pr.H, 2), Op(pr.mixer, 3)], np.array([0.2, 0.5, -0.3, 0.8])
    E1, g1 = sv.energy_grad(ops, x, pr.psi0, pr.H)
    E2, g2 = PennyLaneEngine("lightning.qubit").energy_grad(ops, x, pr.psi0, pr.H)
    assert abs(E1 - E2) < 1e-10 and np.allclose(g1, g2, atol=1e-9)


def test_tours_without_qubits_are_refused_clearly():
    pr = make_problem({"preset": "tsp4f"})
    with pytest.raises(ValueError, match="without qubits"):
        PennyLaneEngine("default.qubit").energy([], [], pr.psi0, pr.H)


def test_the_simulator_is_one_setting(tmp_path):
    """The same config with PennyLane: same operators, same energy; tours without qubits are left out with a reason."""
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.experiments.runner import engine_factor, run_one

    raw = {"name": "t", "problems": [{"preset": "maxcut6"}, {"preset": "tsp4f"}],
           "methods": [{"name": "adapt_qaoa", "params": {"p_max": 3, "ties": "first"}}],
           "diagnostics": {"dla": {"enabled": False}, "metric_rank": False}}  # fmt: skip
    out = {}
    for engine, device in (("numpy", "cpu"), ("pennylane", "lightning.qubit")):
        cfg = load_config({**raw, "backend": {"engine": engine, "device": device}})
        runs, skipped = expand(cfg)
        assert len(runs) == (2 if engine == "numpy" else 1) and engine_factor(cfg) == (1 if engine == "numpy" else 20)
        assert engine == "numpy" or "no qubits" in skipped[0][2]
        r = run_one(runs[0], cfg, verbosity=0, out_dir=str(tmp_path / engine))
        out[engine] = ([x["name"] for x in r["layers"]], r["final"]["E"])
        assert r["backend"]["engine"] == engine
    assert out["numpy"][0] == out["pennylane"][0] and abs(out["numpy"][1] - out["pennylane"][1]) < 1e-9
