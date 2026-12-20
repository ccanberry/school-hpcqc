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
