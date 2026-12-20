"""Scale-free ADAPT stop rule: operator norms, s_j = |g_j| / (2 dH ||G_j||) <= 1, invariance under H -> aH."""

import numpy as np
import pytest

from hpcqc.core.generators import Diagonal, PauliSum
from hpcqc.problems.base import make_problem


def _dense_norm(g):
    return float(np.max(np.abs(np.linalg.eigvalsh(g.dense()))))


def test_op_norm_exact_or_upper_bound():
    rng = np.random.default_rng(9000)
    cases = [
        (PauliSum("Y0Z1", 3, [(1.0, 0b100, 0b110)]), True),
        (PauliSum("sumX", 3, [(1.0, 1 << q, 0) for q in range(3)]), True),
        (PauliSum("X0+Z0", 2, [(1.0, 0b10, 0), (1.0, 0, 0b10)]), False),  # sqrt 2 < sum |c| = 2
        (Diagonal("h", rng.normal(size=8), n=3), True),
    ]
    tsp = make_problem({"type": "tsp", "encoding": "feasible", "cities": 4, "seed": 9100})
    cases += [(g, True) for g in tsp.pool("city") + tsp.pool("pos")]
    h2 = make_problem({"preset": "h2"})
    cases += [(g, True) for g in h2.pool("fermionic") + h2.pool("qubit")]
    for g, exact in cases:
        ref = _dense_norm(g)
        assert g.op_norm() >= ref - 1e-10, g.name
        if exact:
            assert g.op_norm() == pytest.approx(ref, abs=1e-10), g.name


def _first_shares(cost_scale, pool="city"):
    from hpcqc.methods.grow.adapt import energy_var

    pr = make_problem({"type": "tsp", "encoding": "feasible", "cities": 5, "seed": 9101, "cost_scale": cost_scale})
    _, var0 = energy_var(pr.HC, pr.psi0)
    psi_t = pr.HC.expm(0.1 / np.sqrt(var0), pr.psi0)  # gamma0_unit = dH0, gamma0 = 0.1
    from hpcqc.sim import numpy_sv as sv

    gens = pr.pool(pool)
    g = sv.cand_grads(psi_t, pr.H, gens)
    _, var = energy_var(pr.H, psi_t)
    return np.abs(g) / (2 * np.sqrt(var) * np.array([G.op_norm() for G in gens]))


def test_relative_shares_bounded_and_scale_invariant():
    s1 = _first_shares(1.0)
    assert np.all(s1 <= 1 + 1e-12) and s1.max() > 0
    for a in (0.1, 10.0):
        assert np.allclose(_first_shares(a), s1, atol=1e-10)


def test_scale_free_adapt_qaoa_trajectory_is_invariant(tmp_path):
    """gamma0_unit = opt_unit = dH0, relative stop: same operators, iterations and budget at cost scale 0.1 and 10."""
    import glob
    import json

    from hpcqc.experiments.runner import run_config

    cfg = {
        "name": "inv",
        "seeds_policy": None,
        "problems": [{"type": "tsp", "encoding": "feasible", "cities": 5, "seed": 9101, "cost_scale": [0.1, 10.0]}],
        "methods": [{"name": "adapt_qaoa", "params": {
            "pool": "city", "stop_rule": "relative", "stop_tau": 0.01, "stop_delta": 0.01, "gamma0_unit": "dH0",
            "opt_unit": "dH0", "gamma0": 0.02, "init_gamma": 0.02, "p_max": 6}}],
        "diagnostics": {"dla": {"enabled": False}, "metric_rank": False},
        "trace": {"verbosity": 0, "file": False},
        "output": {"dir": str(tmp_path), "plots": False},
    }  # fmt: skip
    _, errors = run_config(cfg)
    assert not errors
    runs = [json.load(open(f)) for f in sorted(glob.glob(str(tmp_path / "*.json")))]
    assert len(runs) == 2
    a, b = ([(s.get("chosen"), (s.get("opt") or {}).get("nit"), s["budget"], s["E"] / r["steps"][0]["E"])
             for s in r["steps"]] for r in runs)  # fmt: skip
    assert [x[:3] for x in a] == [x[:3] for x in b]
    assert np.allclose([x[3] for x in a], [x[3] for x in b], atol=1e-10)
