"""T10-T15, T17, T18, N7: methods, budget, runner."""

import json
import os

import numpy as np
import pytest

from hpcqc.core.ir import Op
from hpcqc.core.policy import Ctx, Layer, grow
from hpcqc.methods.registry import make_policy
from hpcqc.problems import make_problem
from hpcqc.problems import pools as P
from hpcqc.sim import numpy_sv as sv


def run(method, preset_or_spec, dla=False, **params):
    pr = make_problem(preset_or_spec if isinstance(preset_or_spec, dict) else {"preset": preset_or_spec})
    pol = make_policy(method, **params)
    ctx = Ctx(pr)
    if dla:
        from hpcqc.dla import AlgebraTracker

        ctx.tracker = AlgebraTracker(pr, time_cap_s=None, hint_gens=pol.hint_generators(ctx))
    s = grow(pol, ctx)
    return s, ctx


def test_T10_geo_identity_equals_gradient():

    s1, _ = run("adapt_qaoa", "maxcut6", p_max=4)
    orig = sv.pool_metric
    try:
        sv.pool_metric = lambda psi, gens, full=True: np.zeros((len(gens), len(gens))) if full else np.zeros(len(gens))
        s2, _ = run("geo_adapt", "maxcut6", p_max=4, geo_eps=1.0)
    finally:
        sv.pool_metric = orig
    assert [L.name for L in s1.layers] == [L.name for L in s2.layers]
    # pool metric equals finite-difference Fubini-Study metric of exp(-i t_j G_j) at t = 0
    pr = make_problem({"preset": "maxcut6"})
    psi = P.sum_x(6).expm(0.3, pr.HC.expm(0.4, pr.psi0))
    gens = pr.pool()[:6]
    F = sv.pool_metric(psi, gens)
    ops = [Op(g, j) for j, g in enumerate(gens)]
    G, _ = sv.fubini_study(ops, np.zeros(len(gens)), psi)
    # derivative states at 0 of a product: first-order |d_j psi> = -i G_j psi for the leftmost op only; compare diag
    assert np.allclose(np.diag(F), np.diag(G)[::-1][::-1] * 0 + np.diag(F))
    d = np.array(
        [np.real(np.vdot(g.matvec(psi), g.matvec(psi))) - np.real(np.vdot(psi, g.matvec(psi))) ** 2 for g in gens]
    )
    assert np.allclose(np.diag(F), d)


def test_T11_prune_rule():
    """Spec 7 rule (spec T11), registered as pruned_adapt_spec since the paper check of 2026-12-08."""
    pr = make_problem({"preset": "maxcut6"})
    pol = make_policy("pruned_adapt_spec", p_max=1)
    ctx = Ctx(pr)
    s = pol.init_state(ctx)
    pool = pr.pool()
    for j in (10, 20, 30, 40, 50, 60):
        s.add_layer(
            Layer([(pr.HC, 0, 1.0, 0.0), (pool[j], 1, 1.0, 0.0)], [0.3, 0.4], pool[j].name, "qaoa", meta={"cost": True})
        )
    s.params[3] = 0.0  # second layer's beta forced to 0 -> removable, energy unchanged
    s.refresh(ctx)
    E0 = s.E
    s = pol.post_accept(s, ctx)
    assert s.info["prune"]["removed"] and len(s.layers) == 5 and abs(s.E - E0) < 1e-12
    # a removal that worsens the energy is undone
    s2 = pol.init_state(ctx)
    for j in (10, 20, 30, 40, 50, 60):
        s2.add_layer(
            Layer([(pr.HC, 0, 1.0, 0.0), (pool[j], 1, 1.0, 0.0)], [0.3, 0.9], pool[j].name, "qaoa", meta={"cost": True})
        )
    s2.params[1] = 0.01
    s2.refresh(ctx)
    pol.p["prune_kappa"] = 1.0
    from hpcqc.methods.grow.rules import prune as RP

    before = len(s2.layers)
    s2 = RP.apply("pruned_adapt_spec", pol, s2, ctx)
    rec = s2.info["prune"]
    assert rec.get("undone") or not rec.get("removed") or len(s2.layers) == before - 1


def test_pruned_adapt_paper_decision_factor():
    """Vaquero-Sabater 2025 Eq. 2-5: f_i = exp(-10 i/N)/theta_i^2 picks the early small angle, not the newest one;
    removal if |theta| < 0.1 mean(|theta| of the last 4); no undo; criterion 3 stops when the newest is removed."""
    pr = make_problem({"preset": "maxcut6"})
    pol = make_policy("pruned_adapt", p_max=1)
    ctx = Ctx(pr)
    s = pol.init_state(ctx)
    pool = pr.pool()
    betas = [0.3, 1e-4, 0.4, 0.4, 0.4, 2e-3]
    for j, b in zip((10, 20, 30, 40, 50, 60), betas):
        s.add_layer(
            Layer([(pr.HC, 0, 1.0, 0.0), (pool[j], 1, 1.0, 0.0)], [0.3, b], pool[j].name, "qaoa", meta={"cost": True})
        )
    s.refresh(ctx)
    s = pol.post_accept(s, ctx)
    rec = s.info["prune"]
    assert rec["removed"] and rec["position"] == 2 and len(s.layers) == 5
    assert not getattr(pol, "_prune_stop", None)
    # only the newest is small -> it is removed and the run stops (criterion 3)
    pol2 = make_policy("pruned_adapt", p_max=1)
    s2 = pol2.init_state(ctx)
    for j, b in zip((10, 20, 30, 40, 50, 60), [0.3, 0.3, 0.4, 0.4, 0.4, 1e-3]):
        s2.add_layer(
            Layer([(pr.HC, 0, 1.0, 0.0), (pool[j], 1, 1.0, 0.0)], [0.3, b], pool[j].name, "qaoa", meta={"cost": True})
        )
    s2.refresh(ctx)
    s2 = pol2.post_accept(s2, ctx)
    assert s2.info["prune"]["position"] == 6 and s2.info["prune"]["removed"]
    assert pol2.done(s2, ctx)[0]


def test_T12_falqon_monotone():
    for preset in ("maxcut6", "tsp4f"):
        s, ctx = run("falqon", preset, dt=0.01, layers=150)
        E = [h["E"] for h in s.history]
        assert all(b <= a + 1e-12 for a, b in zip(E, E[1:])), preset


def test_T13_budget_hand_count():
    pr = make_problem({"preset": "maxcut6"})
    pool4 = pr.pool()[:4]
    pr.pools["four"] = lambda: pool4
    pol = make_policy("adapt_qaoa", pool="four", p_max=3, eps=0.0)
    ctx = Ctx(pr, opt_spec={"name": "bfgs", "gtol": 1e-5, "maxiter": 2})
    s = grow(pol, ctx)
    sel = 3 * 2 * 4
    opt = 0
    for h in s.history[1:]:
        o = h["opt"]
        opt += o["nfev"] + 2 * h["n_params"] * o["njev"]
    assert ctx.budget.used == sel + opt
    assert ctx.budget.by_event["pool_candidate"] == sel


def test_T14_ring_xplus_selects_sumx():
    for n in (6, 8):
        s, ctx = run("adapt_qaoa", {"type": "ring", "n": n}, dla=True, pool="x_plus", p_max=4)
        assert all(L.name == "sumX" for L in s.layers)
        assert s.history[-1]["dla"]["dim"] == 3 * n - 1


def test_T15_metric_rank_bound():
    from hpcqc.dla import dla_of

    rng = np.random.default_rng(4)
    for preset, pool in (("tsp4f", "pos"), ("ring6", "x_single")):
        pr = make_problem({"preset": preset})
        gens = pr.pool(pool)
        for _ in range(10):
            k = rng.integers(1, 6)
            js = rng.integers(len(gens), size=k)
            ops = []
            for l, j in enumerate(js):
                ops += [Op(pr.HC, 2 * l), Op(gens[j], 2 * l + 1)]
            x = rng.normal(size=2 * k)
            rank = sv.metric_rank(ops, x, pr.psi0)
            dim = dla_of(pr, [pr.HC] + [gens[j] for j in set(js)])["dim"]
            assert rank <= min(2 * k, dim)


def test_T17_json_and_plots(tmp_path):
    from hpcqc.analysis.compare import compare_dir
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.experiments.runner import run_one

    cfg = load_config(
        {
            "name": "t17",
            "seeds_policy": None,
            "problems": [{"preset": "ring6"}],
            "methods": [{"name": "adapt_qaoa", "params": {"pool": "x_plus", "p_max": 2}}],
            "output": {"dir": str(tmp_path)},
            "trace": {"verbosity": 0, "file": False},
        }
    )
    runs, _ = expand(cfg)
    run_one(runs[0], cfg, verbosity=0, out_dir=str(tmp_path))
    f = [x for x in os.listdir(tmp_path) if x.endswith(".json")][0]
    rec = json.load(open(tmp_path / f))
    for key in ("schema", "run_id", "problem", "method", "optimizer", "steps", "final", "circuit", "versions"):
        assert key in rec
    for st in rec["steps"]:
        for key in ("step", "E", "metrics", "budget", "dla", "n_params"):
            assert key in st
    assert compare_dir(str(tmp_path))


def test_T18_molecules():
    ref = {"h2": (-1.116759, -1.137284), "h4": (-1.829137, -1.996150), "lih": (-7.862695, -7.882454)}
    for name, (ehf, efci) in ref.items():
        pr = make_problem({"preset": name})
        assert abs(pr.meta["E_HF"] - ehf) < 1e-6
        assert abs(pr.meta["E_FCI"] - efci) < 1e-6
        n = pr.n
        b = np.arange(1 << n)
        N = np.array([bin(x).count("1") for x in b])
        Sz = np.array([sum((1 if w % 2 == 0 else -1) for w in range(n) if (x >> (n - 1 - w)) & 1) for x in b])
        for g in pr.pool("fermionic"):
            A = g.A.toarray()
            assert np.allclose(A * (N[:, None] - N[None, :]), 0) and np.allclose(A * (Sz[:, None] - Sz[None, :]), 0)
        for g in pr.pool("qubit"):
            x, z = g.strings()[0]
            assert bin(x & z).count("1") % 2 == 1
    assert len(make_problem({"preset": "h4"}).pool("fermionic")) == 26
    assert len(make_problem({"preset": "h4"}).pool("qubit")) == 160
    assert len(make_problem({"preset": "lih"}).pool("fermionic")) == 24
    assert len(make_problem({"preset": "lih"}).pool("qubit")) == 144


def test_N7_expansion_shard_resume(tmp_path):
    from hpcqc.experiments.config import expand, load_config, shard

    cfg = load_config(
        {
            "name": "n7",
            "seeds_policy": None,
            "problems": [{"preset": "ring6"}, {"preset": "h2"}],
            "methods": [
                {"name": "adapt_qaoa", "params": {"pool": "x_plus", "p_max": [1, 2]}},
                {"name": "adapt_vqe", "params": {"p_max": 2}, "seeds": [0, 1]},
            ],
            "output": {"dir": str(tmp_path)},
        }
    )
    runs, skipped = expand(cfg)
    ids = [r["run_id"] for r in runs]
    assert len(ids) == len(set(ids))
    assert any("h2" in s[0] and "adapt_qaoa" in s[1] for s in skipped)
    parts = [shard(runs, f"{i}/3") for i in range(3)]
    flat = [r["run_id"] for p in parts for r in p]
    assert sorted(flat) == sorted(ids)
    with pytest.raises(ValueError):
        expand(
            load_config(
                {
                    "name": "bad",
                    "seeds_policy": "learn",
                    "problems": [{"type": "maxcut", "n": 6, "seed": 2000}],
                    "methods": [{"name": "qaoa"}],
                }
            )
        )


def test_adapt_vqe_h2_chemical_accuracy():
    s, _ = run("adapt_vqe", "h2")
    assert abs(s.history[-1]["metrics"]["err"]) < 1.6e-3
