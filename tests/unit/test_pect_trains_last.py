"""PECT reports a trained circuit (FINDINGS 23.1).

Before 2026-12-21 one round was train -> prune -> grow, so a run that stopped right after a prune reported the circuit
with the pruned gates removed and not retrained (maxcut10, learning seed 9002: r 0.81 instead of the trained 0.90).
Now a round is prune -> grow -> train, and the first round only trains.
"""


def _run(tmp_path):
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.experiments.runner import run_one

    cfg = load_config(
        {
            "name": "pect_order",
            "seeds_policy": None,
            "problems": [{"preset": "maxcut10"}],
            "methods": [{"name": "pect"}],
            "diagnostics": {"dla": {"enabled": False}},
            "trace": {"verbosity": 0, "file": False},
            "output": {"dir": str(tmp_path), "plots": False},
        }
    )
    runs, _ = expand(cfg)
    return run_one(runs[0], cfg, verbosity=0, out_dir=str(tmp_path))


def test_pect_final_result_is_trained(tmp_path):
    res = _run(tmp_path)
    steps = res["steps"]
    r = [s["metrics"]["r"] for s in steps]
    assert r[-1] > 0.89, r  # 0.81 with the old order
    # a step never reports a quality below the round before it by more than the optimiser can lose: every step ends
    # with training, so the energy of the last step is the best of the last `patience` rounds
    assert steps[-1]["E"] <= min(s["E"] for s in steps[-5:]) + 1e-9
    assert steps[1]["extra"]["pect"]["pruned"] == 0  # the first round only trains
