"""Run a tiny experiment and read it back with `results` / `compare` (the console tables)."""

from hpcqc.analysis.results import compare, compare_table, load, results_table
from hpcqc.experiments.runner import run_config


def test_run_then_results_and_compare(tmp_path):
    cfg = {
        "name": "rc",
        "seeds_policy": None,
        "problems": [{"preset": "maxcut6"}],
        "methods": [
            {"name": "adapt_qaoa", "params": {"p_max": 2}},
            {"name": "random_adapt", "params": {"p_max": 2}, "seeds": [0, 1]},
        ],
        "diagnostics": {"dla": {"enabled": False}, "metric_rank": False},
        "trace": {"verbosity": 0, "file": False},
        "output": {"dir": str(tmp_path), "plots": False},
    }
    runs, errors = run_config(cfg)
    assert len(runs) == 3 and not errors
    df = load([str(tmp_path)])
    assert len(df) == 3 and {"final_m_r", "final_budget", "final_steps"} <= set(df.columns)
    assert "adapt_qaoa" in results_table(df)
    cmp, by = compare(df)
    assert set(cmp["method"]) == {"adapt_qaoa", "random_adapt"}
    assert int(cmp.loc[cmp["method"] == "random_adapt", "runs"].iloc[0]) == 2
    assert "random_adapt" in compare_table(cmp, by)
    assert len(load([str(tmp_path)], where=["method=random_adapt"])) == 2
