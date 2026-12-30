"""Config loading, validation (no silent typos), overrides, expansion and sharding."""

import pytest

from hpcqc.experiments.config import ConfigError, expand, load_config, parse_kv, set_path, shard, validate

GOOD = {
    "name": "t",
    "problems": [{"preset": "maxcut6"}, {"type": "ring", "n": [4, 6]}],
    "methods": [{"name": "adapt_qaoa", "params": {"p_max": [2, 3]}}, {"name": "random_adapt", "seeds": [0, 1]}],
}


def test_good_config_is_valid_and_expands():
    assert validate(GOOD) == []
    runs, skipped = expand(load_config(GOOD))
    assert len(runs) == 3 * (2 + 2) and not skipped
    assert len({r["run_id"] for r in runs}) == len(runs)


def test_block_budget_overrides_the_global_B():
    cfg = {"name": "t", "budget": {"B": 100}, "blocks": [
        {"problems": [{"preset": "maxcut6"}], "methods": [{"name": "qaoa_layerwise"}], "budget": {"B": 7}},
        {"problems": [{"preset": "ring6"}], "methods": [{"name": "qaoa_layerwise"}]},
    ]}
    assert validate(cfg) == []
    runs, _ = expand(load_config(cfg))
    assert [r.get("B", "global") for r in runs] == [7, "global"]
    bad = {**cfg, "blocks": [{**cfg["blocks"][0], "budget": {"BB": 1}}]}
    assert any("block budget" in e for e in validate(bad))


def test_explicit_edges_one_graph_or_a_sweep():
    sq = [[0, 1], [1, 2], [2, 3], [3, 0]]
    path = [[0, 1], [1, 2], [2, 3]]
    one = {"name": "t", "problems": [{"type": "maxcut", "n": 4, "edges": sq, "weighted": False}],
           "methods": [{"name": "falqon"}]}
    runs, _ = expand(load_config(one))
    assert len(runs) == 1 and runs[0]["problem"]["edges"] == sq
    two = {**one, "problems": [{"type": "maxcut", "n": 4, "edges": [sq, path], "weighted": False}]}
    runs, _ = expand(load_config(two))
    assert [r["problem"]["edges"] for r in runs] == [sq, path] and runs[0]["run_id"] != runs[1]["run_id"]


@pytest.mark.parametrize(
    "bad, needle",
    [
        ({**GOOD, "optimisers": []}, "did you mean 'optimizers'"),
        ({**GOOD, "diagnostics": {"dla": {"enabeld": False}}}, "did you mean 'enabled'"),
        ({**GOOD, "problems": [{"preset": "maxcut6", "nn": 8}]}, "no parameter(s) ['nn']"),
        ({**GOOD, "problems": [{"preset": "maxcutt6"}]}, "did you mean maxcut6"),
        ({**GOOD, "methods": [{"name": "adapt_qaoaa"}]}, "did you mean 'adapt_qaoa'"),
        ({**GOOD, "methods": [{"name": "adapt_qaoa", "params": {"pmax": 3}}]}, "did you mean 'p_max'"),
        ({**GOOD, "methods": [{"name": "adapt_qaoa", "prams": {}}]}, "did you mean 'params'"),
        ({**GOOD, "optimizers": [{"name": "bfgss"}]}, "unknown optimizer"),
        ({**GOOD, "seeds_policy": "lern"}, "seeds_policy"),
    ],
)
def test_typos_are_errors_with_suggestions(bad, needle):
    errs = validate(bad)
    assert any(needle in e for e in errs), errs
    with pytest.raises(ConfigError):
        load_config(bad)


def test_overrides_and_kv():
    assert parse_kv(["p_max=20", "pool=city", "dla.enabled=false", "xs=[1, 2]"]) == {
        "p_max": 20,
        "pool": "city",
        "dla.enabled": False,
        "xs": [1, 2],
    }
    cfg = load_config(GOOD, {"diagnostics.dla.enabled": False, "budget.B": 500})
    assert cfg["diagnostics"]["dla"]["enabled"] is False and cfg["budget"]["B"] == 500
    d = {}
    set_path(d, "a.b.c", 1)
    assert d == {"a": {"b": {"c": 1}}}


def test_shards_are_disjoint_and_complete():
    runs, _ = expand(load_config(GOOD))
    parts = [shard(runs, f"{i}/3") for i in range(3)]
    ids = [r["run_id"] for p in parts for r in p]
    assert sorted(ids) == sorted(r["run_id"] for r in runs) and len(ids) == len(set(ids))


def test_every_shipped_config_is_valid():
    from hpcqc import paths

    probes = paths.ROOT / "src" / "hpcqc" / "experiments" / "probe_configs"
    files = [*(paths.ROOT / "examples").rglob("*.yaml"), *probes.glob("*.yaml")]
    assert len(files) == 6
    for f in files:
        assert validate(__import__("yaml").safe_load(open(f))) == [], f


def test_numbers_without_a_dot_are_numbers(tmp_path):
    """1e-5 was read as text and made every run fail"""
    from hpcqc.experiments.config import parse_kv, read_yaml

    f = tmp_path / "c.yaml"
    f.write_text("name: c\nproblems: [{preset: maxcut6}]\nmethods: [{name: adapt_qaoa, params: {eps: 1e-3}}]\n"
                 "optimizers: [{name: bfgs, gtol: 1e-5}]\nbudget: {B: 2E4}\n")  # fmt: skip
    c = load_config(str(f))
    assert c["methods"][0]["params"]["eps"] == 1e-3 and c["optimizers"][0]["gtol"] == 1e-5 and c["budget"]["B"] == 2e4
    assert parse_kv(["dt=5e-2", "name=1e-5x"]) == {"dt": 0.05, "name": "1e-5x"}
    assert read_yaml("[1e5a, e5, 12, 1.5e-3, '1e-3']") == ["1e5a", "e5", 12, 0.0015, "1e-3"]


def test_dropout_is_skipped_on_valid_tours():
    """it leaves out single terms of the cost, and valid tours have none: skipped with a reason, no crash"""
    c = load_config({"name": "d", "problems": [{"preset": "tsp4f"}, {"preset": "tsp4p"}, {"preset": "maxcut6"}],
                     "methods": [{"name": "quantum_dropout"}]})  # fmt: skip
    runs, skipped = expand(c)
    assert len(runs) == 2 and len(skipped) == 1 and "no terms" in str(skipped[0])


def test_one_optimiser_with_several_settings():
    """the settings that differ go into the run id; a single optimiser keeps the plain name"""
    c = {"name": "o", "problems": [{"preset": "maxcut6"}], "methods": [{"name": "adapt_qaoa"}],
         "optimizers": [*({"name": "sgd", "lr": lr, "epochs": 5} for lr in (0.1, 0.01)), {"name": "bfgs"}]}  # fmt: skip
    ids = [r["run_id"].split("adapt_qaoa-")[1] for r in expand(load_config(c))[0]]
    assert ids == ["sgd[lr0.1]-s0", "sgd[lr0.01]-s0", "bfgs-s0"]


def test_methods_without_training_get_no_optimizer():
    """NoVa-ADAPT is in family 1 (it chooses like ADAPT), but its run id must not name an optimiser"""
    from hpcqc.methods.registry import get

    names = ["nova_adapt", "falqon", "bls_falqon", "adapt_vqe", "adapt_qaoa"]
    assert [get(n).uses_optimizer for n in names] == [False, False, False, True, True] and get("nova_adapt").family == 1
    cfg = load_config({"name": "t", "problems": [{"preset": "h2"}], "methods": [{"name": "nova_adapt"}]})
    assert expand(cfg)[0][0]["run_id"].endswith("-none-s0")
