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

    files = sorted(paths.CONFIGS.rglob("*.yaml"))
    assert files
    for f in files:
        assert validate(__import__("yaml").safe_load(open(f))) == [], f
