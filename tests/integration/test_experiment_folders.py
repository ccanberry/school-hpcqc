"""The experiments folder (<name>/configs, results, figures) in the GUI server: shown and run, never changed."""

import json
import os

import pytest
import yaml

from hpcqc import paths
from hpcqc.gui import server

CFG = {"name": "a", "problems": [{"preset": "maxcut6"}], "methods": [{"name": "qaoa", "params": {"p": 1}}]}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    for k in ("CONFIGS", "RESULTS", "EXPERIMENTS", "REPORTS"):
        monkeypatch.setattr(paths, k, tmp_path / k.lower())
    monkeypatch.setattr(server, "GUI_CONFIGS", tmp_path / "configs" / "gui")
    e = tmp_path / "experiments" / "01_x"
    (e / "configs").mkdir(parents=True)
    (e / "README.md").write_text("# Experiment 1: a title\n")
    (tmp_path / "experiments" / "notes").mkdir()  # no configs/ folder: not an experiment
    (tmp_path / "archive" / "results" / "old").mkdir(parents=True)
    (tmp_path / "archive" / "results" / "old" / "r.json").write_text("{}")
    started = []
    monkeypatch.setattr(server.EXP, "submit", lambda name, cfg, out, *a: started.append((cfg, out)) or {"ok": True})
    server._DIR_CACHE.clear()
    return tmp_path, e, started


def _cfg(**kw):
    return {**CFG, "output": {"dir": "experiments/01_x/results/{name}"}, **kw}


def test_folders_and_results_are_listed(root):
    _, e, _ = root
    (e / "configs" / "a.yaml").write_text(yaml.safe_dump(_cfg()))
    (e / "results" / "a").mkdir(parents=True)
    (e / "results" / "a" / "run.json").write_text("{}")
    r = server.experiment_folders()
    assert r["exists"] and r["folders"] == [{"name": "01_x", "title": "Experiment 1: a title"}]
    assert [d["dir"] for d in server.experiments()] == ["experiments/01_x/results/a"]  # and nothing from the archive


def test_a_prepared_config_keeps_its_file(root):
    _, e, started = root
    f = e / "configs" / "a.yaml"
    f.write_text("# my comment\n" + yaml.safe_dump(_cfg(description="what it does")))
    same = _cfg(budget={"B": None, "max_wall_s": None}, seeds_policy="learn")  # the page writes defaults out
    assert server.start_job({"cfg": same})["ok"] and f.read_text().startswith("# my comment")
    assert started == [(str(f), str(e / "results" / "a"))]
    f = f.rename(e / "configs" / "01_other_file_name.yaml")
    assert server.start_job({"cfg": same})["ok"] and started[1][0] == str(f)


def test_the_page_writes_no_configs_into_the_experiments_folder(root):
    tmp, e, started = root
    f = e / "configs" / "a.yaml"
    f.write_text(text := yaml.safe_dump(_cfg()))
    other = _cfg(methods=[{"name": "qaoa", "params": {"p": 2}}])
    for cfg in (other, {**other, "name": "b"}, {**other, "output": {"dir": "experiments/02_new/results/{name}"}}):
        r = server.start_job({"cfg": cfg})
        assert not r["ok"] and "writes no files there" in r["errors"][0]
    assert not started and f.read_text() == text
    assert [p.name for p in (e / "configs").iterdir()] == ["a.yaml"] and not (tmp / "experiments" / "02_new").exists()
    assert server.start_job({"cfg": {**other, "output": {}}})["ok"]  # as an experiment of the user's own
    assert started == [(str(tmp / "configs" / "gui" / "a.yaml"), str(tmp / "results" / "a"))]


def test_the_folder_can_lie_anywhere(root, tmp_path_factory, monkeypatch):
    tmp, _, started = root
    far = tmp_path_factory.mktemp("elsewhere") / "mine"
    (far / "05_y" / "configs").mkdir(parents=True)
    (far / "05_y" / "configs" / "a.yaml").write_text(
        yaml.safe_dump({**CFG, "output": {"dir": "experiments/05_y/results/{name}"}}))  # fmt: skip
    monkeypatch.setattr(paths, "EXPERIMENTS", far)
    p = server.experiment_page("05_y")
    c = p["configs"][0]
    assert (p["folder"], c["path"], c["dir"]) == (
        "experiments/05_y", "experiments/05_y/configs/a.yaml", "experiments/05_y/results/a")  # fmt: skip
    assert server._inside_root(c["path"]) == str((far / "05_y" / "configs" / "a.yaml").resolve())
    assert server.start_job({"cfg": yaml.safe_load((far / "05_y" / "configs" / "a.yaml").read_text())})["ok"]
    assert started == [(str(far / "05_y" / "configs" / "a.yaml"), str(far / "05_y" / "results" / "a"))]
    for bad in (str(far.parent), "experiments/../..", "/etc"):
        with pytest.raises(PermissionError):
            server._inside_root(bad)


def test_no_experiments_folder(root, monkeypatch):
    monkeypatch.setattr(paths, "EXPERIMENTS", root[0] / "nothing_here")
    r = server.experiment_folders()
    assert not r["exists"] and r["folders"] == []


def test_own_runs_still_go_to_results(root):
    tmp, _, started = root
    assert server.start_job({"cfg": CFG})["ok"]
    assert started == [(str(tmp / "configs" / "gui" / "a.yaml"), str(tmp / "results" / "a"))]


def test_the_page_deletes_own_runs_only(root):
    tmp, e, started = root
    for d in (e / "results" / "a", tmp / "results" / "a"):
        d.mkdir(parents=True)
        (d / "run.json").write_text(json.dumps({}))
    for bad in ("experiments/01_x/results/a", "experiments/01_x/configs", "experiments/01_x", "archive/results/old"):
        with pytest.raises(PermissionError):
            server.delete_experiment({"dir": bad})
        with pytest.raises(PermissionError):
            server.delete_runs({"dir": bad, "runs": ["run"]})
    assert (e / "results" / "a" / "run.json").exists()
    out = server.delete_experiment({"dir": "results/a"})
    assert out["moved_to"].startswith("results/_deleted/") and not (tmp / "results" / "a").exists()


def test_run_again_keeps_the_old_runs(root, monkeypatch):
    _, e, _ = root
    (e / "configs" / "a.yaml").write_text(yaml.safe_dump(_cfg()))
    server.experiment_page("01_x")
    run = server._EXP_CFG[str(e / "configs" / "a.yaml")][4][0]
    d = e / "results" / "a"
    d.mkdir(parents=True)
    (d / f"{run}.json").write_text("{}")
    monkeypatch.setattr(server.EXP, "submit", lambda name, cfg, out, argv, before=None: before() and {"ok": True})
    assert server.run_again({"dir": "experiments/01_x/results/a", "fresh": True})["ok"]
    assert not (d / f"{run}.json").exists()
    assert [f.name for f in (e / "results" / "_deleted").glob("*/*.json")] == [f"{run}.json"]


def test_settings_the_steps_cannot_show_are_named(root):
    _, e, _ = root
    f = e / "configs" / "a.yaml"
    noise = {"enabled": True, "p2": 0.003, "time_cap_s": None}  # null = no time limit; the page has no field for it
    f.write_text(yaml.safe_dump(_cfg(diagnostics={"noise": noise}, methods=[{**CFG["methods"][0], "label": "x"}])))
    page = _cfg(diagnostics={"noise": {"enabled": True, "p2": 0.003}})
    d = server.compare_config({"path": "experiments/01_x/configs/a.yaml", "cfg": page})["differ"]
    assert d == ["diagnostics.noise.time_cap_s", "methods[1].label"]
    assert server.compare_config({"path": "experiments/01_x/configs/a.yaml", "yaml": f.read_text()})["differ"] == []


def test_experiment_page_counts_the_finished_runs(root):
    _, e, _ = root
    (e / "configs" / "a.yaml").write_text(yaml.safe_dump(_cfg(description="two runs", methods=[
        {"name": "qaoa", "params": {"p": [1, 2]}}])))  # fmt: skip
    bad = {**CFG, "methods": [{"name": "no_such_method"}]}
    (e / "configs" / "broken.yaml").write_text(yaml.safe_dump(bad))
    p = server.experiment_page("01_x")
    a, b = p["configs"]
    assert p["readme"].startswith("# Experiment 1") and (a["total"], a["done"], a["description"]) == (2, 0, "two runs")
    assert "no_such_method" in b["error"]
    (e / "results" / "a").mkdir(parents=True)
    run = next(iter(server._EXP_CFG.values()))[4][0]
    (e / "results" / "a" / f"{run}.json").write_text("{}")
    assert server.experiment_page("01_x")["configs"][0]["done"] == 1
    with pytest.raises(FileNotFoundError):
        server.experiment_page("../configs")


def test_a_new_server_takes_over_the_read_configs(root, monkeypatch, tmp_path):
    """Reading many configs is slow, so the table of run ids is kept on disk; a changed config is read again."""
    import hpcqc.experiments.config as config

    _, e, _ = root
    monkeypatch.setattr(server.paths, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(server, "_EXP_SIG", None)
    server._EXP_CFG.clear()
    f = e / "configs" / "a.yaml"
    f.write_text(yaml.safe_dump(_cfg(description="first")))
    first = server.experiment_page("01_x")
    server._EXP_CFG.clear()  # a new server
    server._EXP_SIG = None
    calls, expand = [], config.expand
    monkeypatch.setattr(config, "expand", lambda c: calls.append(1) or expand(c))
    assert server.experiment_page("01_x") == first and not calls
    f.write_text(yaml.safe_dump(_cfg(description="second")))
    os.utime(f, (1, 1))
    assert server.experiment_page("01_x")["configs"][0]["description"] == "second" and calls


def test_an_imported_yaml_does_not_write_into_an_experiment(root):
    text = "# a comment\n" + yaml.safe_dump(_cfg())
    r = server.read_imported({"yaml": text})
    assert r["cfg"]["methods"] == CFG["methods"] and "output" not in r["cfg"] and "experiments/" not in r["yaml"]
    assert server.compare_config({"text": r["yaml"], "cfg": CFG})["differ"] == []
    own = "# a comment\n" + yaml.safe_dump(CFG)
    assert server.read_imported({"yaml": own})["yaml"] == own  # nothing to change: the text stays as it is
    for bad in ("just text", "a: 1", "[1, 2]", "# x\n---\na: b: c"):
        with pytest.raises(ValueError, match="not a config"):
            server.read_imported({"yaml": bad})
