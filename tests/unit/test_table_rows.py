"""`--missing` of `hpcqc labels` and `hpcqc replay`: rows of unchanged runs stay, new and changed runs are computed."""

import json
import os
import shutil

import pytest

from hpcqc.experiments import replay as R
from hpcqc.experiments.config import expand, load_config
from hpcqc.experiments.runner import run_one
from hpcqc.experiments.table_rows import keep

W = pytest.importorskip("hpcqc.experiments.why_stopped")  # not part of every copy of the program


@pytest.fixture()
def folder(tmp_path):
    problem = {"type": "maxcut", "n": 4, "graph": "3regular", "weighted": True, "seed": 9000}
    cfg = load_config({"name": "t", "problems": [problem],
                       "methods": [{"name": "adapt_qaoa", "params": {"p_max": p}} for p in (1, 2, 3)],
                       "trace": {"verbosity": 0, "file": False},
                       "diagnostics": {"dla": {"enabled": False}, "metric_rank": False},
                       "output": {"dir": str(tmp_path), "plots": False, "events": False}})  # fmt: skip
    for r in expand(cfg)[0]:
        run_one(r, cfg)
    return tmp_path


def _later(f, table):
    os.utime(f, (os.path.getmtime(table) + 10,) * 2)


def test_labels_only_for_new_and_changed_runs(folder, monkeypatch):
    files, table = sorted(folder.glob("*.json")), folder / "labels.csv"
    away = folder / "away"
    away.mkdir()
    shutil.move(files[0], away / files[0].name)
    assert len(W.label_folder(str(folder), 1)) == 2
    first = table.read_text(encoding="utf-8")
    shutil.move(away / files[0].name, files[0])  # a new run
    _later(files[1], table)  # a run that was repeated
    asked, real = [], W._row
    monkeypatch.setattr(W, "_row", lambda f: asked.append(f) or real(f))
    monkeypatch.setattr(W, "ProcessPoolExecutor", _Here)
    rows = W.label_folder(str(folder), 1, missing=True)
    assert sorted(asked) == [str(files[0]), str(files[1])]
    assert [r["run"] for r in rows] == [f.stem for f in files]
    whole = W.label_folder(str(folder), 1)
    now = table.read_text(encoding="utf-8")
    assert now.count("\n") == 4 and first.splitlines()[0] in now
    assert [str(r["label"]) for r in rows] == [r["label"] for r in whole]


class _Here:
    """a pool that works in this process, so that the calls can be counted"""

    def __init__(self, *_):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def map(self, f, xs, chunksize=1):
        return [f(x) for x in xs]


def test_a_row_goes_when_its_run_is_gone_or_was_not_computed(folder):
    files, table = sorted(folder.glob("*.json")), folder / "replay_qiskit.csv"
    R.write_table([{"run": f.stem, "verdict": v} for f, v in zip(files, ("same", "not computed", "differs"))], table)
    names = [str(f) for f in files]
    kept, todo = keep(str(table), names[:2], lambda r: r["verdict"] != "not computed")
    assert [r["run"] for r in kept] == [files[0].stem] and todo == [names[1]]


def test_replay_adds_the_missing_rows(folder, capsys):
    pytest.importorskip("pennylane")
    import argparse

    p = argparse.ArgumentParser()
    R.add_parser(p.add_subparsers())
    files, table = sorted(folder.glob("*.json")), folder / "replay_pennylane.csv"
    R.write_table([{"run": files[0].stem, "verdict": "same", "method": "adapt_qaoa"}], table)
    _later(files[1], table)
    a = p.parse_args(["replay", str(folder), "--with", "pennylane", "--jobs", "1", "--missing"])
    with pytest.raises(SystemExit) as e:
        a.f(a)
    assert e.value.code == 0
    assert "with the 1 rows that were there already, 3 runs: 3 the same" in capsys.readouterr().out
    assert table.read_text(encoding="utf-8").count("\n") == 4
    assert json.loads(files[1].read_text(encoding="utf-8"))["run_id"] == files[1].stem
