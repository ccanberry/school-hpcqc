"""dim(DLA) added after a run equals the one logged during it, and nothing else in the run file changes."""

import copy
import json

import pytest

from hpcqc.core.gpulock import GpuLock
from hpcqc.experiments import add_dla as A
from hpcqc.experiments.config import ConfigError
from hpcqc.experiments.runner import run_config
from hpcqc.gui import overview as ov

pytestmark = pytest.mark.integration
FIELDS = ("dim", "lower_bound", "status", "space", "block_size", "dim_block", "n_generators")


def _run(tmp_path, name, dla, methods, problem="h4"):
    cfg = {"name": name, "problems": [{"preset": problem}], "methods": methods,
           "diagnostics": {"dla": {"enabled": dla}},
           "output": {"dir": str(tmp_path / name), "plots": False}}  # fmt: skip
    _, errors = run_config(cfg, plots=False)
    assert not errors
    return sorted((tmp_path / name).glob("*.json"))


METHODS = [
    {"name": "ceo_adapt", "params": {"p_max": 6}},
    {"name": "geo_adapt", "params": {"p_max": 6}},
    {"name": "pruned_adapt", "params": {"p_max": 12}},  # removes operators
    {"name": "hea_vqe"},  # gate-level circuit: operators conjugated through the fixed gates
]


def test_added_later_equals_logged_during_the_run(tmp_path):
    with_dla, without = _run(tmp_path, "on", True, METHODS[:3]), _run(tmp_path, "off", False, METHODS[:3])
    assert len(with_dla) == len(without) == 3
    for a, b in zip(with_dla, without):
        ref, before = json.loads(a.read_text()), json.loads(b.read_text())
        assert A.needs(before) and not A.needs(ref)
        assert A.add_to_file(str(b), device="cpu")["status"] == "added"
        after = json.loads(b.read_text())
        for s, t in zip(ref["steps"], after["steps"], strict=True):
            assert [s["dla"].get(k) for k in FIELDS] == [t["dla"].get(k) for k in FIELDS], (a.name, s["step"])
        # only the dim(DLA) fields changed
        cleaned = copy.deepcopy(after)
        assert cleaned.pop("dla_offline")["device"] == "cpu"
        for s in cleaned["steps"]:
            s["dla"] = None
        cleaned["final"]["dla_final"] = before["final"]["dla_final"]
        cleaned["dla_generator_rule"] = before["dla_generator_rule"]
        assert cleaned == before
        assert A.add_to_file(str(b))["status"] == "has it"
        # the page gets it through the live file, also for the light overview
        ev = [json.loads(x) for x in (b.parent / "live" / (after["run_id"] + ".jsonl")).read_text().splitlines()]
        assert ev[-1]["type"] == "dla"
        steps = [e["rec"] for e in ov.slim(ev) if e["type"] == "step"]
        assert [s["dla"]["dim"] for s in steps] == [s["dla"]["dim"] for s in after["steps"]]


def test_old_runs_without_operators_per_step(tmp_path):
    (f,) = _run(tmp_path, "old", True, METHODS[:1])
    run = json.loads(f.read_text())
    ref = [s["dla"]["dim"] for s in run["steps"]]
    for s in run["steps"]:  # as written before 2026-12-16
        del s["gens_added"], s["gens_removed"]
    assert [d["dim"] for d in A.compute(run, device="cpu")] == ref
    bad = copy.deepcopy(run)
    bad["steps"][2]["n_generators"] += 1
    with pytest.raises(A.CannotAdd, match="distinct operators"):
        A.compute(bad)
    bad = copy.deepcopy(run)
    bad["steps"][2]["prune"] = {"removed": ["x"]}
    with pytest.raises(A.CannotAdd, match="removed operators"):
        A.compute(bad)


def test_a_run_that_cannot_be_done_is_left_alone(tmp_path):
    (f,) = _run(tmp_path, "gates", False, METHODS[3:], "h2")
    before = f.read_bytes()
    r = A.add_to_file(str(f), device="cpu")
    assert r["status"] in ("cannot", "added")
    if r["status"] == "cannot":
        assert r["why"] and f.read_bytes() == before


def test_only_runs_the_named_run(tmp_path):
    cfg = {"name": "o", "problems": [{"preset": "h2"}], "methods": [{"name": "adapt_vqe"}, {"name": "qubit_adapt"}],
           "diagnostics": {"dla": {"enabled": False}},
           "output": {"dir": str(tmp_path / "o"), "plots": False}}  # fmt: skip
    run_config(cfg, plots=False, only=["o-h2-qubit_adapt-bfgs-s0"])
    assert [p.stem for p in (tmp_path / "o").glob("*.json")] == ["o-h2-qubit_adapt-bfgs-s0"]
    with pytest.raises(ConfigError, match="not in this config"):
        run_config(cfg, plots=False, only=["nope"])


def test_the_gpu_lock_has_one_holder(tmp_path):
    a, b = GpuLock(tmp_path / "l"), GpuLock(tmp_path / "l")
    assert a.try_acquire() and a.try_acquire() and not b.try_acquire()
    a.release()
    assert b.try_acquire()
    b.release()


def test_a_slow_closure_moves_to_the_gpu_with_the_same_dimension(monkeypatch, tmp_path):
    from hpcqc.core import gpulock
    from hpcqc.dla import AlgebraTracker, tracker
    from hpcqc.dla.gpu import get_xp
    from hpcqc.problems import make_problem

    if get_xp("auto")[1] != "gpu":
        pytest.skip("no usable GPU in this process")
    monkeypatch.setattr(tracker, "GPU_AFTER_S", 0.05)
    monkeypatch.setattr(gpulock.tempfile, "gettempdir", lambda: str(tmp_path))
    pr = make_problem({"preset": "heis6"})
    gens = [pr.H, pr.mixer]

    def last():
        t = AlgebraTracker(pr, time_cap_s=600, hint_gens=gens, gpu_switch=True)
        try:
            return [t.add(f"g{i}", g) for i, g in enumerate(gens)][-1].copy()
        finally:
            t.close()

    r = last()
    assert (r["dim"], r["status"], r["device"]) == (1053, "exact", "gpu")
    other = GpuLock()
    assert other.try_acquire()  # the closure gave the card back
    r = last()  # the card is taken: the closure stays on the CPU
    assert (r["dim"], r["status"], r["device"]) == (1053, "exact", "cpu")
    other.release()
