"""Run scheduling (default parallelism, sequential GPU), config checks without building large molecules, and the
exact DLA of molecules without the 2^n x 2^n table."""

import json
import time

import numpy as np
import pytest

from hpcqc.core.conventions import P_DEFAULT
from hpcqc.dla import AlgebraTracker
from hpcqc.dla.gfp import LieClosure
from hpcqc.experiments import runner
from hpcqc.experiments.config import expand, load_config
from hpcqc.problems import make_problem
from hpcqc.problems.base import problem_traits


def _cfg(problems, **backend):
    return load_config({"name": "t", "problems": problems or [{"preset": "h2"}],
                        "methods": [{"name": "adapt_vqe"}], "backend": backend})  # fmt: skip


@pytest.mark.parametrize("seq, gpu_max", [(True, 1), (False, runner.GPU_PARALLEL)])
def test_gpu_runs_wait_for_the_card_and_cpu_runs_do_not(monkeypatch, tmp_path, seq, gpu_max):
    def work(args):
        run, _, out = args
        t0 = time.monotonic()
        time.sleep(0.4)
        (tmp_path / f"{run['run_id']}.json").write_text(json.dumps([t0, time.monotonic()]))
        return run["run_id"], None

    monkeypatch.setattr(runner, "_worker", work)
    monkeypatch.setattr(runner, "uses_gpu", lambda r, cfg: r["run_id"].startswith("g"))
    runs = [{"run_id": x} for x in ("g0", "g1", "g2", "g3", "c0", "c1", "c2")]
    done = list(runner._parallel(runs, _cfg([], sequential=seq), str(tmp_path), 7))
    assert sorted(r for r, e in done if e is None) == sorted(r["run_id"] for r in runs)
    t = {r["run_id"]: json.loads((tmp_path / f"{r['run_id']}.json").read_text()) for r in runs}

    def peak(names):
        return max(sum(t[m][0] <= t[n][0] < t[m][1] for m in names) for n in names)

    assert peak([n for n in t if n[0] == "g"]) == gpu_max
    assert peak([n for n in t if n[0] == "c"]) == 3  # CPU runs overtake the waiting GPU runs


def test_which_runs_use_the_gpu():
    pytest.importorskip("cupy")
    run = {"method": {"name": "ceo_adapt", "params": {}}, "problem": {"preset": "h4"}}
    big = {**run, "problem": {"preset": "h8"}}
    assert not runner.uses_gpu(run, _cfg([])) and runner.uses_gpu(big, _cfg([]))
    assert runner.uses_gpu(run, _cfg([], device="gpu")) and not runner.uses_gpu(big, _cfg([], device="cpu"))


@pytest.mark.parametrize(
    "spec", [{"preset": "h6"}, {"preset": "n2"}, {"type": "molecule", "name": "H6", "start": "driver"}]
)
def test_traits_equal_the_built_problem(spec):
    a, b = problem_traits(spec), make_problem(spec)
    assert (a.kind, set(a.tags), a.n, a.d) == (b.kind, set(b.tags), b.n, b.d)


def test_checking_a_20_qubit_molecule_is_quick():
    t0 = time.monotonic()
    runs, _ = expand(_cfg([{"type": "molecule", "name": "H10"}]))
    assert len(runs) == 1 and time.monotonic() - t0 < 5


@pytest.mark.parametrize("pool", ["fermionic", "ceo_ovp", "qubit", "exchange"])
def test_sector_matrix_equals_the_cut_full_table(pool):
    pr = make_problem({"preset": "h4"})
    sec = pr.dla["sector"]
    for g in pr.pool(pool)[:25]:
        full = g.gfp(P_DEFAULT, 0)[np.ix_(sec, sec)]
        assert np.array_equal(g.gfp_sub(sec, P_DEFAULT, 0).toarray(), full), g.name


def test_sparse_generators_give_the_same_closure():
    pr = make_problem({"preset": "h4"})
    sec = pr.dla["sector"]
    for sparse in (True, False):
        A, B = LieClosure(len(sec), sparse=sparse), LieClosure(len(sec), sparse=sparse)
        for g in pr.pool("ceo_ovp")[:4]:
            M = g.gfp_sub(sec)
            assert A.add_generator(M) == B.add_generator(M.toarray().astype(float))
            assert A.contains(M) and B.contains(M)


def test_dla_too_large_for_memory_is_skipped_not_fatal():
    pr = make_problem({"preset": "h4"})
    tr = AlgebraTracker(pr, spaces=("full",), mem_cap_gb=1e-6)
    g = pr.pool("fermionic")[0]
    r = tr.add(g.name, g)
    assert r["status"] == "skipped" and r["dim"] is None and "memory" in r["reason"]
