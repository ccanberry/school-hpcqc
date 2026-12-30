"""`hpcqc replay`: a finished circuit computed again by another program. PennyLane is part of this environment; the
Qiskit side is tested only where it is installed (adapters/replay/setup.sh)."""

import json
import os
import subprocess

import numpy as np
import pytest

from hpcqc.experiments import replay as R
from hpcqc.experiments.config import expand, load_config
from hpcqc.experiments.runner import run_one


def _runs(tmp_path, problem, methods):
    cfg = load_config({"name": "t", "problems": [problem], "methods": methods, "trace": {"verbosity": 0, "file": False},
                       "diagnostics": {"dla": {"enabled": False}, "metric_rank": False},
                       "output": {"dir": str(tmp_path), "plots": False, "events": False}})  # fmt: skip
    for r in expand(cfg)[0]:
        run_one(r, cfg)
    return str(tmp_path)


CASES = {
    "maxcut": ({"type": "maxcut", "n": 4, "graph": "3regular", "weighted": True, "seed": 9000},
               [{"name": "adapt_qaoa", "params": {"p_max": 2}}, {"name": "vans", "params": {"max_gates": 12}}]),
    "tours": ({"type": "tsp", "cities": 4, "encoding": "feasible", "seed": 9000},
              [{"name": "adapt_qaoa", "params": {"p_max": 2}}, {"name": "qaoa", "params": {"p": 1}}]),
    "onehot": ({"type": "tsp", "cities": 3, "encoding": "onehot_ring_xy", "seed": 9000},
               [{"name": "ahwo_qaoa", "params": {"p_max": 2}}, {"name": "qaoa", "params": {"p": 1}}]),
    "molecule": ({"preset": "h2"}, [{"name": "adapt_vqe", "params": {"p_max": 2}}]),
}  # fmt: skip


@pytest.mark.parametrize("case", CASES)
def test_pennylane_gets_the_same_numbers(tmp_path, case):
    pytest.importorskip("pennylane")
    rows = R.replay([_runs(tmp_path, *CASES[case])], "pennylane", jobs=2)
    assert len(rows) == len(CASES[case][1])
    assert [r["verdict"] for r in rows] == ["same"] * len(rows), R.table(rows)


def test_a_wrong_number_is_noticed(tmp_path):
    pytest.importorskip("pennylane")
    d = _runs(tmp_path, *CASES["maxcut"])
    f = next(tmp_path.glob("*adapt_qaoa*.json"))
    run = json.loads(f.read_text())
    run["circuit"]["params"][1] += 0.01
    f.write_text(json.dumps(run))
    verdict = {r["method"]: r["verdict"] for r in R.replay([d], "pennylane", jobs=1)}
    assert verdict == {"adapt_qaoa": "differs", "vans": "same"}


def test_run_file_defines_every_operator(tmp_path):
    """fixed gates carry their wires, sums their terms: the circuit can be rebuilt without our pools"""
    _runs(tmp_path, *CASES["maxcut"])
    c = json.loads(next(tmp_path.glob("*adapt_qaoa*.json")).read_text())["circuit"]
    assert c["gens"]["HC"].count(" Z") == 6
    v = json.loads(next(tmp_path.glob("*vans*.json")).read_text())["circuit"]
    assert all("wires" in o for o in v["ops"] if o["param"] is None)


def test_exchange_operators_have_a_gate_list():
    """AHWO-QAOA on one-hot qubits: the exchange is a sum of eight commuting Pauli strings"""
    from hpcqc.diagnostics.noise import pauli_terms
    from hpcqc.problems import make_problem

    g = make_problem({"type": "tsp", "cities": 3, "encoding": "onehot_ring_xy", "seed": 9000}).pool("hamming_weight")[0]
    assert np.allclose(sorted(abs(c) for c, _, _ in pauli_terms(g)), [1 / 8] * 8)


def test_several_processes_give_the_same_table(tmp_path):
    """more runs than jobs: our side is written down in several processes; a run that cannot be rebuilt is named"""
    pytest.importorskip("pennylane")
    problem, methods = CASES["maxcut"]
    d = _runs(tmp_path, problem, [*methods, {"name": "qaoa", "params": {"p": 1}}, {"name": "qaoa", "params": {"p": 2}}])
    f = next(tmp_path.glob("*vans*.json"))
    run = json.loads(f.read_text())
    run["circuit"]["ops"][0]["gen"] = "no such operator"
    run["circuit"]["ops"][0].pop("wires", None)
    f.write_text(json.dumps(run))
    drop = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]  # noqa: E731
    one, many = R.replay([d], "pennylane", jobs=1), R.replay([d], "pennylane", jobs=2)
    assert drop(one) == drop(many) and len(one) == 4
    assert {r["method"]: r["verdict"] for r in many} == {"adapt_qaoa": "same", "vans": "not computed", "qaoa": "same"}


def test_swaps_of_cities_on_the_tours_they_reach():
    """Qiskit side: the step of the sum of all swaps, calculated on the few tours that it can reach, is that of the full
    matrix. (With 6 cities the full matrix has 670 million entries and did not fit into the memory.)"""
    try:
        python = R.other_python("qiskit")
    except FileNotFoundError:
        pytest.skip("Qiskit is not installed (adapters/replay/setup.sh)")
    code = """
import itertools, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from qiskit_side import swap_sum
k, n = 3, 10
swaps = [[(a * k + p, b * k + p) for p in range(k)] for a in range(k) for b in range(a)]
tours = [sum(1 << (c * k + p) for c, p in enumerate(s)) for s in itertools.permutations(range(k))]
rng, one = np.random.default_rng(1), np.zeros(1 << n, complex)
one[tours[0]] = 1
mixed = rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)
for v in (one, mixed / np.linalg.norm(mixed)):
    a, b = swap_sum(v, 0.7, swaps, n), swap_sum(v, 0.7, swaps, n, small=0)
    assert np.abs(a - b).max() < 1e-12 and abs(np.linalg.norm(a) - 1) < 1e-12
assert np.count_nonzero(np.abs(swap_sum(one, 0.7, swaps, n)) > 1e-12) == len(tours)
print("ok")
"""
    side = os.path.join(os.path.dirname(__file__), "..", "..", "adapters", "replay")
    r = subprocess.run([python, "-c", code, side], capture_output=True, text=True)
    assert r.stdout.strip() == "ok", r.stderr[-2000:]
