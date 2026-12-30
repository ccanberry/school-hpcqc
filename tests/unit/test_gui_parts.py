"""Unit tests of the parts behind the GUI that need no server: problem pictures (experiments/views.py), live phase
reporting (core/progress.py + the heartbeat in experiments/live.py), paper lookup (gui/papers.py), problem-builder
specs (TSP coords, MaxCut pos/edges) and their expansion in configs, the estimate detail with the device
recommendation, the molecule list, and the hard algebra cap (select = dla_cap)."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from hpcqc.core import progress
from hpcqc.experiments.views import problem_view, state_view
from hpcqc.problems.base import make_problem


# ------------------------------------------------------------------------------------------ problem pictures
def test_graph_view_uniform_state():
    pr = make_problem({"preset": "maxcut6"})
    v = problem_view(pr)
    assert v["kind"] == "graph" and v["n"] == 6 and len(v["pos"]) == 6 and len(v["edges"]) == 9
    sv = state_view(pr, pr.psi0, v, {})
    assert np.allclose(sv["node_p1"], 0.5) and np.allclose(sv["edge_cut"], 0.5)
    assert all(abs(t["p"] - 1 / 64) < 1e-4 for t in sv["top"])
    assert sv["best"] is None  # the uniform superposition does not count as a found solution


def test_graph_view_finds_the_optimal_cut():
    pr = make_problem({"preset": "maxcut6"})
    v = problem_view(pr)
    from hpcqc.problems.maxcut import cut_values

    C = cut_values(6, [tuple(e[:2]) for e in v["edges"]], [e[2] for e in v["edges"]])
    psi = np.zeros(64, complex)
    psi[int(np.argmax(C))] = 1
    memo = {"step": 3}
    sv = state_view(pr, psi, v, memo)
    assert sv["top"][0]["p"] == 1.0
    assert abs(sv["best"]["cut"] - v["C_max"]) < 1e-3 and sv["best"]["step"] == 3
    psi2 = pr.psi0  # a worse state later must not replace the best-so-far
    assert abs(state_view(pr, psi2, v, memo)["best"]["cut"] - v["C_max"]) < 1e-3


def test_builder_maxcut_positions_are_used():
    pos = [[0, 0], [1, 0], [1, 1], [0, 1]]
    pr = make_problem({"type": "maxcut", "n": 4, "edges": [[0, 1], [1, 2], [2, 3], [3, 0]], "pos": pos,
                       "weighted": False})  # fmt: skip
    v = problem_view(pr)
    assert v["pos"] == [[float(x), float(y)] for x, y in pos] and v["C_max"] == 4.0


def test_tsp_feasible_view_merges_reverse_tours():
    pr = make_problem({"preset": "tsp5f"})
    v = problem_view(pr)
    assert v["kind"] == "tsp" and len(v["coords"]) == 5 and v["opt_tour"][0] == 0 and len(v["opt_tour"]) == 5
    sv = state_view(pr, pr.psi0, v, {})
    assert np.allclose(sv["pos_prob"], 0.25, atol=1e-4)  # uniform over 24 tours: each city at each position 1/4
    assert abs(sv["top"][0]["p"] - 2 / 24) < 1e-4  # a tour and its reverse are one cycle
    assert sv["best"] is None and sv["feas"] == 1.0
    k = int(np.argmin(pr.L))
    psi = np.zeros(pr.d, complex)
    psi[k] = 1
    sv = state_view(pr, psi, v, {"step": 1})
    assert sv["top"][0]["opt"] and abs(sv["best"]["L"] - pr.L[k]) < 1e-3


def test_tsp_onehot_view_reports_feasibility_and_invalid_states():
    pr = make_problem({"preset": "tsp4p"})
    v = problem_view(pr)
    sv = state_view(pr, pr.psi0, v, {})
    assert abs(sv["feas"] - 6 / 512) < 1e-3  # 6 valid tours among 2^9 bit strings
    assert len(sv["qubit_p1"]) == 3 and all(len(r) == 3 for r in sv["qubit_p1"])
    assert sv["top_invalid"]


def test_builder_tsp_coords():
    coords = [[0.1, 0.2], [0.8, 0.3], [0.5, 0.9], [0.2, 0.7]]
    pr = make_problem({"type": "tsp", "coords": coords, "encoding": "feasible"})
    assert pr.d == 6 and pr.meta["coords"] == coords and pr.name.startswith("tsp4f-c")
    q = make_problem({"type": "tsp", "coords": coords, "encoding": "onehot_penalty"})
    assert q.n == 9 and np.allclose(q.L, pr.L)
    with pytest.raises(ValueError):
        make_problem({"type": "tsp", "coords": [[0, 0], [1, 1]]})


def test_molecule_view_hf_start():
    pr = make_problem({"preset": "h2"})
    v = problem_view(pr)
    assert v["kind"] == "molecule" and v["atoms"] == ["H", "H"] and v["qubits"] == 4 and v["hf_occ"] == [1, 1, 0, 0]
    sv = state_view(pr, pr.psi0, v, {})
    assert sv["hf_weight"] == 1.0 and sv["top"][0]["exc"] == "HF" and np.allclose(sv["occ"], v["hf_occ"])


def test_spin_view():
    pr = make_problem({"preset": "tfim4"})
    v = problem_view(pr)
    assert v["kind"] == "spins" and v["n"] == 4
    sv = state_view(pr, pr.psi0, v, {})
    assert len(sv["z"]) == 4 and all(abs(abs(z) - 1) < 1e-9 for z in sv["z"])  # a product start state


def test_view_never_raises():
    class Broken:
        meta, tags, kind, n, d, dla, offset = {"edges": "x"}, set(), "qubit", 3, 8, {}, 0

    assert problem_view(Broken())["kind"] == "generic"
    assert state_view(Broken(), np.ones(8), {"kind": "graph", "n": 3, "edges": "x"}, {}).get("error")


# ------------------------------------------------------------------------------------------ phase reporting
def test_progress_is_a_noop_without_a_sink():
    progress.activate(False)
    progress.phase("x")
    progress.tick(done=1)
    assert progress.snapshot() is None


def test_progress_phase_and_tick():
    progress.activate(True)
    try:
        progress.phase("scoring candidates", total=10)
        s0 = progress.snapshot()
        progress.tick(done=5)
        s1 = progress.snapshot()
        assert s0["phase"] == s1["phase"] == "scoring candidates" and s1["info"] == {"total": 10, "done": 5}
        assert s1["seq"] > s0["seq"] and s1["last"] >= s1["since"]
    finally:
        progress.activate(False)


def test_event_stream_heartbeat_writes_phases(tmp_path):
    from hpcqc.experiments.live import EventStream, read_events

    f = tmp_path / "live" / "r.jsonl"
    es = EventStream(str(f), "r")
    es.start({"problem": {}}, None)
    progress.phase("optimising", evals=0)
    time.sleep(0.8)
    progress.tick(evals=7, E=-1.0)
    time.sleep(0.8)
    es.end({"stop_reason": "test"}, [])
    ev, _ = read_events(str(f))
    ph = [e for e in ev if e["type"] == "phase"]
    assert ph and ph[0]["phase"] == "optimising" and any(e["info"].get("evals") == 7 for e in ph)
    assert ev[-1]["type"] == "end" and progress.snapshot() is None  # closed: recording off again


def test_runs_emit_views_in_their_live_file(tmp_path):
    from hpcqc.experiments.runner import run_config

    cfg = {"name": "v", "problems": [{"preset": "maxcut6"}], "methods": [{"name": "adapt_qaoa", "params": {"p_max": 2}}],  # noqa: E501
           "diagnostics": {"dla": {"enabled": False}}, "trace": {"verbosity": 0, "file": False},
           "output": {"dir": str(tmp_path / "{name}"), "plots": False}}  # fmt: skip
    run_config(cfg, plots=False)
    (lf,) = list((tmp_path / "v" / "live").glob("*.jsonl"))
    ev = [json.loads(x) for x in lf.read_text().splitlines()]
    assert ev[0]["view"]["kind"] == "graph"
    steps = [e for e in ev if e["type"] == "step"]
    assert steps and all(e["view"] and "edge_cut" in e["view"] for e in steps)
    (js,) = list((tmp_path / "v").glob("*.json"))
    assert "view" not in json.dumps(json.loads(js.read_text())["steps"])  # views live only in the live file


# ------------------------------------------------------------------------------------------ papers, molecules
def test_paper_lookup():
    from hpcqc.gui.papers import PAPERS, bibliography, paper_for

    if not bibliography():
        pytest.skip("thesis bibliography not found next to the repository")
    p = paper_for("Zhu 2022")
    assert "Adaptive quantum approximate" in p["title"] and p["arxiv"] == "2005.10258"
    import os

    if os.path.isdir(PAPERS):
        assert p["pdf"] and p["pdf"].endswith(".pdf")
    assert paper_for("spec control") == {}


def test_molecule_list_matches_the_estimator():
    from hpcqc.experiments.estimate import MOLECULE_QUBITS
    from hpcqc.gui.server import molecules

    mols = {m["name"]: m for m in molecules()}
    assert {"H2", "H4", "LiH", "H6", "BeH2", "H8"} <= set(mols)
    for name, m in mols.items():
        assert MOLECULE_QUBITS[name] == m["qubits"], name
    assert mols["H2"]["electrons"] == 2 and mols["LiH"]["electrons"] == 2  # LiH: active space (2e, 5o)


# ------------------------------------------------------------------------------------------ configs from the builder
def test_builder_lists_are_single_values_in_configs():
    from hpcqc.experiments.config import expand_problems, problem_id

    coords = [[0.1, 0.2], [0.8, 0.3], [0.5, 0.9]]
    one = expand_problems([{"type": "tsp", "coords": coords}])
    assert len(one) == 1 and one[0]["coords"] == coords
    two = expand_problems([{"type": "tsp", "coords": [coords, coords[::-1]]}])
    assert len(two) == 2  # a list of position lists is a sweep
    mc = expand_problems([{"type": "maxcut", "n": 3, "edges": [[0, 1], [1, 2]], "pos": [[0, 0], [1, 0], [2, 0]]}])
    assert len(mc) == 1
    pid = problem_id(one[0])
    assert "0.1" not in pid and "_c" in pid
    assert "pos" not in problem_id(mc[0])


def test_estimate_detail_recommends_the_device():
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.gui.server import _estimate_detail

    cfg = load_config({"name": "e", "problems": [{"type": "maxcut", "n": 16}, {"preset": "tsp5f"}],
                       "methods": [{"name": "adapt_qaoa"}]})  # fmt: skip
    runs, _ = expand(cfg)
    det = _estimate_detail(runs, cfg)
    rec = {r["problem"].get("n", r["problem"].get("preset")): det[r["run_id"]] for r in runs}
    assert rec[16]["device_rec"] == "gpu" and rec["tsp5f"]["device_rec"] == "cpu"
    assert all(d["t_dla"] >= d["t_nodla"] for d in det.values())


# ------------------------------------------------------------------------------------------ hard algebra cap
def test_dla_cap_keeps_the_algebra_under_the_cap(tmp_path):
    from hpcqc.experiments.runner import run_config

    cfg = {"name": "cap", "problems": [{"preset": "maxcut6"}],
           "methods": [{"name": "adapt_dla_capped", "params": {"dla_cap_c": 1, "p_max": 12}}],
           "trace": {"verbosity": 0, "file": False}, "output": {"dir": str(tmp_path / "{name}"), "plots": False}}  # fmt: skip  # noqa: E501
    run_config(cfg, plots=False)
    (js,) = list((tmp_path / "cap").glob("*.json"))
    run = json.loads(js.read_text())
    dims = [s["dla"]["dim"] for s in run["steps"] if s.get("dla")]
    assert dims and max(dims) <= 36  # cap = 1 * 6^2
    assert run["final"]["stop_reason"].startswith("algebra cap")
    assert any("dla_cap" in (s.get("extra") or {}) for s in run["steps"])


def test_dla_cap_needs_the_logger(tmp_path, capsys):
    from hpcqc.experiments.runner import run_config

    cfg = {"name": "nocap", "problems": [{"preset": "maxcut6"}],
           "methods": [{"name": "adapt_dla_capped", "params": {"p_max": 3}}],
           "diagnostics": {"dla": {"enabled": False}},
           "trace": {"verbosity": 0, "file": False}, "output": {"dir": str(tmp_path / "{name}"), "plots": False}}  # fmt: skip  # noqa: E501
    import pytest

    from hpcqc.experiments.config import ConfigError

    with pytest.raises(ConfigError, match="dim\\(DLA\\) must be on"):  # refused before any run starts
        run_config(cfg, plots=False)
    assert not list((tmp_path / "nocap").glob("*.json"))


# ------------------------------------------------------------------------------------ live robustness (server side)
def _write_run(f, t0, n_steps):
    import json

    lines = [json.dumps({"t": t0, "type": "start", "run_id": "r1", "pid": 1, "pad": "x" * 200})]
    lines += [json.dumps({"t": t0 + 1 + i, "type": "step", "rec": {"step": i}}) for i in range(n_steps)]
    f.write_text("\n".join(lines) + "\n")


def test_live_rereads_a_rewritten_run_file(tmp_path, monkeypatch):
    """Run again truncates and rewrites the live file; the page's old offset and signature must trigger a re-read
    from 0 (reset) even when the new file is already longer than the old one."""
    from hpcqc.gui import server

    monkeypatch.setattr(server, "_inside_root", lambda p: str(p))
    d = tmp_path / "exp"
    (d / "live").mkdir(parents=True)
    f = d / "live" / "r1.jsonl"
    _write_run(f, 100.0, 2)
    r = server.live({"dir": str(d), "offsets": {}})["runs"]["r1"]
    assert len(r["events"]) == 3 and not r["reset"] and r["sig"]
    off, sig = r["offset"], r["sig"]
    assert "r1" not in server.live({"dir": str(d), "offsets": {"r1": off}, "sigs": {"r1": sig}})["runs"]
    _write_run(f, 200.0, 6)  # new launch, longer than the old file
    r = server.live({"dir": str(d), "offsets": {"r1": off}, "sigs": {"r1": sig}})["runs"]["r1"]
    assert r["reset"] and r["events"][0]["t"] == 200.0 and len(r["events"]) == 7
    f.write_text("")  # truncated, nothing written yet: reset with no events (the page clears the old run)
    r = server.live({"dir": str(d), "offsets": {"r1": r["offset"]}, "sigs": {"r1": r["sig"]}})["runs"]["r1"]
    assert r["reset"] and r["events"] == []


def test_phase_events_carry_the_gpu_fallback(tmp_path, monkeypatch):
    import json
    import time

    from hpcqc.core import progress
    from hpcqc.experiments.live import EventStream
    from hpcqc.sim import device

    monkeypatch.setattr(device, "FALLBACKS", ["GPU unusable (test)"])
    es = EventStream(str(tmp_path / "l.jsonl"), "r")
    es.start({"x": 1})
    progress.phase("optimising", step=1)
    time.sleep(1.2)
    es.close()
    ev = [json.loads(x) for x in open(tmp_path / "l.jsonl", encoding="utf-8")]
    assert any(e["type"] == "phase" and e.get("fallback") == "GPU unusable (test)" for e in ev)


def test_simulated_full_gpu_falls_back_once(monkeypatch):
    import numpy as np

    from hpcqc.sim import device

    monkeypatch.setattr(device, "_MODE", device._MODE)
    monkeypatch.setattr(device, "FALLBACKS", [])
    monkeypatch.setattr(device, "_SIMULATE_FULL", True)
    out = device.put(np.ones(8))
    assert isinstance(out, np.ndarray) and len(device.FALLBACKS) == 1 and "simulated" in device.FALLBACKS[0]
    device.put(np.ones(8))
    assert len(device.FALLBACKS) == 1 and device.mode() == "cpu"


def test_builder_random_tsp_is_the_harness_instance():
    """The builder's "random" TSP asks the server for the cities: same (n, seed) = the same instance as the
    presets tsp4f/tsp5f/tsp6f, every pair connected, Euclidean costs."""
    import numpy as np

    from hpcqc.gui.server import tsp_coords
    from hpcqc.problems.base import make_problem
    from hpcqc.problems.presets import PRESETS

    for name, n, seed in (("tsp4f", 4, 9100), ("tsp5f", 5, 9101), ("tsp6f", 6, 9102)):
        pr = make_problem(dict(PRESETS[name]))
        assert np.allclose(tsp_coords(n, seed)["coords"], pr.meta["coords"], atol=1e-6)


def test_connected_maxcut_graph_and_builder_instance():
    """graph: connected with connectivity p: always connected; p = 0 a tree, p = 1 complete; reproducible from the
    seed. The builder's /api/instance returns an optimal cut (checked by enumeration) and the TSP's optimal tour."""
    import itertools

    import networkx as nx

    from hpcqc.gui.server import instance
    from hpcqc.problems.maxcut import connected_graph

    for n in (2, 5, 9):
        assert len(connected_graph(n, 0.0, 9000)) == n - 1
        assert len(connected_graph(n, 1.0, 9000)) == n * (n - 1) // 2
        for p in (0.0, 0.3, 0.7):
            G = nx.Graph(connected_graph(n, p, 9001))
            G.add_nodes_from(range(n))
            assert nx.is_connected(G)
    assert connected_graph(8, 0.4, 7) == connected_graph(8, 0.4, 7)

    r = instance({"type": "maxcut", "n": 7, "graph": "connected", "p": 0.5, "weighted": True, "seed": 9000})
    edges, side = r["view"]["edges"], r["side"]
    cut = sum(w for i, (a, b, w) in enumerate(edges) if i in set(r["cut"]))
    assert all((side[a] != side[b]) == (i in set(r["cut"])) for i, (a, b, _) in enumerate(edges))
    assert abs(cut - r["C_max"]) < 1e-3  # view weights are rounded to 4 digits
    best = max(sum(w for a, b, w in edges if (m >> a & 1) != (m >> b & 1)) for m in range(1 << 7))
    assert abs(best - r["C_max"]) < 1e-3

    t = instance({"type": "tsp", "cities": 5, "seed": 9101, "encoding": "feasible"})
    xy = t["view"]["coords"]

    def d(a, b):
        return ((xy[a][0] - xy[b][0]) ** 2 + (xy[a][1] - xy[b][1]) ** 2) ** 0.5

    dmax = max(d(a, b) for a in range(5) for b in range(5))  # costs = distance / the largest distance

    def length(tour):
        return sum(d(a, b) for a, b in zip(tour, tour[1:] + tour[:1])) / dmax

    assert t["name"] == "tsp5f-s9101" and t["qubits"] == 17
    assert abs(length(t["view"]["opt_tour"]) - t["L_opt"]) < 1e-9
    assert abs(min(length([0, *q]) for q in itertools.permutations(range(1, 5))) - t["L_opt"]) < 1e-9


def test_method_list_is_complete_for_every_thread():
    """The page can ask for the methods while the server still loads them: nobody may get an empty list."""
    import subprocess
    import sys

    code = (
        "import threading, sys\n"
        "from hpcqc.methods.registry import load_methods\n"
        "sys.setswitchinterval(1e-5)\n"
        "n = []\n"
        "t = [threading.Thread(target=lambda: n.append(len(load_methods()))) for _ in range(8)]\n"
        "[x.start() for x in t]; [x.join() for x in t]\n"
        "assert len(n) == 8 and len(set(n)) == 1 and n[0] > 20, n\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
