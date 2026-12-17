"""The web GUI's backend: live event files, the JSON API (catalogue, YAML, validation, live, results), and that a run
writes the same steps to its live file as to its JSON."""

import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from hpcqc.experiments.config import load_config
from hpcqc.experiments.live import events_from_json, live_path, read_events
from hpcqc.experiments.runner import run_config


def _cfg(tmp_path, name="guitest"):
    return {
        "name": name,
        "problems": [{"preset": "maxcut6"}],
        "methods": [{"name": "adapt_qaoa", "params": {"p_max": 3}}],
        "diagnostics": {"dla": {"enabled": True}, "metric_rank": True},
        "trace": {"verbosity": 0, "file": False},
        "output": {"dir": str(tmp_path / "{name}"), "plots": False},
    }


@pytest.fixture(scope="module")
def finished_run():
    """One finished run inside results/ (the API serves only the project), removed afterwards."""
    import shutil

    from hpcqc import paths

    base = paths.RESULTS / "_pytest_gui"
    run_config(_cfg(base), plots=False)
    out = base / "guitest"
    (js,) = [p for p in out.glob("*.json")]
    yield out, json.loads(js.read_text())
    shutil.rmtree(base, ignore_errors=True)


def test_live_file_mirrors_the_run_json(finished_run):
    out, run = finished_run
    ev, off = read_events(live_path(str(out), run["run_id"]))
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "start" and kinds[-1] == "end"
    steps = [e["rec"] for e in ev if e["type"] == "step"]
    assert [s["step"] for s in steps] == [s["step"] for s in run["steps"]]
    assert [round(s["E"], 12) for s in steps] == [round(s["E"], 12) for s in run["steps"]]
    assert ev[0]["intro"] and ev[0]["intro"][0]["level"] == 0  # teaching introduction, as sections
    assert any(e.get("narration") for e in ev if e["type"] == "step")  # plain-words narration per step
    assert ev[-1]["final"]["stop_reason"] == run["final"]["stop_reason"]
    again, off2 = read_events(live_path(str(out), run["run_id"]), off)  # incremental: nothing new
    assert again == [] and off2 == off


def test_events_from_json_replays_old_runs(finished_run):
    _, run = finished_run
    ev = events_from_json(run)
    assert ev[0]["type"] == "start" and ev[-1]["type"] == "end"
    assert sum(e["type"] == "step" for e in ev) == len(run["steps"])


def test_read_events_ignores_a_half_written_line(tmp_path):
    f = tmp_path / "x.jsonl"
    f.write_text('{"type": "start"}\n{"type": "st')
    ev, off = read_events(str(f))
    assert [e["type"] for e in ev] == ["start"] and off == len('{"type": "start"}\n')


def test_events_can_be_switched_off(tmp_path):
    cfg = _cfg(tmp_path, "noevents")
    cfg["output"]["events"] = False
    run_config(cfg, plots=False)
    assert not (tmp_path / "noevents" / "live").exists()
    assert load_config(cfg)["output"]["events"] is False


@pytest.fixture(scope="module")
def server():
    from hpcqc.gui import server as S
    from hpcqc.gui.system import SystemSampler

    S.Handler.sampler = SystemSampler(interval_s=0.2).start()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data)) as r:
            return json.loads(r.read())

    yield call
    httpd.shutdown()
    S.Handler.sampler.stop()


def test_api_catalog_and_explain(server):
    cat = server("/api/catalog")
    names = {m["name"] for m in cat["methods"]}
    assert {"adapt_qaoa", "geo_adapt", "falqon"} <= names
    assert {p["preset"] for p in cat["presets"]} >= {"maxcut6", "h4", "tsp4f"}
    geo = next(m for m in cat["methods"] if m["name"] == "geo_adapt")
    assert any(p["name"] == "geo_kappa" and p["default"] == 5 and p["src"] == "paper" for p in geo["params"])
    assert "geo_adapt" in server("/api/explain?method=geo_adapt")["text"]


def test_api_validate_reports_errors_with_suggestions(server):
    bad = server(
        "/api/validate", {"cfg": {"name": "x", "problems": [{"preset": "maxcut7"}], "methods": [{"name": "adapt_qoa"}]}}
    )
    assert (
        not bad["ok"] and any("adapt_qaoa" in e for e in bad["errors"]) and any("maxcut6" in e for e in bad["errors"])
    )
    ok = server(
        "/api/validate", {"cfg": {"name": "x", "problems": [{"preset": "maxcut6"}], "methods": [{"name": "qaoa"}]}}
    )
    assert ok["ok"] and len(ok["runs"]) == 1


def test_api_yaml_roundtrip(server):
    cfg = {
        "name": "y",
        "problems": [{"preset": "h4"}],
        "methods": [{"name": "adapt_vqe", "params": {"pool": ["fermionic", "qubit"]}}],
    }
    y = server("/api/yaml", {"cfg": cfg})["yaml"]
    v = server("/api/validate", {"yaml": y})
    assert v["ok"] and len(v["runs"]) == 2  # the list sweeps the pool


def test_api_compat(server):
    r = server("/api/compat", {"problem": {"preset": "tsp4f"}})
    assert r["problem"]["kind"] == "feasible"
    assert r["methods"]["adapt_qaoa"]["ok"] and not r["methods"]["hea_vqe"]["ok"]  # gate-level HEA needs qubits
    assert "applies to" in r["methods"]["hea_vqe"]["why"]


def test_api_live_and_results(server, finished_run):
    out, run = finished_run
    from hpcqc import paths

    rel = str(out.relative_to(paths.ROOT))
    live = server("/api/live", {"dir": rel, "offsets": {}})
    ev = live["runs"][run["run_id"]]["events"]
    assert ev[0]["type"] == "start" and ev[-1]["type"] == "end"
    off = live["runs"][run["run_id"]]["offset"]
    assert server("/api/live", {"dir": rel, "offsets": {run["run_id"]: off}})["runs"] == {}  # nothing new
    res = server("/api/results", {"dirs": [rel]})
    assert res["n"] == 1 and "method" in res["runs"]["headers"] and res["compare"]["rows"]
    assert any(e["dir"] == rel for e in server("/api/experiments"))


def test_api_refuses_paths_outside_the_project(server):
    import urllib.error

    with pytest.raises(urllib.error.HTTPError):
        server("/api/live", {"dir": "/etc", "offsets": {}})


def test_api_system(server):
    s = server("/api/system")
    for _ in range(100):  # the first sample needs nvidia-smi and a process scan: seconds on a busy machine
        if "cpu" in s:
            break
        time.sleep(0.2)
        s = server("/api/system")
    assert 0 <= s["cpu"] <= 100 and len(s["cpu_per_core"]) >= 1 and s["mem_total_gb"] > 0


def test_catalog_method_types():
    """The problem step offers the problems a method is made for: VQE type -> molecules and spin models,
    QAOA type -> MaxCut / TSP / chains, general -> both."""
    from hpcqc.gui.server import catalog

    task = {m["name"]: m["task"] for m in catalog()["methods"]}
    assert set(task.values()) <= {"vqe", "qaoa", "general"}
    for name in ("adapt_vqe", "qubit_adapt", "ceo_adapt", "hea_vqe", "fqa", "geo_adapt", "nova_adapt", "rl_qas"):
        assert task[name] == "vqe", name
    for name in ("qaoa", "adapt_qaoa", "dynamic_adapt_qaoa", "ahwo_qaoa", "falqon", "quantum_dropout"):
        assert task[name] == "qaoa", name
    assert task["random_adapt"] == "general"


# ------------------------------------------------------------------------------------------ fast Live / safe replies
def test_api_live_slim_and_full_run(server, finished_run):
    """The page asks with slim: true. A finished run then comes as a light overview (the chart numbers only), and
    /api/live_run gives its full events when it is selected. Nothing new: nothing is sent, the file is not read."""
    out, run = finished_run
    from hpcqc import paths

    rel, rid = str(out.relative_to(paths.ROOT)), run["run_id"]
    full, off = read_events(live_path(str(out), rid))
    r = server("/api/live", {"dir": rel, "offsets": {}, "slim": True})["runs"][rid]
    assert r["slim"] and r["offset"] == off and r["sig"]
    ev = r["events"]
    assert [e["type"] for e in ev] == ["start"] + ["step"] * len(run["steps"]) + ["end"]
    for a, b in zip([e["rec"] for e in ev[1:-1]], run["steps"]):
        assert a["step"] == b["step"] and a["E"] == b["E"] and a["budget"] == b["budget"]
        assert a["metrics"]["r"] == b["metrics"]["r"]
        assert "selection" not in a and "views" not in a  # candidate scores and pictures only in the full run
        if b.get("dla", {}).get("dim") is not None:
            assert a["dla"]["dim"] == b["dla"]["dim"]
    assert ev[0]["header"]["problem"]["name"] == run["problem"]["name"]
    assert ev[-1]["final"]["stop_reason"] == run["final"]["stop_reason"]
    got = server("/api/live_run", {"dir": rel, "run": rid})
    assert got["events"] == json.loads(json.dumps(full)) and got["offset"] == off
    again = server("/api/live", {"dir": rel, "offsets": {rid: off}, "sigs": {rid: r["sig"]}, "slim": True})
    assert again["runs"] == {} and again["more"] == 0
    assert "error" in server("/api/live_run", {"dir": rel, "run": "../../etc/passwd"})


def test_api_live_slim_json_runs_and_pieces(server, finished_run, monkeypatch):
    """Runs without a live file (from before the GUI) come from their JSON; JSON files that are not runs are skipped
    (and not read again). A folder that takes longer than LIVE_CHUNK_S arrives in pieces: "more" counts what is
    still to come, and the next call brings it."""
    import shutil

    from hpcqc import paths
    from hpcqc.gui import server as S

    out, run = finished_run
    d = paths.RESULTS / "_pytest_gui_json"
    d.mkdir(exist_ok=True)
    try:
        for i in range(3):
            (d / f"old-{i}.json").write_text(json.dumps({**run, "run_id": f"old-{i}"}))
        (d / "notes.json").write_text('{"just": "a note"}')
        monkeypatch.setattr(S, "LIVE_CHUNK_S", 0.0)
        monkeypatch.setattr(S, "LIVE_BATCH", 1)
        rel, seen, more = str(d.relative_to(paths.ROOT)), {}, []
        for _ in range(5):
            r = server("/api/live", {"dir": rel, "offsets": {k: -1 for k in seen}, "slim": True})
            seen.update(r["runs"])
            more.append(r["more"])
            if not r["more"]:
                break
        assert more[0] > 0 and more[-1] == 0, more  # in pieces
        assert sorted(seen) == ["old-0", "old-1", "old-2"]
        assert all(v["slim"] and v["source"] == "json" and v["offset"] == -1 for v in seen.values())
        assert server("/api/live", {"dir": rel, "offsets": {}, "slim": True})["more"] == 0  # all known now
        assert any(e["dir"] == rel for e in server("/api/experiments"))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_replies_never_contain_nan():
    """NaN / inf are not JSON: one of them makes the browser refuse the whole reply. dumps() sends null instead."""
    import numpy as np

    from hpcqc.gui.server import dumps

    out = json.loads(dumps({"a": float("nan"), "b": [1.5, float("inf"), np.float64(2.0)], 3: {"c": -float("inf")}}))
    assert out == {"a": None, "b": [1.5, None, 2.0], "3": {"c": None}}
    assert json.loads(dumps({"x": [1, "y"]})) == {"x": [1, "y"]}


def test_slim_keeps_the_first_last_and_target_steps():
    from hpcqc.gui.overview import MAX_STEPS, slim

    recs = [{"step": k, "E": -k / 1000, "budget": k, "reached": k >= 537, "metrics": {"r": k / 1000, "x": float("nan")},
             "selection": {"top": [["X0", 1.0, 1.0]]}} for k in range(1000)]  # fmt: skip
    ev = [{"type": "start", "header": {"problem": {"name": "p"}}}] + [{"type": "step", "rec": r} for r in recs]
    assert slim(ev) is None  # not finished: never slimmed
    out = slim(ev + [{"type": "end", "final": {"stop_reason": "target reached", "reached": True, "steps": 999}}])
    steps = [e["rec"]["step"] for e in out if e["type"] == "step"]
    assert len(steps) <= MAX_STEPS + 1 and steps == sorted(set(steps))
    assert {0, 537, 999} <= set(steps)  # first, first target hit, last
    rec = next(e["rec"] for e in out if e["type"] == "step" and e["rec"]["step"] == 537)
    assert rec["metrics"] == {"r": 0.537, "x": None} and "selection" not in rec
