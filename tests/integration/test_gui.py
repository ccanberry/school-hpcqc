"""The web GUI's backend: live event files, the JSON API (catalogue, YAML, validation, live, results), and that a run
writes the same steps to its live file as to its JSON."""

import json
import threading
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
    assert any(p["name"] == "select" and p["own"] for p in geo["params"])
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
    assert 0 <= s["cpu"] <= 100 and len(s["cpu_per_core"]) >= 1 and s["mem_total_gb"] > 0
