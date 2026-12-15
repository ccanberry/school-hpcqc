"""The GUI end to end, against a real server on a free port (in-process):

- static files: the page and every script, no path traversal;
- catalogue entries the page relies on (new methods, presets, builder fields), molecules, method panel + paper PDF;
- validation of problem-builder specs with the per-run estimate (device recommendation, time with and without DLA);
- a job started from the GUI: detached, live events with problem pictures, finished with exit code 0;
- a long job survives a server "restart" (re-attach) and is stopped from the GUI (its whole process group);
- comparing two experiments through /api/live (server clock included);
- the JavaScript drawing code (problemview.js) on real problem pictures, through Node (skipped without Node);
- the page in headless Chrome (skipped without Chrome): wizard renders the catalogue; Live shows the problem
  picture, the "now" banner and two compared experiments.

Everything a test writes under results/ or configs/gui/ is named _pytest_gui_* and removed afterwards.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from hpcqc import paths

PREFIX = "_pytest_gui_full"


@pytest.fixture(scope="module")
def srv():
    from hpcqc.gui import server as S
    from hpcqc.gui.system import SystemSampler

    S.Handler.sampler = SystemSampler(interval_s=0.2).start()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(path, body=None, raw=False):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            out = r.read()
            return (out, r.headers.get("Content-Type")) if raw else json.loads(out)

    call.base = base
    call.S = S
    yield call
    httpd.shutdown()
    S.Handler.sampler.stop()
    for p in paths.RESULTS.glob(PREFIX + "*"):
        shutil.rmtree(p, ignore_errors=True)
    for p in (paths.CONFIGS / "gui").glob(PREFIX + "*.yaml"):
        p.unlink()


def _wait(pred, timeout, every=0.5):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = pred()
        if v:
            return v
        time.sleep(every)
    return None


# ------------------------------------------------------------------------------------------ static files
def test_page_and_scripts_are_served(srv):
    html, ctype = srv("/", raw=True)
    assert ctype.startswith("text/html")
    page = html.decode()
    for js in ("charts.js", "tips.js", "problemview.js", "builder.js", "app.js"):
        assert f"/static/{js}" in page
        body, ct = srv(f"/static/{js}", raw=True)
        assert len(body) > 1000 and "javascript" in ct
    for el in ("l-now-body", "pv-body", "b-body", "l-compare", "adv-res"):
        assert f'id="{el}"' in page, el


def test_static_refuses_path_traversal(srv):
    with pytest.raises(urllib.error.HTTPError):
        srv("/static/../server.py", raw=True)
    with pytest.raises(urllib.error.HTTPError):
        srv("/static/%2e%2e/server.py", raw=True)


# ------------------------------------------------------------------------------------------ catalogue and panels
def test_catalog_has_what_the_page_needs(srv):
    cat = srv("/api/catalog")
    names = {m["name"] for m in cat["methods"]}
    assert {"adapt_dla_capped", "ceo_adapt", "adapt_qaoa", "quantumnas"} <= names
    presets = {p["preset"] for p in cat["presets"]}
    assert {"h6", "beh2", "h8", "lih_full"} <= presets
    fields = {k: {f["name"] for f in v} for k, v in cat["problem_types"].items()}
    assert {"coords"} <= fields["tsp"] and {"edges", "pos"} <= fields["maxcut"] and "name" in fields["molecule"]


def test_molecules_endpoint(srv):
    mols = {m["name"]: m for m in srv("/api/molecules")}
    assert mols["H8"]["qubits"] == 16 and mols["H8"]["bond"] == 1.0 and mols["BeH2"]["atoms"] == ["Be", "H", "H"]


def test_method_panel_and_paper(srv):
    m = srv("/api/method_info?method=adapt_qaoa")
    assert m["family"] == 1 and m["how"] and m["params"] and m["reference"] == "Zhu 2022"
    assert any(p["own"] for p in m["params"])
    if m["paper"].get("pdf_url"):
        pdf, ct = srv(m["paper"]["pdf_url"], raw=True)
        assert ct == "application/pdf" and pdf[:4] == b"%PDF"
    cap = srv("/api/method_info?method=adapt_dla_capped")
    assert any("hard algebra cap" in h["h"] for h in cap["how"])
    with pytest.raises(urllib.error.HTTPError):
        srv("/api/paper?method=random_adapt", raw=True)  # no paper for the control


# ------------------------------------------------------------------------------------------ builder + estimate
def test_validate_builder_problems_with_estimates(srv):
    tsp = {"type": "tsp", "coords": [[0.1, 0.8], [0.9, 0.7], [0.7, 0.1], [0.25, 0.25], [0.5, 0.5]],
           "encoding": "feasible"}  # fmt: skip
    mc = {"type": "maxcut", "n": 16, "graph": "3regular", "weighted": True, "seed": 9000}
    cfg = {"name": PREFIX + "_v", "problems": [tsp, dict(tsp, encoding="onehot_penalty"), mc],
           "methods": [{"name": "adapt_qaoa"}, {"name": "ceo_adapt"}]}  # fmt: skip
    v = srv("/api/validate", {"cfg": cfg})
    assert v["ok"], v.get("errors")
    assert len(v["runs"]) == 3 and len(v["skipped"]) == 3  # ceo_adapt is chemistry-only
    by = {r["problem"]: r for r in v["runs"]}
    feas = next(r for r in v["runs"] if "encodingfeasible" in r["run_id"] or r["dim"] == 24)
    assert feas["device_rec"] == "cpu" and feas["dim"] == 24
    onehot = next(r for r in v["runs"] if r.get("qubits") == 16 and "tsp" in r["run_id"])
    assert onehot["device_rec"] == "gpu"
    for r in by.values():
        assert r["t_nodla"] and r["t_dla"] >= r["t_nodla"] and r["device_why"]
    assert v["est_total_dla_s"] >= v["est_total_nodla_s"] > 0


def test_compat_of_builder_problems(srv):
    r = srv("/api/compat", {"problem": {"type": "maxcut", "n": 4, "edges": [[0, 1], [1, 2], [2, 3], [3, 0]],
                                        "pos": [[0, 0], [1, 0], [1, 1], [0, 1]], "weighted": False}})  # fmt: skip
    assert r["problem"]["n"] == 4 and r["methods"]["adapt_qaoa"]["ok"] and not r["methods"]["ceo_adapt"]["ok"]
    r = srv("/api/compat", {"problem": {"type": "molecule", "name": "H4", "bond": 1.5}})
    assert r["problem"]["n"] == 8 and r["methods"]["ceo_adapt"]["ok"]


# ------------------------------------------------------------------------------------------ jobs
def _job_cfg(name, problem, method, params):
    return {"name": name, "seeds_policy": "learn", "problems": [problem],
            "methods": [{"name": method, "params": params}], "diagnostics": {"dla": {"enabled": True}},
            "output": {"plots": False}}  # fmt: skip


def test_job_without_the_setsid_command_and_with_spawn(srv, monkeypatch):
    """The macOS path, run on Linux: no `setsid` command (Python wrapper) and spawned run and DLA processes."""
    real = shutil.which
    monkeypatch.setattr(shutil, "which", lambda c, *a, **k: None if c == "setsid" else real(c, *a, **k))
    monkeypatch.setenv("HPCQC_START_METHOD", "spawn")
    name = PREFIX + "_spawn"
    cfg = _job_cfg(name, {"preset": "h2"}, "adapt_vqe", {"p_max": 2})
    cfg["methods"].append({"name": "qubit_adapt", "params": {"p_max": 2}})
    cfg["diagnostics"]["dla"]["worker"] = True
    r = srv("/api/run", {"cfg": cfg})  # no "jobs": the default, several at a time
    assert r["ok"] and r["job"]["pid"]
    st = _wait(lambda: next((j for j in srv("/api/jobs") if j["id"] == r["job"]["id"] and j["state"] != "running"),
                            None), 240)  # fmt: skip
    assert st and st["state"] == "done" and st["returncode"] == 0, st and st["log_tail"]
    assert "up to 2 runs at a time" in "\n".join(st["log_tail"])
    for f in (paths.RESULTS / name).glob(f"{name}*.json"):
        assert json.loads(f.read_text())["steps"][-1]["dla"]["status"] in ("exact", "saturated")


def test_job_runs_detached_and_streams_pictures(srv):
    name = PREFIX + "_job"
    r = srv("/api/run", {"cfg": _job_cfg(name, {"preset": "maxcut6"}, "adapt_qaoa", {"p_max": 3}), "jobs": 1})
    assert r["ok"] and r["job"]["pid"] and r["job"]["state"] == "running"
    out = paths.RESULTS / name
    assert (out / "gui_job.pid").exists() and (out / "gui_job.json").exists()
    st = _wait(lambda: next((j for j in srv("/api/jobs") if j["id"] == r["job"]["id"] and j["state"] != "running"),
                            None), 240)  # fmt: skip
    assert st and st["state"] == "done" and st["returncode"] == 0, st and st["log_tail"]
    live = srv("/api/live", {"dir": f"results/{name}", "offsets": {}})
    assert isinstance(live["now"], float)
    (run,) = live["runs"].values()
    ev = run["events"]
    assert ev[0]["type"] == "start" and ev[0]["view"]["kind"] == "graph" and ev[-1]["type"] == "end"
    steps = [e for e in ev if e["type"] == "step"]
    assert len(steps) >= 2 and all("edge_cut" in e["view"] for e in steps)
    exps = {e["dir"]: e for e in srv("/api/experiments")}
    assert exps[f"results/{name}"]["runs"] == 1  # gui_job.json is not counted as a run


def test_long_job_survives_a_server_restart_and_stops(srv):
    name = PREFIX + "_long"
    r = srv("/api/run", {"cfg": _job_cfg(name, {"preset": "h6"}, "ceo_adapt", {"p_max": 60}), "jobs": 1})
    jid, pid = r["job"]["id"], r["job"]["pid"]
    assert _wait(lambda: list((paths.RESULTS / name / "live").glob("*.jsonl")), 120), "the run never started"
    S = srv.S
    S.JOBS.clear()  # what a restarted server sees
    S.attach_running()
    assert jid in S.JOBS and S.JOBS[jid].alive() and S.JOBS[jid].pid == pid
    assert srv("/api/stop", {"id": jid})["ok"]
    st = _wait(lambda: next((j for j in srv("/api/jobs") if j["id"] == jid and j["state"] != "running"), None), 30)
    assert st and st["state"] in ("stopped", "failed")
    time.sleep(1)
    alive = subprocess.run(["pgrep", "-f", f"{name}.yaml"], capture_output=True, text=True).stdout.split()
    assert not alive, f"processes left: {alive}"


def test_live_compares_two_experiments(srv):
    a = srv("/api/live", {"dir": f"results/{PREFIX}_job", "offsets": {}})
    b = srv("/api/live", {"dir": f"results/{PREFIX}_long", "offsets": {}})
    assert a["runs"] and b["runs"] and set(a["runs"]).isdisjoint(b["runs"])


# ------------------------------------------------------------------------------------------ JavaScript drawing (Node)
JS = paths.ROOT / "src" / "hpcqc" / "gui" / "static"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_problemview_draws_every_kind(tmp_path):
    from hpcqc.experiments.views import problem_view, state_view
    from hpcqc.problems.base import make_problem

    cases = {}
    for key in ("maxcut6", "tsp5f", "tsp4p", "h2", "tfim4"):
        pr = make_problem({"preset": key})
        v = problem_view(pr)
        cases[key] = [v, state_view(pr, pr.psi0, v, {})]
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    script = f"""
      global.window = global; global.document = {{documentElement: {{dataset: {{theme: "light"}}}}}};
      require("vm").runInThisContext(require("fs").readFileSync({json.dumps(str(JS / "problemview.js"))}, "utf8"));
      const C = JSON.parse(require("fs").readFileSync({json.dumps(str(tmp_path / "cases.json"))}, "utf8"));
      const out = {{}};
      for (const [k, [v, sv]] of Object.entries(C)) out[k] = drawProblem(v, sv);
      out.none = drawProblem(null, null);
      document.documentElement.dataset.theme = "dark"; out.dark = drawProblem(C.maxcut6[0], C.maxcut6[1]);
      console.log(JSON.stringify(out));
    """
    res = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    html = json.loads(res.stdout)
    assert "<svg" in html["maxcut6"] and "Most likely cuts" in html["maxcut6"]
    assert "City × position" in html["tsp5f"] and "valid tours" in html["tsp4p"]
    assert "Orbital occupation" in html["h2"] and "HF weight" in html["h2"]
    assert "<svg" in html["tfim4"] and "No problem picture" in html["none"] and html["dark"] != html["maxcut6"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_scripts_parse():
    for f in ("app.js", "tips.js", "problemview.js", "builder.js", "charts.js"):
        r = subprocess.run(["node", "-e", f"new Function(require('fs').readFileSync({json.dumps(str(JS / f))}, 'utf8'))"],  # noqa: E501
                           capture_output=True, text=True)  # fmt: skip
        assert r.returncode == 0, (f, r.stderr)


# ------------------------------------------------------------------------------------------ the page in a browser
def _chrome():
    for c in ("/mnt/c/Program Files/Google/Chrome/Application/chrome.exe",
              "/mnt/c/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"):  # fmt: skip
        if os.path.exists(c):
            return c
    return shutil.which("chromium") or shutil.which("google-chrome")


def _dom(url, budget_ms=9000):
    r = subprocess.run([_chrome(), "--headless=new", "--disable-gpu", "--window-size=1600,1200",
                        f"--virtual-time-budget={budget_ms}", "--dump-dom", url],
                       capture_output=True, text=True, timeout=120)  # fmt: skip
    return r.stdout


@pytest.mark.skipif(_chrome() is None, reason="no Chrome/Edge for a headless check")
def test_browser_wizard_renders_the_catalogue(srv):
    dom = _dom(srv.base + "/#configure")
    assert 'data-m="adapt_qaoa"' in dom and 'data-m="adapt_dla_capped"' in dom  # method tiles from /api/catalog
    assert 'data-fam="vqe"' in dom and 'data-fam="qaoa"' in dom  # the problem builder's first choice


@pytest.mark.skipif(_chrome() is None, reason="no Chrome/Edge for a headless check")
def test_browser_live_page_with_comparison(srv):
    a, b = f"results/{PREFIX}_job", f"results/{PREFIX}_long"
    dom = _dom(f"{srv.base}/?dir={a}&cmp={b}#live")
    assert "Nothing is running right now" in dom or "Running now" in dom  # the "now" banner
    assert "pv-svg" in dom  # the problem picture of the selected run
    assert f"{PREFIX}_long" in dom and "exp-sep" in dom  # the compared experiment's runs, grouped
