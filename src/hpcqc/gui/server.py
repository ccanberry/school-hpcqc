"""`hpcqc gui`: a local web page to configure experiments, start them, watch them live and compare results.

Everything goes through the same code as the command line:
- the forms are filled from the method catalogue, the problem presets and the config schema;
- "Validate" is `hpcqc validate` (same errors, same run list, same time estimates);
- "Run" writes the config to configs/gui/<name>.yaml and starts `hpcqc run` on it as a separate process, so a run
  started here can be repeated from a terminal with the same file;
- the live view follows the event files every run writes (results/<name>/live/<run_id>.jsonl), so it also shows
  runs started from a terminal, and finished runs are replayed from their JSON;
- the results view is `hpcqc results` / `hpcqc compare`.

Only the standard library's HTTP server is used. It listens on 127.0.0.1 only.
"""

from __future__ import annotations

import glob
import inspect
import json
import mimetypes
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import yaml

from hpcqc import paths

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
GUI_CONFIGS = paths.CONFIGS / "gui"


# --------------------------------------------------------------------------------------------- helpers


def _jsonable(v):
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return str(v)


def _inside_root(p: str) -> str:
    """Absolute path of p (relative paths from the project root); refuses anything outside the project."""
    full = os.path.realpath(p if os.path.isabs(p) else os.path.join(paths.ROOT, p))
    root = os.path.realpath(paths.ROOT)
    if full != root and not full.startswith(root + os.sep):
        raise PermissionError(f"{p} is outside the project")
    return full


def _rel(p: str) -> str:
    try:
        return os.path.relpath(p, paths.ROOT)
    except ValueError:
        return p


# --------------------------------------------------------------------------------------------- catalogue


_CATALOG = None


def catalog() -> dict:
    """Methods (with every parameter and its default), problem presets and types, optimizers, config defaults."""
    global _CATALOG
    if _CATALOG is not None:
        return _CATALOG
    from hpcqc.experiments.config import DEFAULT_CFG, OPTIMIZER_KEYS, OPTIMIZERS, SEEDS
    from hpcqc.methods.explain import parameters
    from hpcqc.methods.registry import FAMILY_NAMES, load_methods
    from hpcqc.problems.base import load_problem_types
    from hpcqc.problems.presets import PRESETS

    methods = []
    for s in sorted(load_methods().values(), key=lambda s: (s.family, s.is_variant, s.name)):
        shown, _ = parameters(s)
        relevant = {k for k, _, _ in shown}
        params = [
            {"name": k, "default": _jsonable(v), "own": k in s.defaults, "relevant": k in relevant}
            for k, v in s.params.items()
        ]
        params.sort(key=lambda p: (not p["own"], not p["relevant"], p["name"]))
        demo = s.demo or ()
        methods.append(
            {
                "name": s.name,
                "family": s.family,
                "doc": s.doc,
                "reference": s.reference,
                "code": s.code_source,
                "applies": sorted(s.applies_to),
                "needs": sorted(s.needs),
                "variant": s.is_variant,
                "demo_problem": demo[0] if demo else None,
                "look_for": demo[2] if len(demo) > 2 else "",
                "params": params,
            }
        )
    types = {}
    for name, fn in load_problem_types().items():
        sig = inspect.signature(fn)
        fields = [
            {"name": k, "default": _jsonable(None if v.default is inspect.Parameter.empty else v.default)}
            for k, v in sig.parameters.items()
            if v.kind != inspect.Parameter.VAR_KEYWORD
        ]
        types[name] = fields
    presets = [{**_jsonable(v), "preset": k} for k, v in PRESETS.items()]  # `name` inside is the label
    _CATALOG = {
        "methods": methods,
        "families": {str(k): v for k, v in FAMILY_NAMES.items()},
        "presets": presets,
        "problem_types": types,
        "optimizers": sorted(OPTIMIZERS),
        "optimizer_keys": sorted(OPTIMIZER_KEYS),
        "seeds_policies": sorted(SEEDS),
        "defaults": _jsonable(DEFAULT_CFG),
        "root": str(paths.ROOT),
    }
    return _CATALOG


_PROBLEMS: dict = {}
_PLOCK = threading.Lock()


def compat(spec: dict) -> dict:
    """Build the problem once (cached) and say which methods apply to it."""
    from hpcqc.methods.registry import compatible, load_methods
    from hpcqc.problems import make_problem

    key = json.dumps(spec, sort_keys=True)
    with _PLOCK:
        pr = _PROBLEMS.get(key)
    if pr is None:
        pr = make_problem(dict(spec))
        with _PLOCK:
            _PROBLEMS[key] = pr
    out = {}
    for s in load_methods().values():
        ok, why = compatible(s, pr)
        out[s.name] = {"ok": ok, "why": why}
    summ = pr.summary()
    info = {k: summ.get(k) for k in ("name", "kind", "n", "d", "E0", "tags") if k in summ}
    return {"problem": _jsonable(info), "methods": out}


# --------------------------------------------------------------------------------------------- configs


def _cfg_from(body: dict) -> dict:
    if "yaml" in body and body["yaml"] is not None:
        cfg = yaml.safe_load(body["yaml"]) or {}
        if not isinstance(cfg, dict):
            raise ValueError("the YAML must be a mapping (name:, problems:, methods:, ...)")
        return cfg
    return body.get("cfg") or {}


def to_yaml(cfg: dict) -> str:
    return yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=110, allow_unicode=True)


def validate_cfg(raw: dict) -> dict:
    from hpcqc.experiments.config import ConfigError, expand, load_config, output_dir, validate
    from hpcqc.experiments.runner import estimate_runs

    errs = validate(raw)
    if errs:
        return {"ok": False, "errors": errs}
    try:
        cfg = load_config(raw)
        runs, skipped = expand(cfg)
    except (ConfigError, KeyError, ValueError, TypeError) as e:
        return {"ok": False, "errors": [str(e.args[0] if e.args else e)]}
    est = estimate_runs(runs, cfg)
    rows = [
        {
            "run_id": r["run_id"],
            "method": r["method"]["name"],
            "params": _jsonable(r["method"]["params"]),
            "problem": r["problem"].get("name") or r["problem"].get("preset") or r["problem"].get("type"),
            "optimizer": r["optimizer"]["name"],
            "est_s": est.get(r["run_id"]),
        }
        for r in runs
    ]
    return {
        "ok": True,
        "errors": [],
        "runs": rows,
        "skipped": [str(s) for s in skipped],
        "est_total_s": sum(v for v in est.values() if v),
        "out_dir": _rel(output_dir(cfg)),
    }


def config_files() -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(paths.CONFIGS / "**" / "*.yaml"), recursive=True)):
        out.append({"path": _rel(f), "mtime": os.path.getmtime(f)})
    return out


# --------------------------------------------------------------------------------------------- jobs


class Job:
    def __init__(self, jid, name, cfg_path, out_dir, argv):
        self.id, self.name, self.cfg_path, self.out_dir = jid, name, cfg_path, out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.log = os.path.join(out_dir, "gui_run.log")
        self.started = time.time()
        self.ended = None
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        with open(self.log, "w") as f:
            f.write("$ " + " ".join(argv[2:]) + "\n")
        self.proc = subprocess.Popen(
            argv,
            cwd=str(paths.ROOT),
            stdout=open(self.log, "a"),
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own process group: Stop ends the run and every worker it started
            env=env,
        )

    def status(self):
        rc = self.proc.poll()
        if rc is not None and self.ended is None:
            self.ended = time.time()
        return {
            "id": self.id,
            "name": self.name,
            "config": _rel(self.cfg_path),
            "dir": _rel(self.out_dir),
            "pid": self.proc.pid,
            "state": "running" if rc is None else ("done" if rc == 0 else ("stopped" if rc < 0 else "failed")),
            "returncode": rc,
            "started": self.started,
            "elapsed_s": round((self.ended or time.time()) - self.started, 1),
            "log_tail": _tail(self.log, 30),
        }

    def stop(self):
        if self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass


def _tail(path, n):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 8000))
            return f.read().decode(errors="replace").splitlines()[-n:]
    except OSError:
        return []


JOBS: dict[str, Job] = {}


def start_job(body: dict) -> dict:
    from hpcqc.experiments.config import load_config, output_dir, safe_id

    raw = _cfg_from(body)
    v = validate_cfg(raw)
    if not v["ok"]:
        return {"ok": False, "errors": v["errors"]}
    name = safe_id(raw.get("name") or "gui")
    GUI_CONFIGS.mkdir(parents=True, exist_ok=True)
    cfg_path = str(GUI_CONFIGS / f"{name}.yaml")
    with open(cfg_path, "w") as f:
        f.write(f"# written by `hpcqc gui` {time.strftime('%Y-%m-%d %H:%M:%S')}; rerun: hpcqc run {_rel(cfg_path)}\n")
        f.write(to_yaml(raw))
    out_dir = output_dir(load_config(raw))
    argv = [sys.executable, "-m", "hpcqc.cli", "run", cfg_path, "--jobs", str(int(body.get("jobs") or 1))]
    if body.get("force"):
        argv.append("--force")
    if body.get("resume"):
        argv.append("--resume")
    if body.get("max_time"):
        argv += ["--max-time", str(float(body["max_time"]))]
    jid = f"{name}-{time.strftime('%H%M%S')}"
    JOBS[jid] = Job(jid, name, cfg_path, out_dir, argv)
    return {"ok": True, "job": JOBS[jid].status()}


# --------------------------------------------------------------------------------------------- results and live


def experiments() -> list[dict]:
    """Result directories (any folder under results/ holding run JSONs or live event files), newest first."""
    out = {}
    base = str(paths.RESULTS)
    for dp, dns, fns in os.walk(base):
        depth = dp[len(base) :].count(os.sep)
        if depth > 3:
            dns[:] = []
            continue
        dns[:] = [d for d in dns if d not in ("traces", "figures", "__pycache__")]
        if os.path.basename(dp) == "live":
            parent = os.path.dirname(dp)
            e = out.setdefault(parent, {"runs": 0, "live": 0, "mtime": 0})
            e["live"] = sum(1 for f in fns if f.endswith(".jsonl"))
            e["mtime"] = max([e["mtime"]] + [os.path.getmtime(os.path.join(dp, f)) for f in fns])
            continue
        js = [f for f in fns if f.endswith(".json") and f not in ("status.json", "walls.json")]
        if js:
            e = out.setdefault(dp, {"runs": 0, "live": 0, "mtime": 0})
            e["runs"] = len(js)
            e["mtime"] = max([e["mtime"]] + [os.path.getmtime(os.path.join(dp, f)) for f in js])
    running = {os.path.realpath(j.out_dir) for j in JOBS.values() if j.proc.poll() is None}
    rows = [
        {"dir": _rel(d), **v, "running": os.path.realpath(d) in running}
        for d, v in out.items()
        if os.path.basename(d) != "live"
    ]
    return sorted(rows, key=lambda r: -r["mtime"])


def live(body: dict) -> dict:
    """New events of every run in a result directory since the offsets the page already has."""
    from hpcqc.experiments.live import events_from_json, read_events

    d = _inside_root(body["dir"])
    offsets = body.get("offsets") or {}
    out = {}
    have_live = set()
    for f in sorted(glob.glob(os.path.join(d, "live", "*.jsonl"))):
        rid = os.path.basename(f)[: -len(".jsonl")]
        have_live.add(rid)
        off = int(offsets.get(rid, 0))
        if off < 0:
            continue
        ev, new = read_events(f, off)
        if ev or rid not in offsets:
            out[rid] = {"events": ev, "offset": new, "source": "live"}
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        rid = os.path.basename(f)[: -len(".json")]
        if rid in have_live or rid in offsets or os.path.basename(f) in ("status.json", "walls.json"):
            continue
        try:
            js = json.load(open(f))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(js, dict) and "steps" in js and "method" in js:
            out[js.get("run_id", rid)] = {"events": events_from_json(js), "offset": -1, "source": "json"}
    return {"runs": out, "jobs": [j.status() for j in JOBS.values() if os.path.realpath(j.out_dir) == d]}


def results(body: dict) -> dict:
    from hpcqc.analysis.results import compare, compare_cells, load, results_cells

    dirs = [_inside_root(x) for x in body.get("dirs") or []]
    df = load(dirs, body.get("where") or None)
    if df.empty:
        return {"n": 0}
    by = tuple(body.get("by") or ("problem", "method", "pool"))
    cmp, by_used = compare(df, by)
    rh, rr, ra = results_cells(df, body.get("sort"))
    ch, cr, ca = compare_cells(cmp, by_used)
    figs = []
    for d in dirs:
        figs += [_rel(f) for f in sorted(glob.glob(os.path.join(d, "figures", "*.png")))]
        figs += [_rel(f) for f in sorted(glob.glob(os.path.join(d, "*.png")))]
    return {
        "n": len(df),
        "runs": {"headers": rh, "rows": rr, "aligns": ra},
        "compare": {"headers": ch, "rows": cr, "aligns": ca},
        "figures": figs,
    }


def make_figures(body: dict) -> dict:
    from hpcqc.analysis.figures import make_figures as mk

    dirs = [_inside_root(x) for x in body.get("dirs") or []]
    out = os.path.join(dirs[0], "figures") if len(dirs) == 1 else str(paths.RESULTS / "gui_figures")
    return {"figures": [_rel(p) for p in mk(dirs, out_dir=out)]}


# --------------------------------------------------------------------------------------------- HTTP


class Handler(BaseHTTPRequestHandler):
    server_version = "hpcqc-gui"
    sampler = None

    def log_message(self, fmt, *args):  # quiet
        if os.environ.get("HPCQC_GUI_LOG"):
            super().log_message(fmt, *args)

    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(_jsonable(obj)).encode())

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}")

    def _file(self, path):
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return self._send(404, b"not found", "text/plain")
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self._send(200, data, ctype)

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._file(os.path.join(STATIC, "index.html"))
            if u.path.startswith("/static/"):
                p = os.path.realpath(os.path.join(STATIC, unquote(u.path[len("/static/") :])))
                if not p.startswith(os.path.realpath(STATIC)):
                    return self._send(403, b"forbidden", "text/plain")
                return self._file(p)
            if u.path.startswith("/files/"):
                p = _inside_root(unquote(u.path[len("/files/") :]))
                if not (p.startswith(str(paths.RESULTS)) or p.startswith(str(paths.REPORTS))):
                    return self._send(403, b"forbidden", "text/plain")
                return self._file(p)
            if u.path == "/api/catalog":
                return self._json(catalog())
            if u.path == "/api/explain":
                from hpcqc.methods.explain import explain

                return self._json({"text": explain(q["method"], all_params=q.get("all") == "1")})
            if u.path == "/api/system":
                return self._json(self.sampler.snapshot(float(q.get("since") or 0)))
            if u.path == "/api/jobs":
                return self._json([j.status() for j in JOBS.values()])
            if u.path == "/api/experiments":
                return self._json(experiments())
            if u.path == "/api/configs":
                return self._json(config_files())
            if u.path == "/api/config":
                p = _inside_root(q["path"])
                return self._json({"path": _rel(p), "yaml": open(p).read()})
            return self._send(404, b"not found", "text/plain")
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}, 500)

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        try:
            body = self._body()
            if u.path == "/api/yaml":
                return self._json({"yaml": to_yaml(_cfg_from(body))})
            if u.path == "/api/validate":
                return self._json(validate_cfg(_cfg_from(body)))
            if u.path == "/api/run":
                return self._json(start_job(body))
            if u.path == "/api/stop":
                j = JOBS.get(body.get("id"))
                if j:
                    j.stop()
                return self._json({"ok": bool(j)})
            if u.path == "/api/compat":
                return self._json(compat(body["problem"]))
            if u.path == "/api/live":
                return self._json(live(body))
            if u.path == "/api/results":
                return self._json(results(body))
            if u.path == "/api/figures":
                return self._json(make_figures(body))
            return self._send(404, b"not found", "text/plain")
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}, 500)


def serve(host="127.0.0.1", port=8765, open_browser=False):
    from hpcqc.gui.system import SystemSampler

    Handler.sampler = SystemSampler().start()
    threading.Thread(target=catalog, daemon=True).start()  # warm the catalogue while the page loads
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    url = f"http://{host}:{port}/"
    print(f"hpcqc gui: {url}   (Ctrl+C to stop; runs started here keep running)", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()
        Handler.sampler.stop()
