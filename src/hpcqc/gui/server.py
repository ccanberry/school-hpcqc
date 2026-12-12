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
import math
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


_PRESET_COMPAT = None


def preset_compat() -> dict:
    """Every preset built once: its summary and the methods that run on it (for the problem step of the GUI)."""
    global _PRESET_COMPAT
    if _PRESET_COMPAT is None:
        from hpcqc.problems.presets import PRESETS

        out = {}
        for k in PRESETS:
            try:
                r = compat({"preset": k})
                out[k] = {"info": r["problem"], "ok": sorted(m for m, v in r["methods"].items() if v["ok"]),
                          "why": {m: v["why"] for m, v in r["methods"].items() if not v["ok"]}}
            except Exception as e:  # noqa: BLE001
                out[k] = {"info": {"error": f"{type(e).__name__}: {e}"}, "ok": [], "why": {}}
        _PRESET_COMPAT = out
    return _PRESET_COMPAT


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
    det = _estimate_detail(runs, cfg)
    rows = [
        {
            "run_id": r["run_id"],
            "method": r["method"]["name"],
            "params": _jsonable(r["method"]["params"]),
            "problem": r["problem"].get("name") or r["problem"].get("preset") or r["problem"].get("type"),
            "optimizer": r["optimizer"]["name"],
            "est_s": est.get(r["run_id"]),
            **det.get(r["run_id"], {}),
        }
        for r in runs
    ]
    return {
        "ok": True,
        "errors": [],
        "runs": rows,
        "skipped": [str(s) for s in skipped],
        "est_total_s": sum(v for v in est.values() if v),
        "est_total_nodla_s": sum(d.get("t_nodla") or 0 for d in det.values()),
        "est_total_dla_s": sum(d.get("t_dla") or 0 for d in det.values()),
        "out_dir": _rel(output_dir(cfg)),
    }


def instance(spec: dict) -> dict:
    """The builder's "Create": build the exact instance the harness will run from `spec` and return its picture
    data and its classical optimum (the max cut / the shortest tour, found by enumeration)."""
    import numpy as np

    from hpcqc.experiments.views import problem_view
    from hpcqc.problems.base import make_problem

    spec = dict(spec)
    if spec.get("type") == "maxcut":
        n = int(spec.get("n", 6))
        if not 2 <= n <= 24:
            raise ValueError("MaxCut: 2 to 24 nodes")
        from hpcqc.problems.maxcut import cut_values

        pr = make_problem(spec)
        edges, w = pr.meta["edges"], pr.meta["weights"]
        z = int(np.argmax(cut_values(n, edges, w)))
        side = [(z >> (n - 1 - q)) & 1 for q in range(n)]
        if side[0]:
            side = [1 - b for b in side]  # node 0 always on side 0 (the cut is the same)
        return {"kind": "graph", "name": pr.name, "qubits": n, "view": problem_view(pr), "side": side,
                "cut": [i for i, (a, b) in enumerate(edges) if side[a] != side[b]],
                "C_max": pr.meta["C_max"], "W": pr.meta["W"]}  # fmt: skip
    if spec.get("type") == "tsp":
        n = int(spec.get("cities", 5))
        enc = spec.get("encoding", "feasible")
        if not 3 <= n <= (10 if enc == "feasible" else 6):
            raise ValueError("TSP: 3 to 10 cities (feasible tours), 3 to 6 (one-hot, (n-1)^2 qubits simulated)")
        pr = make_problem(spec)
        view = problem_view(pr)
        if not view.get("opt_tour"):  # one-hot encodings: the tour from the same instance in tour form
            view["opt_tour"] = problem_view(make_problem({**spec, "encoding": "feasible"})).get("opt_tour")
        q = (n - 1) ** 2
        return {"kind": "tsp", "name": pr.name, "qubits": q + 1 if enc == "feasible" else q, "view": view,
                "L_opt": pr.meta.get("L_opt"), "F": math.factorial(n - 1)}  # fmt: skip
    raise ValueError(f"no builder for problem type {spec.get('type')!r}")


def tsp_coords(n, seed):
    """The cities the harness draws for a random TSP of n cities (uniform in the unit square, numpy seed): the
    builder's "random" uses them, so 5 cities with seed 9101 is exactly preset tsp5f."""
    from hpcqc.problems.tsp import coords_distances

    xy, _ = coords_distances(max(3, min(10, int(n))), int(seed))
    return {"coords": [[round(float(a), 6), round(float(b), 6)] for a, b in xy]}


def _estimate_detail(runs, cfg) -> dict:
    """Per run: worst-case time (to the step limit, no early stop) without and with the exact-DLA logging, the
    recommended device and why, memory, and whether it fits the laptop. Laptop basis (`hpcqc estimate`)."""
    from hpcqc.experiments.estimate import estimate

    cap = cfg["diagnostics"]["dla"].get("time_cap_s", 30)
    asked = cfg["backend"].get("device", "auto")
    out = {}
    for r in runs:
        try:
            e0 = estimate(r["method"]["name"], r["problem"], r["method"]["params"], False, cap)
            e1 = estimate(r["method"]["name"], r["problem"], r["method"]["params"], True, cap)
        except Exception:  # noqa: BLE001 - no estimate never blocks a run
            continue
        q, d = e0.get("qubits"), e0.get("d")
        hw = None
        if e0.get("lane") == "tsp_feasible" and d:
            nc = 2
            while math.factorial(nc - 1) < d:
                nc += 1
            hw = (nc - 1) ** 2 + 1  # the circuit on a quantum computer: one-hot register + 1 ancilla
            if d >= 2**15:  # measured: 9 cities 1.7x, 10 cities 2.2x faster on the RTX 4070; 8 cities slower
                rec, why = "gpu", f"{d} tour amplitudes (like {math.log2(d):.1f} qubits): the GPU is faster from 2^15"
            else:
                rec, why = "cpu", f"{d} tour amplitudes: small, the CPU is faster"
        elif e0.get("lane") == "tsp_feasible" or q is None:
            rec, why = "cpu", f"state of {d} tours: small, the CPU is faster" if d else "small state: the CPU is faster"
        elif e0.get("gpu"):
            rec, why = "gpu", f"{q} qubits (2^{q} amplitudes): the GPU is 2-20x faster from 15 qubits up"
        else:
            rec, why = "cpu", f"{q} qubits: below 15 qubits GPU kernel-launch overhead makes it slower than the CPU"
        dla_hi = (e1.get("dla_range_s") or (None, None))[1]
        out[r["run_id"]] = {
            "t_nodla": e0.get("rtx_s"),
            "t_dla": dla_hi if dla_hi is not None else e1.get("rtx_s"),
            "rounds": e0.get("rounds"),
            "qubits": q,
            "qubits_hw": hw,
            "dim": d,
            "device_rec": rec,
            "device_why": why,
            "device_asked": asked,
            "mem_gb": e0.get("mem_gb"),
            "fits": e0.get("fits_rtx"),
            "est_label": "≥" if e0.get("lower_bound") else ("≫" if e0.get("beyond") else "≈"),
            "est_notes": e0.get("notes", [])[:3],
            "dla_note": e1.get("dla_basis"),
        }
    return out


def molecules() -> list[dict]:
    """The molecules the problem builder offers: atoms, default bond, qubits and electrons (STO-3G, Jordan-Wigner)."""
    from hpcqc.problems.molecules import GEOM

    Z = {"H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9}
    out = []
    for name, (sym, _xyz, bond, ae, ao) in GEOM.items():
        orbitals = ao if ao else sum(1 if a in ("H", "He") else 5 for a in sym)
        electrons = ae if ae else sum(Z.get(a, 0) for a in sym)
        note = {"LiH": "active space: 2 electrons in 5 orbitals", "LiH_full": "all orbitals active",
                "H8": "bond fixed near 1.0 Å: at 1.5 Å the built-in SCF does not converge"}.get(name, "")  # fmt: skip
        out.append({"name": name, "atoms": list(sym), "bond": bond, "qubits": 2 * orbitals, "electrons": electrons,
                    "note": note})  # fmt: skip
    return sorted(out, key=lambda m: (m["qubits"], m["name"]))


def method_info(name: str) -> dict:
    """Everything the right-click panel shows: summary, paper, how it works, parameters, code."""
    from hpcqc.gui.papers import paper_for
    from hpcqc.methods.explain import parameters, related, rule_text
    from hpcqc.methods.registry import FAMILY_NAMES, get

    s = get(name)
    shown, hidden = parameters(s)
    paper = paper_for(s.reference)
    demo = s.demo or ()
    cls = s.factory
    return {
        "name": s.name,
        "doc": s.doc,
        "family": s.family,
        "family_name": FAMILY_NAMES.get(s.family, ""),
        "reference": s.reference,
        "code_source": s.code_source,
        "applies": sorted(s.applies_to),
        "needs": sorted(s.needs),
        "variant": s.is_variant,
        "demo": {"problem": demo[0] if demo else None, "look_for": demo[2] if len(demo) > 2 else ""},
        "how": [{"h": h, "text": t} for h, t in rule_text(s)],
        "params": [{"name": k, "value": _jsonable(v), "own": own} for k, v, own in shown],
        "params_hidden": hidden,
        "related": [{"name": r.name, "doc": r.doc} for r in related(s)][:8],
        "code": {"class": f"{cls.__module__}.{cls.__qualname__}", "file": _rel(inspect.getsourcefile(cls) or "")},
        "paper": {**paper, "pdf_url": f"/api/paper?method={name}" if paper.get("pdf") else None,
                  "arxiv_url": f"https://arxiv.org/abs/{paper['arxiv']}" if paper.get("arxiv") else None,
                  "search_url": "https://scholar.google.com/scholar?q=" + s.reference.replace(" ", "+")},
    }


def config_files() -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(paths.CONFIGS / "**" / "*.yaml"), recursive=True)):
        out.append({"path": _rel(f), "mtime": os.path.getmtime(f)})
    return out


# --------------------------------------------------------------------------------------------- jobs


# The run is started DETACHED (setsid --fork): a small sh wrapper becomes its own session leader, is re-parented to
# init, and records its pid and exit code next to the log. So a GUI server restart (or a crash of the server) does not
# take the run with it, and a restarted server re-attaches to every run still alive (attach_running).
_WRAP = 'echo $$ > "$0.pid"; "$@" >> "$0.log" 2>&1; echo $? > "$0.rc"'


class Job:
    def __init__(self, jid, name, cfg_path, out_dir, argv=None, started=None):
        self.id, self.name, self.cfg_path, self.out_dir = jid, name, cfg_path, out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.base = os.path.join(out_dir, "gui_job")
        self.log = self.base + ".log"
        self.started = started or time.time()
        self.ended = None
        self.pid = None
        if argv is None:  # re-attach (server restart)
            self.pid = self._read_int(".pid")
            return
        for ext in (".pid", ".rc"):
            if os.path.exists(self.base + ext):
                os.replace(self.base + ext, self.base + ext + ".old")
        with open(self.log, "w", encoding="utf-8") as f:
            f.write("$ " + " ".join(argv[2:]) + "\n")
        with open(self.base + ".json", "w", encoding="utf-8") as f:
            json.dump({"id": jid, "name": name, "config": cfg_path, "dir": out_dir, "started": self.started}, f)
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}  # UTF-8 logs/console on Windows too
        if os.name == "nt":  # Windows: a detached Python wrapper does what the sh line does on Linux
            flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
            subprocess.Popen([sys.executable, "-m", "hpcqc.gui.jobwrap", self.base, *argv], cwd=str(paths.ROOT),
                             env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=flags, close_fds=True)  # fmt: skip
        else:
            subprocess.Popen(["setsid", "--fork", "sh", "-c", _WRAP, self.base, *argv], cwd=str(paths.ROOT),
                             env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL).wait()  # fmt: skip
        for _ in range(50):  # the wrapper writes its pid at once
            self.pid = self._read_int(".pid")
            if self.pid:
                break
            time.sleep(0.05)

    def _read_int(self, ext):
        try:
            with open(self.base + ext, encoding="utf-8") as f:
                return int(f.read().strip())
        except (OSError, ValueError):
            return None

    def alive(self) -> bool:
        if not self.pid or self._read_int(".rc") is not None:
            return False
        import psutil

        try:  # the pid must still be our wrapper (pids are reused): its command line names the gui_job files
            return any("gui_job" in a for a in psutil.Process(self.pid).cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            return False

    def status(self):
        rc = self._read_int(".rc")
        run = self.alive()
        if not run and self.ended is None:
            self.ended = time.time()
        state = "running" if run else ("done" if rc == 0 else ("failed" if rc not in (None, 143, 130) else "stopped"))
        return {
            "id": self.id,
            "name": self.name,
            "config": _rel(self.cfg_path),
            "dir": _rel(self.out_dir),
            "pid": self.pid,
            "state": state,
            "returncode": rc,
            "started": self.started,
            "elapsed_s": round((self.ended or time.time()) - self.started, 1),
            "log_tail": _tail(self.log, 30),
        }

    def stop(self):
        if not self.alive():
            return
        if os.name == "nt":  # the wrapper, the run and every worker it started
            subprocess.run(["taskkill", "/PID", str(self.pid), "/T", "/F"], capture_output=True)
            return
        try:
            os.killpg(self.pid, signal.SIGTERM)  # the wrapper leads its own process group: run + workers
        except ProcessLookupError:
            pass


def attach_running():
    """After a server (re)start: re-attach to every GUI-started run that is still alive."""
    for meta in glob.glob(str(paths.RESULTS / "**" / "gui_job.json"), recursive=True):
        try:
            with open(meta, encoding="utf-8") as f:
                m = json.load(f)
            j = Job(m["id"], m["name"], m["config"], m["dir"], started=m.get("started"))
            if j.alive():
                JOBS[j.id] = j
        except Exception:  # noqa: BLE001
            continue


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
    with open(cfg_path, "w", encoding="utf-8") as f:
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


_SKIP_DIRS = ("traces", "figures", "__pycache__", "live")
_NOT_RUNS = ("status.json", "walls.json", "gui_job.json")
_DIR_CACHE: dict = {}  # path -> (mtime of the folder, mtime of its live/ folder, entry, subfolders)
_DIR_LOCK = threading.Lock()


def _scan_dir(d: str):
    """(entry or None, subfolders) of one result folder; re-listed only when the folder (or its live/) changed.
    Folder mtimes change whenever a file is created, replaced or removed in them, which is how runs write."""
    try:
        m = os.stat(d).st_mtime
    except OSError:
        return None, []
    live = os.path.join(d, "live")
    try:
        ml = os.stat(live).st_mtime
    except OSError:
        ml = None
    hit = _DIR_CACHE.get(d)
    if hit and hit[0] == m and hit[1] == ml:
        return hit[2], hit[3]
    runs, subs = 0, []
    try:
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".json") and e.name not in _NOT_RUNS:
                    runs += 1
                elif e.name not in _SKIP_DIRS and e.is_dir(follow_symlinks=False):
                    subs.append(e.path)
    except OSError:
        pass
    nlive = 0
    if ml is not None:
        try:
            nlive = sum(1 for f in os.listdir(live) if f.endswith(".jsonl"))
        except OSError:
            pass
    entry = {"runs": runs, "live": nlive, "mtime": max(m, ml or 0)} if (runs or nlive) else None
    _DIR_CACHE[d] = (m, ml, entry, subs)
    return entry, subs


def experiments() -> list[dict]:
    """Result directories (any folder under results/ holding run JSONs or live event files), newest first.
    Cached per folder (see _scan_dir): a refresh costs one stat per folder, not one per run file."""
    out = {}
    with _DIR_LOCK:
        todo = [(str(paths.RESULTS), 0)]
        while todo:
            d, depth = todo.pop()
            entry, subs = _scan_dir(d)
            if entry is not None and depth > 0:
                out[d] = entry
            if depth < 3:
                todo.extend((x, depth + 1) for x in subs)
    running = {os.path.realpath(j.out_dir) for j in JOBS.values() if j.alive()}
    rows = [{"dir": _rel(d), **v, "running": os.path.realpath(d) in running} for d, v in out.items()]
    return sorted(rows, key=lambda r: -r["mtime"])


def _first_line_sig(path: str) -> str:
    """Identity of one launch of a run: the first 120 bytes of its live file (start event: time, pid); '' while the
    file is still empty."""
    with open(path, "rb") as f:
        head = f.read(120)
    return head.decode("utf-8", "replace") if b"\n" in head or len(head) == 120 else ""


def live(body: dict) -> dict:
    """New events of every run in a result directory since the offsets the page already has."""
    from hpcqc.experiments.live import events_from_json, read_events

    d = _inside_root(body["dir"])
    offsets = body.get("offsets") or {}
    sigs = body.get("sigs") or {}
    out = {}
    have_live = set()
    for f in sorted(glob.glob(os.path.join(d, "live", "*.jsonl"))):
        rid = os.path.basename(f)[: -len(".jsonl")]
        have_live.add(rid)
        off = int(offsets.get(rid, 0))
        if off < 0:
            continue
        # A rerun truncates and rewrites the file. Its first line (the start event, with time and pid) identifies
        # one launch: if it differs from what the page has, or the offset is past the end, read again from 0.
        try:
            sig = _first_line_sig(f)
            reset = off > 0 and (off > os.path.getsize(f) or (rid in sigs and sigs[rid] != sig))
        except OSError:
            continue
        if reset:
            off = 0
        ev, new = read_events(f, off)
        if ev or reset or rid not in offsets:
            out[rid] = {"events": ev, "offset": new, "source": "live", "reset": reset, "sig": sig}
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        rid = os.path.basename(f)[: -len(".json")]
        if rid in have_live or rid in offsets or os.path.basename(f) in ("status.json", "walls.json"):
            continue
        try:
            js = json.load(open(f, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(js, dict) and "steps" in js and "method" in js:
            out[js.get("run_id", rid)] = {"events": events_from_json(js), "offset": -1, "source": "json"}
    # server clock: the page measures "time in phase" against it (WSL and Windows clocks drift)
    return {"runs": out, "jobs": [j.status() for j in JOBS.values() if os.path.realpath(j.out_dir) == d],
            "now": time.time()}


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
            if u.path == "/api/presets":
                return self._json(preset_compat())
            if u.path == "/api/molecules":
                return self._json(molecules())
            if u.path == "/api/tsp_coords":  # the cities the harness draws for (n, seed): the builder's "random"
                return self._json(tsp_coords(q.get("n", 5), q.get("seed", 9100)))
            if u.path == "/api/method_info":
                return self._json(method_info(q["method"]))
            if u.path == "/api/paper":  # the local PDF of a method's paper (only files found by gui/papers.py)
                from hpcqc.gui.papers import PAPERS, paper_for
                from hpcqc.methods.registry import get

                pdf = paper_for(get(q["method"]).reference).get("pdf")
                if not pdf:
                    return self._json({"error": "no local PDF"}, 404)
                return self._file(os.path.join(PAPERS, pdf))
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
                return self._json({"path": _rel(p), "yaml": open(p, encoding="utf-8").read()})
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
            if u.path == "/api/instance":
                return self._json(instance(body["problem"]))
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
    attach_running()
    threading.Thread(target=lambda: (catalog(), preset_compat()), daemon=True).start()  # warm while the page loads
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
