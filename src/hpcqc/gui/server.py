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
import shutil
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


def _finite(v):
    """_jsonable, with NaN / inf as null: they are not JSON, and one of them makes the browser refuse the reply."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _finite(x) for k, x in v.items()}
    return _jsonable(v)


def dumps(obj) -> bytes:
    try:
        return json.dumps(obj, default=str, allow_nan=False).encode()
    except (ValueError, TypeError):  # a NaN / inf, or a key that is not a string
        return json.dumps(_finite(obj)).encode()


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


# What a method is made for, so the GUI can offer the matching problems first ("show all" lifts the filter):
#   vqe     = ground-state energy (molecules, spin models); qaoa = combinatorial (MaxCut, TSP, rings / paths);
#   general = our thesis variants and controls, meant for both.
# Methods with cost_layer True / False are QAOA / VQE type; the rest follow the problems they run on. The published
# ADAPT methods below have cost_layer "auto" (so they also run on MaxCut), but their papers test them on molecules.
_VQE_HOME = {"geo_adapt", "geo_adapt_bfgs", "tetris_adapt", "pruned_adapt", "pect", "vans", "nova_adapt",
             "nova_adapt_newton", "nova_adapt_linesearch", "ha_adapt_placeholder"}
_QAOA_HOME = {"falqon"}  # Magann 2022: MaxCut


def method_task(s) -> str:
    if s.name in _VQE_HOME:
        return "vqe"
    if s.name in _QAOA_HOME:
        return "qaoa"
    cl, a = s.params.get("cost_layer", "auto"), set(s.applies_to)
    if cl is True:
        return "qaoa"
    if cl is False:
        return "vqe"
    if not a & {"molecule", "hubbard", "spin", "qubit"}:
        return "qaoa"
    if not a & {"maxcut", "chain", "tsp", "feasible", "onehot"}:
        return "vqe"
    return "general"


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
                "task": method_task(s),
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


def compat(spec: dict, keep: bool = True) -> dict:
    """Build the problem once (cached) and say which methods apply to it. keep=False drops large problems after use
    (a 10-city TSP holds about 1 GB of tour tables)."""
    from hpcqc.methods.registry import compatible, load_methods
    from hpcqc.problems import make_problem
    from hpcqc.problems.base import problem_traits, resolve_spec
    from hpcqc.problems.molecules import n_qubits

    full = resolve_spec(dict(spec))
    if full["type"] == "molecule" and n_qubits(full.get("name", "H2")) >= 18:
        # 20-qubit molecules take minutes and most of the RAM to build (H10 got this server killed): size only
        t = problem_traits(spec)
        methods = {s.name: dict(zip(("ok", "why"), compatible(s, t))) for s in load_methods().values()}
        return {"problem": {"name": full["name"].lower(), "kind": t.kind, "n": t.n, "d": t.d, "tags": sorted(t.tags)},
                "methods": methods}  # fmt: skip
    key = json.dumps(spec, sort_keys=True)
    with _PLOCK:
        pr = _PROBLEMS.get(key)
    if pr is None:
        pr = make_problem(dict(spec))
        if keep or pr.d <= 2**16:
            with _PLOCK:
                _PROBLEMS[key] = pr
    out = {}
    for s in load_methods().values():
        ok, why = compatible(s, pr)
        out[s.name] = {"ok": ok, "why": why}
    summ = pr.summary()
    keys = ("name", "kind", "n", "d", "E0", "tags", "HF_weight", "E_corr", "qubits_hw")
    info = {k: summ.get(k) for k in keys if k in summ}
    return {"problem": _jsonable(info), "methods": out}


_PRESET_COMPAT = None
_PRESET_LOCK = threading.Lock()


_PRESET_INFO_VERSION = 2  # bump when the preset summary changes (fields, E0, ...)


def preset_compat() -> dict:
    """Every preset built once: its summary and the methods that run on it (for the problem step of the GUI).
    Building all presets takes a few minutes (molecule Hamiltonians, a 10-city TSP), so the result is cached on disk
    under a key of the preset specs and the methods' run conditions; large problems are not kept in memory."""
    if _PRESET_COMPAT is None:
        with _PRESET_LOCK:  # the warm-up thread and the first page ask at the same time: build once
            return _build_preset_compat()
    return _PRESET_COMPAT


def _build_preset_compat() -> dict:
    global _PRESET_COMPAT
    if _PRESET_COMPAT is None:
        import hashlib

        from hpcqc.methods.registry import load_methods
        from hpcqc.problems.molecules import cache_dir
        from hpcqc.problems.presets import PRESETS

        meths = sorted((s.name, sorted(s.applies_to), sorted(s.needs)) for s in load_methods().values())
        sig = hashlib.sha1(json.dumps([_PRESET_INFO_VERSION, PRESETS, meths], sort_keys=True, default=str).encode())
        path = os.path.join(cache_dir(), f"gui_presets_{sig.hexdigest()[:12]}.json")
        if os.path.exists(path):
            with open(path) as f:
                _PRESET_COMPAT = json.load(f)
            return _PRESET_COMPAT
        out, failed = {}, False
        for k in PRESETS:
            try:
                r = compat({"preset": k}, keep=False)
                out[k] = {"info": r["problem"], "ok": sorted(m for m, v in r["methods"].items() if v["ok"]),
                          "why": {m: v["why"] for m, v in r["methods"].items() if not v["ok"]}}
            except Exception as e:  # noqa: BLE001
                out[k] = {"info": {"error": f"{type(e).__name__}: {e}"}, "ok": [], "why": {}}
                failed = True
        _PRESET_COMPAT = out
        if not failed:  # an error may be transient (memory): do not cache it
            with open(path, "w") as f:
                json.dump(out, f)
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
    from hpcqc.experiments.runner import GPU_PARALLEL, estimate_runs, uses_gpu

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
            "uses_gpu": uses_gpu(r, cfg),
        }
        for r in runs
    ]
    return {
        "ok": True,
        "errors": [],
        "runs": rows,
        "gpu_parallel": 1 if cfg["backend"].get("sequential", True) else GPU_PARALLEL,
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
                "H8": "bond fixed near 1.0 Å: at 1.5 Å the built-in SCF does not converge",
                "H2O": "water at the experimental angle 104.5°; the bond is the O–H length",
                "N2_cas": "active space: 6 electrons in 6 orbitals (the triple bond); stay near 1.1 Å",
                }.get(name, "")  # fmt: skip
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
        elif shutil.which("setsid") is None:  # macOS has no setsid command: the same wrapper in its own session
            subprocess.Popen([sys.executable, "-m", "hpcqc.gui.jobwrap", self.base, *argv], cwd=str(paths.ROOT),
                             env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)  # fmt: skip
        else:
            subprocess.Popen(["setsid", "--fork", "sh", "-c", _WRAP, self.base, *argv], cwd=str(paths.ROOT),
                             env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL).wait()  # fmt: skip
        for _ in range(400):  # the sh wrapper writes its pid at once, the Python one after its start-up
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
    from hpcqc.experiments.runner import default_jobs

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
    argv = [sys.executable, "-m", "hpcqc.cli", "run", cfg_path, "--jobs", str(int(body.get("jobs") or default_jobs()))]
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


_SKIP_DIRS = ("traces", "figures", "__pycache__", "live", "_deleted")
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


_EXP: dict = {"t": 0.0, "rows": None, "busy": False}
EXP_MAX_AGE_S = 3.0


def _scan_experiments() -> dict:
    """{folder: entry} for every result folder. Cached per folder (see _scan_dir): one stat per folder, not one per
    run file; still about 1.5 s for 240 folders on the Windows drive."""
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
        _EXP.update(t=time.monotonic(), rows=out)
    return out


def _refresh_experiments():
    try:
        _scan_experiments()
    finally:
        _EXP["busy"] = False


def experiments(cached: bool = False) -> list[dict]:
    """Result directories (any folder under results/ holding run JSONs or live event files), newest first, from a new
    scan. cached=True (the page's periodic refresh) returns the last scan at once and renews it in the background when
    it is older than EXP_MAX_AGE_S."""
    out = _EXP["rows"]
    if out is None or not cached:
        out = _scan_experiments()
    elif time.monotonic() - _EXP["t"] > EXP_MAX_AGE_S and not _EXP["busy"]:
        _EXP["busy"] = True
        threading.Thread(target=_refresh_experiments, daemon=True).start()
    running = {os.path.realpath(j.out_dir) for j in JOBS.values() if j.alive()}
    rows = [{"dir": _rel(d), **v, "running": os.path.realpath(d) in running} for d, v in out.items()]
    return sorted(rows, key=lambda r: -r["mtime"])


def _first_line_sig(path: str) -> str:
    """Identity of one launch of a run: the first 120 bytes of its live file (start event: time, pid); '' while the
    file is still empty."""
    with open(path, "rb") as f:
        head = f.read(120)
    return head.decode("utf-8", "replace") if b"\n" in head or len(head) == 120 else ""


LIVE_CHUNK_S = 2.0  # a large folder is answered in pieces of about this long ("more" = runs still to come)
LIVE_BATCH = 64  # files read side by side; the time is checked between batches
_IO = None  # threads that read run files: on the Windows drive 8 readers are about 4x faster than one
_SLIM_SAVED: dict[str, float] = {}


def _first_read(path: str, kind: str):
    """A run file read for the first time: (signature, events, bytes used) of a live file, events of a run JSON."""
    from hpcqc.experiments.live import parse_events
    from hpcqc.gui import overview as ov

    if kind == "json":
        return ov.load_json_events(path)
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    head = data[:120]
    sig = head.decode("utf-8", "replace") if b"\n" in head or len(head) == 120 else ""  # = _first_line_sig
    return (sig, *parse_events(data))


def live(body: dict) -> dict:
    """New events of every run in a result directory since the offsets the page already has. With slim: true (the
    page), finished runs come as light overviews (gui/overview.py) and a large folder arrives in pieces: "more" says
    how many runs are still missing, the page asks again at once."""
    from concurrent.futures import ThreadPoolExecutor

    from hpcqc.experiments.live import read_events
    from hpcqc.gui import overview as ov

    global _IO
    _IO = _IO or ThreadPoolExecutor(8, thread_name_prefix="hpcqc-read")
    d = _inside_root(body["dir"])
    offsets = body.get("offsets") or {}
    sigs = body.get("sigs") or {}
    want_slim = bool(body.get("slim"))
    store = ov.folder(d)
    out, have_live, todo = {}, set(), []
    t0 = time.monotonic()
    ldir = os.path.join(d, "live")
    for name, (mt, size) in ov.listing(ldir, ".jsonl", pool=_IO).items():
        rid = name[: -len(".jsonl")]
        have_live.add(rid)
        off = int(offsets.get(rid, 0))
        if off < 0:
            continue
        hit = store.get(name)
        if hit and (hit[0], hit[1]) != (mt, size):
            hit = None
        if hit and rid in offsets and off == size and sigs.get(rid, hit[2]) == hit[2]:
            continue  # finished, unchanged, and the page has it: no need to open the file
        if want_slim and rid not in offsets and hit and hit[3]:
            out[rid] = {"events": hit[3], "offset": size, "source": "live", "reset": False, "sig": hit[2], "slim": True}
            continue
        if want_slim and off == 0:
            todo.append((ldir, name, rid, mt, size, "live"))  # read below, several files at once
            continue
        f = os.path.join(ldir, name)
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
    for name, (mt, size) in ov.listing(d, ".json", skip=have_live | offsets.keys(), pool=_IO).items():
        rid = name[: -len(".json")]
        if name in _NOT_RUNS:
            continue
        hit = store.get(name)
        if hit and (hit[0], hit[1]) == (mt, size) and (want_slim or hit[3] is None):
            if hit[3] is not None:
                out[rid] = {"events": hit[3], "offset": -1, "source": "json", "slim": True}
            continue
        todo.append((d, name, rid, mt, size, "json"))
    done = 0
    if todo:
        while done < len(todo) and not (done and time.monotonic() - t0 > LIVE_CHUNK_S):
            batch = todo[done : done + LIVE_BATCH]
            done += len(batch)
            got = _IO.map(lambda t: _first_read(os.path.join(t[0], t[1]), t[5]), batch)
            for (_, name, rid, mt, size, kind), res in zip(batch, got):
                if kind == "live":
                    if res is None:
                        continue
                    sig, ev, used = res
                    light = ov.slim(ev)
                    if light and used == size:  # finished: keep the overview
                        store[name] = (mt, size, sig, light)
                        out[rid] = {"events": light, "offset": used, "source": "live", "reset": False, "sig": sig,
                                    "slim": True}  # fmt: skip
                    else:
                        out[rid] = {"events": ev, "offset": used, "source": "live", "reset": False, "sig": sig}
                    continue
                if not want_slim and res is not None:
                    out[rid] = {"events": res, "offset": -1, "source": "json"}
                    continue
                light = None if res is None else (ov.slim(res) or res)
                store[name] = (mt, size, "", light)  # None: not a run file, do not parse it again at every poll
                if light is not None:
                    out[rid] = {"events": light, "offset": -1, "source": "json", "slim": True}
    more = len(todo) - done
    # keep the overviews on disk: at the end, and every 15 s on the way (a page closed half-way keeps what it read)
    if done and (not more or time.monotonic() - _SLIM_SAVED.get(d, 0) > 15):
        ov.save(d)
        _SLIM_SAVED[d] = time.monotonic()
    # server clock: the page measures "time in phase" against it (WSL and Windows clocks drift)
    return {"runs": out, "jobs": [j.status() for j in JOBS.values() if os.path.realpath(j.out_dir) == d],
            "more": more, "now": time.time()}


def live_run(body: dict) -> dict:
    """The full events of one run (candidates, narration, pictures): the page asks when a run is selected."""
    from hpcqc.gui import overview as ov

    r = ov.full_events(_inside_root(body["dir"]), str(body.get("run") or ""))
    return r if r is not None else {"error": "this run is no longer in the folder"}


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


def explore(body: dict) -> dict | bytes:
    from hpcqc.analysis.explore import explore_data, explore_json

    dirs = [_inside_root(x) for x in body.get("dirs") or []]
    if not dirs:
        return {"error": "tick at least one result folder"}
    if body.get("packed") and not body.get("where"):
        return explore_json(dirs)
    return explore_data(dirs, body.get("where") or None)


def delete_experiment(body: dict) -> dict:
    """Move a result folder to results/_deleted/<name>-<time> (not erased: restore by moving it back, empty the
    folder by hand). Only folders inside results/, never one a running job writes to."""
    import shutil

    d = _inside_root(body["dir"])
    res = os.path.realpath(str(paths.RESULTS))
    if not d.startswith(res + os.sep) or os.path.basename(os.path.dirname(d)) == "_deleted":
        raise PermissionError("only result folders under results/ can be deleted")
    running = {os.path.realpath(j.out_dir) for j in JOBS.values() if j.alive()}
    if any(r == d or r.startswith(d + os.sep) for r in running):
        raise PermissionError("a run is still writing to this folder: stop it first")
    trash = os.path.join(res, "_deleted")
    os.makedirs(trash, exist_ok=True)
    rel = os.path.relpath(d, res).replace(os.sep, "__")
    dest = os.path.join(trash, f"{rel}-{time.strftime('%Y%m%d-%H%M%S')}")
    shutil.move(d, dest)
    with _DIR_LOCK:
        for k in [k for k in _DIR_CACHE if k == d or k.startswith(d + os.sep)]:
            _DIR_CACHE.pop(k, None)
        _DIR_CACHE.pop(os.path.dirname(d), None)
    return {"ok": True, "moved_to": _rel(dest)}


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
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the page was closed or reloaded before the reply: nobody to answer

    def _json(self, obj, code=200):
        self._send(code, obj if isinstance(obj, bytes) else dumps(obj))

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
                return self._json(experiments(cached=q.get("cached") == "1"))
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
            if u.path == "/api/live_run":
                return self._json(live_run(body))
            if u.path == "/api/results":
                return self._json(results(body))
            if u.path == "/api/figures":
                return self._json(make_figures(body))
            if u.path == "/api/explore":
                return self._json(explore(body))
            if u.path == "/api/delete_experiment":
                return self._json(delete_experiment(body))
            return self._send(404, b"not found", "text/plain")
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}, 500)


def serve(host="127.0.0.1", port=8765, open_browser=False):
    from hpcqc.gui.system import SystemSampler

    Handler.sampler = SystemSampler().start()
    attach_running()
    warm = lambda: (_scan_experiments(), catalog(), preset_compat())  # noqa: E731 - while the page loads
    threading.Thread(target=warm, daemon=True).start()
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
