"""`hpcqc gui`: a local web page to configure experiments, start them, watch them live and compare results.

Everything goes through the same code as the command line:
- the forms are filled from the method catalogue, the problem presets and the config schema;
- "Validate" is `hpcqc validate` (same errors, same run list, same time estimates);
- "Run" writes the config to configs/gui/<name>.yaml (or to the configs/ folder of the numbered experiment that is
  chosen in step 4) and starts `hpcqc run` on it as a separate process, so a run started here can be repeated from a
  terminal with the same file;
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
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import yaml

from hpcqc import paths

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
GUI_CONFIGS = paths.CONFIGS / "gui"
PRESET_INFO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preset_info.json")


def installation() -> str:
    """A random name for this installation. The browser keeps the settings of the page as long as it is the same."""
    f = paths.CACHE / "installation"
    try:
        return f.read_text(encoding="utf-8")
    except OSError:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(os.urandom(8).hex(), encoding="utf-8")
        return f.read_text(encoding="utf-8")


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
    """Absolute path of p (relative paths from the project root); refuses anything outside the project and the
    experiments folder."""
    full = os.path.realpath(paths.locate(p))
    root = os.path.realpath(paths.ROOT)
    if full != root and not full.startswith(root + os.sep) and not paths.in_experiments(full):
        raise PermissionError(f"{p} is outside the project")
    return full


_rel = paths.relative


def _own(d: str) -> str:
    """Refuses to change files in the experiments folder: that is done in the file browser."""
    if paths.in_experiments(d):
        raise PermissionError(f"{_rel(d)} is in the experiments folder, which this page only shows and runs: "
                              "delete or rename it in your file browser")  # fmt: skip
    return d


def _result_root(d: str) -> str | None:
    """The results/ folder that `d` lies in (results/ itself or the one of a numbered experiment), else None."""
    d = os.path.realpath(d)
    for r in paths.result_roots():
        r = os.path.realpath(str(r))
        if d == r or d.startswith(r + os.sep):
            return r
    return None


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


def _pool_facts(pr) -> dict:
    """What two thesis experiments can do with each pool.
    filter: some | all | none = how many operators share the problem's symmetry (None: no symmetry known);
    escape: the pools with operators that have a closed-form energy drop."""
    from hpcqc.core.policy import Candidate
    from hpcqc.methods.grow.rules.select import symmetry_filter

    known = pr.kind in ("feasible", "molecule") or bool(pr.tags & {"maxcut", "chain"})
    keep, escape = {}, []
    for name in pr.pools:
        gens = pr.pool(name)
        if any(g.involutory or (g.kind == "pauli" and len(g.terms) == 1) for g in gens):
            escape.append(name)
        if known:
            n = len(symmetry_filter([Candidate(g.name, [g]) for g in gens], pr, "auto"))
            keep[name] = "none" if n == 0 else "all" if n == len(gens) else "some"
    return {"filter": keep if known else None, "escape": escape}


def catalog() -> dict:
    """Methods (with every parameter and its default), problem presets and types, optimizers, config defaults."""
    global _CATALOG
    if _CATALOG is not None:
        return _CATALOG
    from hpcqc.experiments.config import DEFAULT_CFG, OPTIMIZER_KEYS, OPTIMIZERS, SEEDS
    from hpcqc.methods import hyper
    from hpcqc.methods.registry import FAMILY_NAMES, PLUGINS, load_methods
    from hpcqc.problems.base import load_problem_types, make_problem
    from hpcqc.problems.presets import PRESETS

    methods, reg = [], load_methods()
    own = {m for names in PLUGINS.values() for m in names}
    for s in sorted(reg.values(), key=lambda s: (s.family, s.is_variant, s.name)):
        params = [{**r, "default": _jsonable(s.params[r["name"]])} for r in hyper.describe(s)]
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
                "plugin": s.name in own,
                "task": method_task(s),
                "demo_problem": demo[0] if demo else None,
                "look_for": demo[2] if len(demo) > 2 else "",
                "params": params,
                "not_for": hyper.not_for(s),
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
    pools = {}  # problem type -> the pools it has (the smallest preset of each type builds in milliseconds)
    small = {"molecule": "h2", "maxcut": "maxcut6", "tsp": "tsp4f", "onehot": "tsp4xy", "ring": "ring6",
             "path": "path6", "tfim": "tfim4", "heisenberg": "heis6", "hubbard": "hubbard2x2"}  # fmt: skip
    for kind, preset in small.items():
        pr = make_problem({"preset": preset})
        pools[kind] = {"default": pr.default_pool, "all": sorted(pr.pools), **_pool_facts(pr)}
    presets = [{**_jsonable(v), "preset": k} for k, v in PRESETS.items()]  # `name` inside is the label
    _CATALOG = {
        "methods": methods,
        "families": {str(k): v for k, v in FAMILY_NAMES.items()},
        "presets": presets,
        "problem_types": types,
        "param_groups": {k: {"title": t, "text": x} for k, (t, x) in hyper.GROUPS.items()},
        "pools": pools,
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


_PRESET_INFO_VERSION = 3  # bump when the preset summary changes (fields, E0, ...)


def preset_compat() -> dict:
    """Every preset built once: its summary and the methods that run on it (for the problem step of the GUI).
    Building all presets takes a few minutes (molecule Hamiltonians, a 10-city TSP), so the summaries are cached on disk
    under a key of the preset specs; large problems are not kept in memory. Which methods run on them follows from the
    summary, so a new method costs no time."""
    if _PRESET_COMPAT is None:
        with _PRESET_LOCK:  # the warm-up thread and the first page ask at the same time: build once
            return _build_preset_compat()
    return _PRESET_COMPAT


def _build_preset_compat() -> dict:
    global _PRESET_COMPAT
    if _PRESET_COMPAT is None:
        import hashlib
        from types import SimpleNamespace

        from hpcqc.methods.registry import compatible, load_methods
        from hpcqc.problems.molecules import cache_dir
        from hpcqc.problems.presets import PRESETS

        sig = hashlib.sha1(json.dumps([_PRESET_INFO_VERSION, PRESETS], sort_keys=True, default=str).encode())
        path = os.path.join(cache_dir(), f"gui_preset_info_{sig.hexdigest()[:12]}.json")
        with open(PRESET_INFO, encoding="utf-8") as f:
            ready = json.load(f)  # comes with the program, so that a new installation does not calculate for minutes
        if ready["sig"] == sig.hexdigest():
            infos = ready["info"]
        elif os.path.exists(path):
            with open(path) as f:
                infos = json.load(f)
        else:
            infos, failed = {}, False
            for k in PRESETS:
                try:
                    infos[k] = compat({"preset": k}, keep=False)["problem"]
                except Exception as e:  # noqa: BLE001
                    infos[k], failed = {"error": f"{type(e).__name__}: {e}"}, True
            if not failed:  # an error may be transient (memory): do not cache it
                with open(path, "w") as f:
                    json.dump(infos, f)
        out = {}
        for k, info in infos.items():
            if "error" in info:
                out[k] = {"info": info, "ok": [], "why": {}}
                continue
            t = SimpleNamespace(kind=info["kind"], tags=set(info["tags"]))
            r = {s.name: compatible(s, t) for s in load_methods().values()}
            out[k] = {"info": info, "ok": sorted(m for m, v in r.items() if v[0]),
                      "why": {m: v[1] for m, v in r.items() if not v[0]}}
        _PRESET_COMPAT = out
    return _PRESET_COMPAT


# --------------------------------------------------------------------------------------------- configs


def _cfg_from(body: dict) -> dict:
    if "yaml" in body and body["yaml"] is not None:
        from hpcqc.experiments.config import read_yaml

        cfg = read_yaml(body["yaml"]) or {}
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
        "skipped": [f"{m} on {p}: {why}" for p, m, why in skipped],
        "est_total_s": sum(v for v in est.values() if v),
        "est_total_nodla_s": sum(d.get("t_nodla") or 0 for d in det.values()),
        "est_total_dla_s": sum(d.get("t_dla") or 0 for d in det.values()),
        "out_dir": _rel(output_dir(cfg)),
        "warnings": _adapter_warnings(rows),
    }


def _adapter_warnings(rows: list[dict]) -> list[str]:
    """Family 4 runs need the official code installed (adapters/<name>/setup.sh); without it the run fails."""
    from hpcqc.methods.registry import get, make_policy

    out = []
    for name in sorted({r["method"] for r in rows}):
        try:
            pol = make_policy(name) if get(name).family == 4 else None
        except Exception:  # noqa: BLE001 - a warning must never block the page
            pol = None
        if pol is not None and hasattr(pol, "is_set_up") and not pol.is_set_up():
            out.append(f"{name} is not set up on this computer, so its runs will fail. "
                       f"Run adapters/{name}/setup.sh first (see adapters/{name}/README.md), or remove it.")
    return out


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
    from hpcqc.experiments.runner import engine_factor

    slower = engine_factor(cfg)

    def times(t):
        return None if t is None else t * slower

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
            "t_nodla": times(e0.get("rtx_s")),
            "t_dla": times(dla_hi if dla_hi is not None else e1.get("rtx_s")),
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
                "H4_321G": "larger basis (3-21G); needs integrals from PySCF in the cache folder",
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


def experiment_folders() -> dict:
    """The experiments folder for the page: where it is, and its experiments (name, title = first heading of the
    README). Read again at every call: the folders are managed in the file browser."""
    out = []
    for d in paths.experiment_folders():
        title = ""
        try:
            with open(d / "README.md", encoding="utf-8") as f:
                title = next((x.lstrip("# ").strip() for x in f if x.startswith("#")), "")
        except OSError:
            pass
        out.append({"name": d.name, "title": title})
    return {"root": str(paths.EXPERIMENTS), "exists": paths.EXPERIMENTS.is_dir(), "folders": out}


_EXP_CFG: dict = {}  # config file -> (mtime, name, description, result folder, run ids)
_EXP_LOCKS: dict = {}  # one lock per experiment: the page asks again at every focus, the configs are read once
_EXP_FILE_LOCK = threading.Lock()
_EXP_SIG = None


def _config_cache(save: bool = False) -> None:
    """The table above on disk. Reading 115 configs builds every problem and takes most of a minute, so a new server
    takes over what an older one has read. The key covers the program files that make the run ids; a changed config
    has another time."""
    global _EXP_SIG
    import hashlib

    with _EXP_FILE_LOCK:
        here = Path(__file__).resolve().parents[1]
        # one file for each installation, experiments folder and plugins folder
        place = hashlib.sha1(f"{here}|{paths.EXPERIMENTS}|{paths.PLUGINS}".encode()).hexdigest()[:8]
        path = paths.CACHE / f"gui_configs_{place}.json"
        if _EXP_SIG is None:
            src = here
            files = [src / "experiments" / "config.py", src / "paths.py"]
            files += [*src.glob("methods/**/*.py"), *src.glob("problems/**/*.py")]
            rows = [(str(f), f.stat().st_mtime_ns, f.stat().st_size) for f in [*sorted(files), *paths.plugin_files()]]
            _EXP_SIG = hashlib.sha1(json.dumps(rows).encode()).hexdigest()
        elif not save:
            return
        try:  # also before saving: another server may have written in between
            old = json.loads(path.read_text(encoding="utf-8"))
            if old["sig"] == _EXP_SIG:
                for f, v in old["configs"].items():
                    _EXP_CFG.setdefault(f, tuple(v))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if save:
            table = {f: v for f, v in list(_EXP_CFG.items()) if os.path.exists(f)}
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps({"sig": _EXP_SIG, "configs": table}), encoding="utf-8")
                os.replace(tmp, path)
            except OSError:
                pass  # without the file the page is only slower


def experiment_page(name: str) -> dict:
    """One numbered experiment for the page "Experiments": its README, and every config with how many runs are done."""
    d = next((d for d in paths.experiment_folders() if d.name == name), None)
    if d is None:
        raise FileNotFoundError(f"no experiment folder {name!r}")
    try:
        readme = (d / "README.md").read_text(encoding="utf-8")
    except OSError:
        readme = f"# {name}\n\nThis folder has no README.md yet."
    with _EXP_LOCKS.setdefault(str(d), threading.Lock()):
        return _experiment_page(d, name, readme)


def _experiment_page(d, name: str, readme: str) -> dict:
    from hpcqc.experiments.config import expand, load_config, output_dir

    _config_cache()
    busy, cfgs, new = {os.path.realpath(j.out_dir) for j in JOBS.values() if j.alive()}, [], False
    for f in sorted(glob.glob(str(d / "configs" / "**" / "*.yaml"), recursive=True)):
        row, m = {"path": _rel(f), "file": os.path.basename(f)}, os.path.getmtime(f)
        try:
            if _EXP_CFG.get(f, (None,))[0] != m:
                c = load_config(f)
                _EXP_CFG[f] = (m, c["name"], c["description"], output_dir(c), [r["run_id"] for r in expand(c)[0]])
                new = True
            _, _, text, out, ids = _EXP_CFG[f]
            try:
                have = {e.name for e in os.scandir(out)}
            except OSError:
                have = set()
            row.update(description=text, dir=_rel(out), total=len(ids), done=sum(i + ".json" in have for i in ids),
                       running=os.path.realpath(out) in busy)  # fmt: skip
        except Exception as e:  # noqa: BLE001 - one broken config must not hide the others
            row["error"] = str(e)[:400]
        cfgs.append(row)
    if new:
        _config_cache(save=True)
    return {"name": name, "folder": _rel(str(d)), "readme": readme, "configs": cfgs}


# --------------------------------------------------------------------------------------------- jobs


# The run is started DETACHED (setsid --fork): a small sh wrapper becomes its own session leader, is re-parented to
# init, and records its pid and exit code next to the log. So a GUI server restart (or a crash of the server) does not
# take the run with it, and a restarted server re-attaches to every run still alive (attach_running).
_WRAP = 'echo $$ > "$0.pid"; "$@" >> "$0.log" 2>&1; echo $? > "$0.rc"'


class Job:
    def __init__(self, jid, name, cfg_path, out_dir, argv=None, started=None, stem="gui_job"):
        self.id, self.name, self.cfg_path, self.out_dir = jid, name, cfg_path, out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.stem = stem  # the files of this launch: <stem>.log, .pid, .rc, .json
        self.base = os.path.join(out_dir, stem)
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
            return any(self.stem in a for a in psutil.Process(self.pid).cmdline())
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
    for meta in (m for r in paths.result_roots() for m in glob.glob(str(r / "**" / "gui_job.json"), recursive=True)):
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

class ExpQueue:
    """Experiments started from the page: at most `parallel` run at a time (default 1: one GPU), the others wait in
    order. Waiting ones are kept in a file, so they survive a restart of the server; they start only while it runs."""

    def __init__(self):
        self.waiting: list[dict] = []  # {"id", "name", "config", "dir", "argv"}
        self.parallel = 1
        self.lock = threading.RLock()
        self.file = None  # set by serve(): one file per port, so that two servers never start the same experiment

    def submit(self, name: str, cfg_path: str, out_dir: str, argv: list[str], before=None) -> dict:
        """Start it, or put it in line. `before` runs once it is accepted (e.g. moving old results away)."""
        d = os.path.realpath(out_dir)
        with self.lock:
            if any(os.path.realpath(j.out_dir) == d and j.alive() for j in JOBS.values()):
                raise RuntimeError(f"{_rel(out_dir)} is still running; choose another experiment name")
            if any(os.path.realpath(x["dir"]) == d for x in self.waiting):
                raise RuntimeError(f"{_rel(out_dir)} is already waiting in the queue; choose another experiment name")
            if before:
                before()
            x = {"id": f"{name}-{time.strftime('%H%M%S')}", "name": name, "config": cfg_path, "dir": out_dir}
            x["argv"] = argv
            while x["id"] in JOBS or any(x["id"] == w["id"] for w in self.waiting):
                x["id"] += "b"
            self.waiting.append(x)
            self.tick()
            if x["id"] in JOBS:
                return {"ok": True, "job": JOBS[x["id"]].status()}
            self._save()
            return {"ok": True, "queued": len(self.waiting), "name": name, "dir": _rel(out_dir), **queue_status()}

    def tick(self):
        with self.lock:
            changed = False
            while self.waiting and sum(j.alive() for j in JOBS.values()) < self.parallel:
                x = self.waiting.pop(0)
                JOBS[x["id"]] = Job(x["id"], x["name"], x["config"], x["dir"], x["argv"])
                changed = True
            if changed:
                self._save()

    def change(self, cancel=(), first=None, parallel=None):
        with self.lock:
            self.waiting = [x for x in self.waiting if x["id"] not in cancel]
            self.waiting.sort(key=lambda x: x["id"] != first)  # stable: only `first` moves, to the front
            if parallel:
                self.parallel = max(1, min(8, int(parallel)))
            self._save()
            self.tick()

    def _save(self):
        if self.file is None:
            return
        if not self.waiting and self.parallel == 1:  # nothing to remember
            if os.path.exists(self.file):
                os.remove(self.file)
            return
        os.makedirs(os.path.dirname(self.file), exist_ok=True)
        tmp = self.file + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"parallel": self.parallel, "waiting": self.waiting}, f)
        os.replace(tmp, self.file)

    def load(self, port: int):
        self.file = str(paths.CACHE / f"gui_queue_{port}.json")
        try:
            with open(self.file, encoding="utf-8") as f:
                m = json.load(f)
            self.waiting = [x for x in m["waiting"] if os.path.isfile(x["config"])]
            self.parallel = int(m.get("parallel") or 1)
        except (OSError, ValueError, KeyError, TypeError):
            pass


EXP = ExpQueue()


class DlaQueue:
    """dim(DLA) of finished runs (`hpcqc add-dla`), one process per run and at most `parallel` at a time; the others
    wait in the order they were added. Processes are detached like every run, so a server restart does not stop them
    (the waiting ones are forgotten)."""

    KEEP = 60  # finished entries the page can still ask about

    def __init__(self):
        self.items: list[dict] = []
        self.parallel = 4
        self.lock = threading.RLock()
        self.dir = str(paths.CACHE / "gui_dla")

    def add(self, d: str, rids: list[str] | None) -> dict:
        from hpcqc.experiments.add_dla import needs

        if any(os.path.realpath(j.out_dir) == d and j.alive() for j in JOBS.values()):
            raise RuntimeError("this experiment is still running: compute dim(DLA) when it is done")
        files = [f"{os.path.basename(str(r))}.json" for r in rids] if rids else sorted(
            f for f in os.listdir(d) if f.endswith(".json") and f not in _NOT_RUNS)  # fmt: skip
        added, why = [], []
        for f in files:
            p = os.path.join(d, f)
            try:
                with open(p, encoding="utf-8") as fh:
                    run = json.load(fh)
                if not (run.get("steps") and "method" in run and needs(run)):
                    continue
            except (OSError, ValueError, AttributeError):
                why.append(f"{f[:-5]} is not a finished run")
                continue
            with self.lock:
                if any(x["path"] == p and x["state"] in ("waiting", "running") for x in self.items):
                    continue
                self.items.append({
                    "id": f"dla{int(time.time() * 1000) % 10**9}-{len(self.items)}",
                    "path": p, "dir": _rel(d), "run": f[:-5],
                    "method": run["method"].get("name"), "problem": (run.get("problem") or {}).get("name"),
                    "steps": len(run["steps"]), "state": "waiting", "note": "", "job": None})  # fmt: skip
                added.append(self.items[-1]["id"])
        self.tick()
        return {"ok": True, "added": added, "why": why}

    def tick(self):
        """Collect the finished ones and start the next."""
        with self.lock:
            for x in self.items:
                if x["state"] != "running":
                    continue
                st = x["job"].status()
                last = [t.strip() for t in st["log_tail"] if t.strip()]
                steps = [int(m.group(1)) for t in last if (m := re.search(r" step (\d+): ", t))]
                x["step"] = max(steps, default=x.get("step", 0))
                if st["state"] != "running":
                    res = next((t for t in reversed(last) if t.startswith("[")), last[-1] if last else "")
                    bad = ": cannot: " in res or ": failed: " in res
                    x["state"] = "failed" if bad and st["state"] != "stopped" else st["state"]
                    x["note"] = res.split(f"{x['run']}: ", 1)[-1]
            busy = sum(x["state"] == "running" for x in self.items)
            for x in self.items:
                if busy >= self.parallel:
                    break
                if x["state"] == "waiting":
                    mem = min(4.0, 10 / self.parallel)
                    argv = [sys.executable, "-m", "hpcqc.cli", "add-dla", x["path"], "-v", "--mem-cap", f"{mem:.1f}"]
                    x["job"] = Job(x["id"], x["run"], x["path"], self.dir, argv, stem=x["id"])
                    x["state"], x["t0"] = "running", time.time()
                    busy += 1
            done = [x for x in self.items if x["state"] not in ("waiting", "running")]
            for x in done[: -self.KEEP]:
                self.items.remove(x)

    def cancel(self, ids):
        with self.lock:
            for x in self.items:
                if x["id"] in ids and x["state"] == "waiting":
                    x["state"], x["note"] = "stopped", "taken out of the queue"
                elif x["id"] in ids and x["state"] == "running":
                    x["job"].stop()
        self.tick()

    def attach(self):
        """After a server restart: the computations that are still going."""
        for meta in glob.glob(os.path.join(self.dir, "dla*.json")):
            try:
                with open(meta, encoding="utf-8") as f:
                    m = json.load(f)
                j = Job(m["id"], m["name"], m["config"], self.dir, started=m.get("started"), stem=m["id"])
                if j.alive():
                    with open(m["config"], encoding="utf-8") as f:
                        run = json.load(f)
                    self.items.append({
                        "id": m["id"], "path": m["config"], "dir": _rel(os.path.dirname(m["config"])), "run": m["name"],
                        "method": run["method"].get("name"), "problem": (run.get("problem") or {}).get("name"),
                        "steps": len(run["steps"]), "state": "running", "note": "", "job": j,
                        "t0": j.started})  # fmt: skip
            except Exception:  # noqa: BLE001
                continue

    def status(self) -> dict:
        self.tick()
        with self.lock:
            return {"parallel": self.parallel, "items": [
                {k: x.get(k) for k in ("id", "dir", "run", "method", "problem", "steps", "step", "state", "note")}
                | {"elapsed_s": round(time.time() - x["t0"], 1) if x["state"] == "running" else None}
                for x in self.items]}  # fmt: skip


DLA = DlaQueue()


def add_dla(body: dict) -> dict:
    return {**DLA.add(_inside_root(body["dir"]), body.get("runs") or None), **queue_status()}


def queue_status() -> dict:
    """Both queues: dim(DLA) items, and the experiments that wait (the running ones are in /api/jobs)."""
    waiting = [{"id": x["id"], "name": x["name"], "dir": _rel(x["dir"])} for x in EXP.waiting]
    return {**DLA.status(), "exp_parallel": EXP.parallel, "experiments": waiting}


def _queue_loop():
    """Start what waits even if no page is open."""
    while True:
        time.sleep(2)
        try:
            EXP.tick()
            DLA.tick()
        except Exception:  # noqa: BLE001 - the next round tries again
            continue


def dla_queue(body: dict) -> dict:
    """{"cancel": [ids]}, {"parallel": n} for dim(DLA), {"exp_parallel": n} and {"first": id} for experiments;
    answers the queues."""
    EXP.change(set(body.get("cancel") or []), body.get("first"), body.get("exp_parallel"))
    if body.get("parallel"):
        DLA.parallel = max(1, min(8, int(body["parallel"])))
    DLA.cancel(set(body.get("cancel") or []))
    return queue_status()


_GUI_HEAD = "# written by `hpcqc gui`"


def _settings(cfg: str | dict) -> dict | None:
    """What a config runs: all defaults filled in, without the description and without empty entries (a missing limit
    and `max_wall_s: null` mean the same). None if the file is missing or not readable."""
    from hpcqc.experiments.config import load_config

    def full(v):
        if isinstance(v, dict):
            return {k: full(x) for k, x in v.items() if x is not None and x != {}}
        return [full(x) for x in v] if isinstance(v, list) else v

    try:
        return full({**load_config(cfg), "description": None})
    except Exception:  # noqa: BLE001 - missing, broken or outdated: treated as not there
        return None


def read_imported(body: dict) -> dict:
    """A YAML file that was chosen on the page: its settings, and its text without an output folder in the experiments
    (its results go to results/<name>, so an import never replaces stored results of an experiment)."""
    from hpcqc.experiments.config import read_yaml

    text = str(body["yaml"])
    try:
        cfg = read_yaml(text)
    except yaml.YAMLError:
        cfg = None
    if not isinstance(cfg, dict) or not {"methods", "blocks"} & set(cfg):
        raise ValueError("this is not a config of an experiment (it needs problems: and methods:)")
    out = cfg.get("output")
    if isinstance(out, dict) and str(out.get("dir", "")).startswith("experiments"):
        out.pop("dir")
        if not out:
            cfg.pop("output")
        text = to_yaml(cfg)
    return {"yaml": text, "cfg": cfg}


def compare_config(body: dict) -> dict:
    """Do the steps of the page (cfg) say the same as the file they were filled from? differ: names of the settings
    that would change."""

    def walk(a, b, at):
        if isinstance(a, dict) and isinstance(b, dict):
            return [x for k in sorted(a.keys() | b.keys()) for x in walk(a.get(k), b.get(k), f"{at}.{k}" if at else k)]
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            return [x for i, (u, v) in enumerate(zip(a, b)) for x in walk(u, v, f"{at}[{i + 1}]")]
        return [] if a == b else [at]

    file = yaml.safe_load(body["text"]) if "text" in body else _inside_root(body["path"])
    return {"differ": walk(_settings(file), _settings(_cfg_from(body)), "")}


def _by_gui(path: str) -> bool:
    try:
        with open(path, encoding="utf-8") as f:
            return f.readline().startswith(_GUI_HEAD)
    except OSError:
        return False


def _prepared(exp, name: str, want: dict | None) -> str | None:
    """The config file of an experiment that has exactly these settings (the one with this name is tried first)."""
    if exp is None or want is None:
        return None
    files = sorted(glob.glob(str(exp / "configs" / "**" / "*.yaml"), recursive=True))
    files.sort(key=lambda f: os.path.basename(f) != f"{name}.yaml")
    return next((f for f in files if _settings(f) == want), None)


def start_job(body: dict) -> dict:
    from hpcqc.experiments.config import load_config, output_dir, safe_id
    from hpcqc.experiments.runner import default_jobs

    raw = _cfg_from(body)
    v = validate_cfg(raw)
    if not v["ok"]:
        return {"ok": False, "errors": v["errors"]}
    name = safe_id(raw.get("name") or "gui")
    out_dir = output_dir(load_config(raw))
    d = os.path.realpath(out_dir)
    if any(os.path.realpath(j.out_dir) == d and j.alive() for j in JOBS.values()) or any(
        os.path.realpath(x["dir"]) == d for x in EXP.waiting
    ):  # before its config file is overwritten
        return {"ok": False, "errors": [f"an experiment named {name!r} is running or waiting: choose another name"]}
    if paths.in_experiments(out_dir):  # a prepared config: the file itself is run, nothing is written next to it
        cfg_path = _prepared(paths.experiment_of(out_dir), name, _settings(raw))
        if cfg_path is None:
            return {"ok": False, "errors": [
                f"these settings are in no config of {_rel(os.path.dirname(os.path.dirname(out_dir)))}, and this page "
                "writes no files there. To run them as your own experiment, take the line `dir:` out of `output:`; to "
                "change the prepared experiment, edit its YAML in configs/ with an editor"]}  # fmt: skip
    else:
        GUI_CONFIGS.mkdir(parents=True, exist_ok=True)
        cfg_path = str(GUI_CONFIGS / f"{name}.yaml")
        old = _settings(cfg_path)
        if old is None or old != _settings(raw):  # the same settings: the file stays as it is, with its comments
            if old is not None and not _by_gui(cfg_path):
                return {"ok": False, "errors": [f"{_rel(cfg_path)} is a prepared config with other settings: give your "
                                                "version another name, so that both stay"]}  # fmt: skip
            with open(cfg_path, "w", encoding="utf-8") as f:
                f.write(f"{_GUI_HEAD} {time.strftime('%Y-%m-%d %H:%M:%S')}; rerun: hpcqc run {_rel(cfg_path)}\n")
                f.write(to_yaml(raw))
    argv = [sys.executable, "-m", "hpcqc.cli", "run", cfg_path, "--jobs", str(int(body.get("jobs") or default_jobs()))]
    if body.get("force"):
        argv.append("--force")
    if body.get("resume"):
        argv.append("--resume")
    if body.get("max_time"):
        argv += ["--max-time", str(float(body["max_time"]))]
    return EXP.submit(name, cfg_path, out_dir, argv)


# --------------------------------------------------------------------------------------------- results and live


_SKIP_DIRS = ("traces", "figures", "graphs", "__pycache__", "live", "_deleted")
_NOT_RUNS = ("status.json", "walls.json", "gui_job.json", "dla_job.json")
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
        todo = [(str(r), 0) for r in paths.result_roots()]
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
    """Result directories (any folder that holds run JSONs or live event files, under results/ or under the results/ of
    a numbered experiment), newest first, from a new scan. cached=True (the page's periodic refresh) returns the last
    scan at once and renews it in the background when it is older than EXP_MAX_AGE_S."""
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
    only = None if body.get("only") is None else [str(x) for x in body["only"]]  # just these runs of the folder
    store = ov.folder(d)
    out, have_live, todo = {}, set(), []
    t0 = time.monotonic()
    ldir = os.path.join(d, "live")
    for name, (mt, size) in ov.listing(ldir, ".jsonl", pool=_IO, only=only).items():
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
    for name, (mt, size) in ov.listing(d, ".json", skip=have_live | offsets.keys(), pool=_IO, only=only).items():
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
    folder by hand). Only folders inside results/, never one a running job writes to and never one in experiments/."""
    d = _own(_inside_root(body["dir"]))
    res = _result_root(d)
    if res is None or d == res or os.path.basename(os.path.dirname(d)) == "_deleted":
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


def _config_of(d: str) -> str | None:
    """The config file an experiment folder was made from: the one its last launch used, else the config with its
    name."""
    try:
        with open(os.path.join(d, "gui_job.json"), encoding="utf-8") as f:
            p = json.load(f).get("config") or ""
        if os.path.isfile(p):
            return p
    except (OSError, ValueError):
        pass
    name, exp = os.path.basename(d), paths.experiment_of(d)
    roots = [exp / "configs"] if exp else [paths.CONFIGS]
    return next((p for r in roots for p in sorted(glob.glob(str(r / "**" / f"{name}.yaml"), recursive=True))), None)


def run_again(body: dict) -> dict:
    """Start an experiment folder again from its config. runs = ids: only these, from the beginning (their old files
    move to results/_deleted); no runs: the unfinished ones, or with fresh=true every run from the beginning."""
    from hpcqc.experiments.config import expand, load_config, output_dir

    d = _inside_root(body["dir"])
    if any(os.path.realpath(j.out_dir) == d and j.alive() for j in JOBS.values()):
        raise RuntimeError("this experiment is still running: wait for it or stop it first")
    cfg_path = _config_of(d)
    if cfg_path is None:
        raise FileNotFoundError(f"no config found for {_rel(d)} (looked for {os.path.basename(d)}.yaml)")
    cfg = load_config(cfg_path)
    if os.path.realpath(output_dir(cfg)) != d:
        raise RuntimeError(f"{_rel(cfg_path)} now writes to {_rel(output_dir(cfg))}, not to this folder")
    ids = [r["run_id"] for r in expand(cfg)[0]]
    only = [str(x) for x in body.get("runs") or []]
    if set(only) - set(ids):
        raise RuntimeError(f"this run is not in {_rel(cfg_path)} any more: the config was changed after it ran")
    argv = [sys.executable, "-m", "hpcqc.cli", "run", cfg_path, "--force"]
    before = None
    if only or body.get("fresh"):
        before = lambda: _move_runs(d, only or ids)  # noqa: E731
    else:
        if all(os.path.exists(os.path.join(d, i + ".json")) for i in ids):
            raise RuntimeError("every run of this experiment is finished; use “Run all again” to repeat them")
        argv.append("--resume")
    if only:
        argv += ["--only", *only]
    return EXP.submit(cfg["name"], cfg_path, d, argv, before)


def save_graph(body: dict) -> dict:
    """Store a graph drawn by the page in <experiment>/graphs/<name>-<time>.<ext> (never over an existing file)."""
    import base64

    d = _inside_root(body["dir"])
    if _result_root(d) is None:
        raise PermissionError("graphs are stored in result folders only")
    ext = body.get("ext")
    if ext not in ("png", "svg", "csv"):
        raise ValueError(f"cannot store {ext!r}")
    data = base64.b64decode(body["base64"]) if ext == "png" else str(body["text"]).encode("utf-8")
    if ext == "png" and not data.startswith(b"\x89PNG"):
        raise ValueError("not a PNG picture")
    name = re.sub(r"[^A-Za-z0-9]+", "-", str(body.get("name") or "graph")).strip("-").lower()[:60] or "graph"
    out = os.path.join(d, "graphs")
    os.makedirs(out, exist_ok=True)
    base, n = os.path.join(out, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"), 1
    path = f"{base}.{ext}"
    while os.path.exists(path):
        n += 1
        path = f"{base}-{n}.{ext}"
    with open(path, "xb") as f:
        f.write(data)
    return {"ok": True, "path": _rel(path)}


def open_folder(body: dict) -> dict:
    """Show a result folder in the file browser of the machine the server runs on (Explorer under WSL)."""
    d = _inside_root(body.get("dir") or "results")
    if not os.path.isdir(d):
        raise FileNotFoundError(f"{_rel(d)} does not exist (any more)")
    if os.name == "nt":
        os.startfile(d)
        return {"ok": True, "path": d}
    if sys.platform == "darwin":
        cmd = ["open", d]
    elif shutil.which("explorer.exe") and shutil.which("wslpath"):
        d = subprocess.run(["wslpath", "-w", d], capture_output=True, text=True, check=True).stdout.strip()
        cmd = ["explorer.exe", d]
    elif shutil.which("xdg-open"):
        cmd = ["xdg-open", d]
    else:
        raise RuntimeError(f"no file browser found; the folder is {d}")
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    threading.Thread(target=p.wait, daemon=True).start()  # collect its exit code (explorer.exe always returns 1)
    return {"ok": True, "path": d}


def _folder_of(text: str) -> Path:
    """The folder that somebody typed or chose; under WSL also in the Windows form (C:\\Users\\...)."""
    text = text.strip().strip("'\"")
    if re.match(r"^([A-Za-z]:|\\\\)", text) and shutil.which("wslpath"):
        r = subprocess.run(["wslpath", "-u", text], capture_output=True, text=True)
        text = r.stdout.strip() or text
    d = Path(text).expanduser()
    if not d.is_absolute() or not d.is_dir():
        raise FileNotFoundError(f"there is no folder {text}")
    return d.resolve()


def _count_experiments(d: Path) -> int:
    """Folders with a folder configs/ (a program like this one has configs/, too, but is no experiment)."""
    try:
        return sum((x / "configs").is_dir() and not (x / "pyproject.toml").exists() for x in d.iterdir() if x.is_dir())
    except OSError:
        return 0


def browse(body: dict) -> dict:
    """One folder for the dialog "open folder": what is in it, and how many experiments it holds."""
    d = _folder_of(body["path"]) if body.get("path") else paths.EXPERIMENTS.resolve()
    if not d.is_dir():
        d = paths.ROOT.resolve()
    try:
        with os.scandir(d) as it:
            subs = sorted((e.name for e in it if e.is_dir() and not e.name.startswith((".", "$"))), key=str.lower)
    except PermissionError:
        raise PermissionError(f"no permission to read {d}") from None
    return {"path": str(d), "parent": str(d.parent) if d.parent != d else None, "folders": subs[:500],
            "experiments": _count_experiments(d), "one": (d / "configs").is_dir(),
            "now": str(paths.EXPERIMENTS), "default": str(paths._default_experiments())}  # fmt: skip


def _chosen_file() -> Path:
    """Where the chosen folder is remembered: in the installation itself, so a new one starts fresh (git ignores it)."""
    return paths.ROOT / ".gui_folder"


def choose_folder(body: dict) -> dict:
    """Show and run the experiments of another folder from now on, also after a restart. Nothing is copied."""
    d = _folder_of(body["path"])
    if not _count_experiments(d):
        raise ValueError(f"{d} holds no experiments: an experiment is a folder with a folder configs/ in it")
    if any(j.alive() for j in JOBS.values()) or EXP.waiting or DLA.items:
        raise RuntimeError("something is still running or waiting: wait for it or stop it before you change the folder")
    _attach(d)
    f = _chosen_file()
    if d == paths._default_experiments().resolve():
        f.unlink(missing_ok=True)
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(str(d), encoding="utf-8")
    return {"ok": True, "path": str(d), "experiments": _count_experiments(d)}


def _attach(d: Path) -> None:
    global _EXP_SIG
    paths.attach(experiments=d)
    for k in [k for k, j in JOBS.items() if not j.alive()]:  # their paths belong to the old folder
        JOBS.pop(k)
    with _EXP_FILE_LOCK:
        _EXP_SIG = None
    _EXP.update(t=0.0, rows=None)


def delete_runs(body: dict) -> dict:
    return _move_runs(_own(_inside_root(body["dir"])), body.get("runs") or [])


def _move_runs(d: str, runs: list) -> dict:
    """Move single runs (JSON, live file, trace) to results/_deleted/<folder>-runs-<time>. A run that a job is still
    writing is kept. Returns {"deleted": [...], "kept": [...], "moved_to": ...}."""
    res = _result_root(d)
    if res is None or d == res or d.startswith(os.path.join(res, "_deleted")):
        raise PermissionError("only runs in result folders under results/ can be deleted")
    busy = any(os.path.realpath(j.out_dir) == d and j.alive() for j in JOBS.values())
    rel = os.path.relpath(d, res).replace(os.sep, "__")
    dest = os.path.join(res, "_deleted", f"{rel}-runs-{time.strftime('%Y%m%d-%H%M%S')}")
    deleted, kept = [], []
    for rid in runs:
        rid = str(rid)
        if not rid or rid in (".", "..") or any(c in rid for c in "/\\\0"):
            raise PermissionError(f"not a run id: {rid!r}")
        files = [f for f in (f"{rid}.json", f"{rid}.json.partial", os.path.join("live", f"{rid}.jsonl"),
                             os.path.join("traces", f"{rid}.log")) if os.path.isfile(os.path.join(d, f))]  # fmt: skip
        if busy and files and f"{rid}.json" not in files and not _ended(os.path.join(d, "live", f"{rid}.jsonl")):
            kept.append(rid)
            continue
        for f in files:
            os.makedirs(os.path.dirname(os.path.join(dest, f)), exist_ok=True)
            shutil.move(os.path.join(d, f), os.path.join(dest, f))
        if files:
            deleted.append(rid)
    with _DIR_LOCK:
        _DIR_CACHE.pop(d, None)
    return {"ok": True, "deleted": deleted, "kept": kept, "moved_to": _rel(dest) if deleted else None}


def _ended(path: str) -> bool:
    """Did the run that wrote this live file end (finished or failed)?"""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return False
    return b'"type": "end"' in data or b'"type": "error"' in data


def make_figures(body: dict) -> dict:
    from hpcqc.analysis.figures import make_figures as mk

    dirs = [_inside_root(x) for x in body.get("dirs") or []]
    out, exps = str(paths.RESULTS / "gui_figures"), {paths.experiment_of(d) for d in dirs}
    if len(dirs) == 1:
        out = os.path.join(dirs[0], "figures")
    elif len(exps) == 1 and None not in exps:  # several folders of one numbered experiment: its own figures/ folder
        out = str(exps.pop() / "figures")
    return {"figures": [_rel(p) for p in mk(dirs, out_dir=out)]}


def import_method(body: dict) -> dict:
    """A Python file of the user becomes a method: checked, kept in plugins/methods/, and in the list at once."""
    global _CATALOG, _PRESET_COMPAT, _EXP_SIG
    from hpcqc.methods import plugins

    try:
        r = plugins.install(str(body["name"]), str(body["code"]), bool(body.get("replace")))
    except plugins.PluginError as e:
        return {"ok": False, "why": str(e)}
    if "exists" in r:
        return {"ok": False, **r}
    _CATALOG = _PRESET_COMPAT = _EXP_SIG = None
    return {"ok": True, "methods": r["methods"], "file": _rel(r["file"])}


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

    def _own_page(self) -> bool:
        """Is this a request of the page itself, on this computer? Needed where a request can bring a program: the name
        in Host must be local (another name could be a foreign page that points to this computer)."""
        host = urlparse("//" + (self.headers.get("Host") or "")).hostname
        return (host in ("localhost", "127.0.0.1", "::1") and self.client_address[0] in ("127.0.0.1", "::1")
                and self.headers.get("Origin") is not None
                and self.headers.get("Content-Type", "").startswith("application/json"))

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
                with open(os.path.join(STATIC, "index.html"), encoding="utf-8") as f:
                    page = f.read().replace("INSTALLATION", installation())
                return self._send(200, page.encode(), "text/html; charset=utf-8")
            if u.path.startswith("/static/"):
                p = os.path.realpath(os.path.join(STATIC, unquote(u.path[len("/static/") :])))
                if not p.startswith(os.path.realpath(STATIC)):
                    return self._send(403, b"forbidden", "text/plain")
                return self._file(p)
            if u.path.startswith("/files/"):
                p = _inside_root(unquote(u.path[len("/files/") :]))
                exp = paths.experiment_of(p)
                ok = _result_root(p) or p.startswith(os.path.realpath(paths.REPORTS)) or (
                    exp and p.startswith(os.path.realpath(exp / "figures") + os.sep))  # fmt: skip
                if not ok:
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
            if u.path == "/api/dla_jobs":
                return self._json(queue_status())
            if u.path == "/api/jobs":
                return self._json([j.status() for j in JOBS.values()])
            if u.path == "/api/experiments":
                return self._json(experiments(cached=q.get("cached") == "1"))
            if u.path == "/api/experiment":
                return self._json(experiment_page(q["name"]))
            if u.path == "/api/folders":  # the experiments folder and what is in it
                return self._json(experiment_folders())
            if u.path == "/api/config":
                p = _inside_root(q["path"])
                text = open(p, encoding="utf-8").read()
                try:  # parsed too, so the wizard can fill its steps from the file
                    from hpcqc.experiments.config import read_yaml

                    cfg = read_yaml(text)
                except yaml.YAMLError:
                    cfg = None
                return self._json({"path": _rel(p), "yaml": text, "cfg": cfg if isinstance(cfg, dict) else None})
            return self._send(404, b"not found", "text/plain")
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}, 500)

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        origin = self.headers.get("Origin")
        if origin and urlparse(origin).netloc != self.headers.get("Host"):  # somebody else's page
            return self._json({"error": "this request does not come from the page of this program"}, 403)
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
            if u.path in ("/api/import_method", "/api/browse", "/api/choose_folder"):
                if not self._own_page():
                    return self._json({"error": "only the page on this computer can do this"}, 403)
                f = {"import_method": import_method, "browse": browse, "choose_folder": choose_folder}
                return self._json(f[u.path.rsplit("/", 1)[1]](body))
            if u.path == "/api/read_yaml":
                return self._json(read_imported(body))
            if u.path == "/api/compare_config":
                return self._json(compare_config(body))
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
            if u.path == "/api/add_dla":
                return self._json(add_dla(body))
            if u.path == "/api/dla_jobs":
                return self._json(dla_queue(body))
            if u.path == "/api/run_again":
                return self._json(run_again(body))
            if u.path == "/api/save_graph":
                return self._json(save_graph(body))
            if u.path == "/api/open_folder":
                return self._json(open_folder(body))
            if u.path == "/api/delete_runs":
                return self._json(delete_runs(body))
            if u.path == "/api/delete_experiment":
                return self._json(delete_experiment(body))
            return self._send(404, b"not found", "text/plain")
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}, 500)


def serve(host="127.0.0.1", port=8765, open_browser=False):
    from hpcqc.gui.system import SystemSampler

    if not os.environ.get("HPCQC_EXPERIMENTS"):  # no folder given: the one that was chosen on the page last time
        try:
            _attach(_folder_of(_chosen_file().read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    Handler.sampler = SystemSampler().start()
    attach_running()
    DLA.dir = str(paths.CACHE / "gui_dla" / str(port))
    DLA.attach()
    EXP.load(port)
    threading.Thread(target=_queue_loop, daemon=True).start()

    def warm():  # while the page loads
        _scan_experiments()
        catalog()
        preset_compat()
        for d in paths.experiment_folders():
            experiment_page(d.name)

    threading.Thread(target=warm, daemon=True).start()
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    url = f"http://{host}:{port}/"
    print(f"hpcqc gui: {url}   (Ctrl+C to stop; runs started here keep running)", flush=True)
    print(f"experiments: {paths.EXPERIMENTS}", flush=True)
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
