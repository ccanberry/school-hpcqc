"""Experiment configs: defaults, validation, overrides and expansion into runs.

A config (YAML) says WHAT to run; `hpcqc.experiments.runner` runs it. The full key reference is in
docs/configs.md; the shortest useful config is

    name: my_first
    problems: [{preset: maxcut6}]
    methods:  [{name: adapt_qaoa}, {name: random_adapt, seeds: [0, 1, 2]}]

Expansion: problems x method parameter combinations x optimisers x method seeds; list-valued fields expand as a
Cartesian product inside an entry. `blocks: [{problems: [...], methods: [...]}, ...]` expands each block
separately (different arms per problem family in one config). Incompatible (method, problem) pairs are skipped.
Run id: {name}-{problem}-{method_id}-{optimizer}-s{seed}; one JSON per run in output.dir.

Validation (`hpcqc validate CFG`, also done by `hpcqc run`): unknown keys, unknown methods, method parameters and
problem parameters are errors, with a suggestion for near misses. Nothing is silently ignored.
"""

from __future__ import annotations

import copy
import difflib
import hashlib
import itertools
import json
import re

import yaml

from hpcqc import paths
from hpcqc.core.conventions import SEEDS

DEFAULT_CFG = {
    "name": "run",
    "description": "",
    "seeds_policy": "learn",
    "problems": [],
    "methods": [],
    "optimizers": [{"name": "bfgs", "gtol": 1e-5, "maxiter": 500}],
    # sequential: runs that use the GPU go one at a time (one card); CPU runs still go in parallel (--jobs)
    "backend": {"engine": "numpy", "device": "auto", "sequential": True},
    "budget": {"B": None},
    "diagnostics": {
        "dla": {
            "enabled": True,
            "spaces": ["auto"],
            "backend": "auto",
            "time_cap_s": 30,
            "dim_cap": 20000,
            "mem_cap_gb": 8,
            "worker": False,
            "draws": [0],
        },
        "metric_rank": True,
        "monitor": {"enabled": False, "interval_s": 0.5},
        # gate errors on the finished circuit (diagnostics/noise.py); off = the exact, noiseless standard
        "noise": {"enabled": False, "p2": 1e-3, "p1": 1e-4, "readout": 1e-2, "trajectories": 200, "every_step": False,
                  "seed": 0, "time_cap_s": 60},
    },
    "trace": {"verbosity": 1, "file": True},
    "output": {"dir": "results/{name}", "plots": True, "events": True},
}

# allowed keys per section (None = free-form dict)
SCHEMA = {
    "name": str,
    "description": str,
    "seeds_policy": (str, type(None)),
    "problems": list,
    "methods": list,
    "blocks": list,
    "optimizers": list,
    "backend": {"engine": str, "device": str, "interface": str, "gpu_min_dim": int, "sequential": bool},
    "budget": {"B": (int, float, type(None)), "max_wall_s": (int, float, type(None))},
    "diagnostics": {
        "dla": {
            "enabled": bool,
            "spaces": list,
            "backend": str,
            "time_cap_s": (int, float),
            "dim_cap": int,
            "mem_cap_gb": (int, float),
            "worker": bool,
            "draws": list,
            "wait_at_end_s": (int, float),
        },
        "metric_rank": bool,
        "gradvar_final": {"enabled": bool, "S": int},
        "monitor": {"enabled": bool, "interval_s": (int, float)},
        "noise": {
            "enabled": bool,
            "p2": (int, float),
            "p1": (int, float),
            "readout": (int, float),
            "trajectories": int,
            "every_step": bool,
            "seed": int,
            "time_cap_s": (int, float, type(None)),
        },
    },
    "trace": {"verbosity": int, "file": bool},
    "output": {"dir": str, "plots": bool, "partial": bool, "events": bool},
}
METHOD_KEYS = {"name", "params", "seeds", "label"}
OPTIMIZERS = {"bfgs", "lbfgsb", "l-bfgs-b", "cg", "cobyla", "nelder-mead", "powell", "adam", "sgd", "spsa", "none"}
OPTIMIZER_KEYS = {"name", "gtol", "maxiter", "lr", "epochs", "level", "tol", "a", "c"}


class ConfigError(ValueError):
    pass


class _Loader(yaml.SafeLoader):
    """YAML 1.1 reads 1e-5 (without a dot) as text; here it is a number, as everybody expects."""


_Loader.yaml_implicit_resolvers = {k: list(v) for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()}
_EXP = re.compile(r"^[-+]?[0-9][0-9_]*[eE][-+]?[0-9]+$")
_Loader.add_implicit_resolver("tag:yaml.org,2002:float", _EXP, list("-+0123456789"))


def read_yaml(text):
    """Every config goes through here (files, --set values, the text box of the GUI)."""
    return yaml.load(text, Loader=_Loader)  # noqa: S506 - a SafeLoader with one more number format


# ------------------------------------------------------------------ loading and overrides


def deep_update(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def parse_kv(items) -> dict:
    """['p_max=20', 'pool=city', 'dt=0.05'] -> {'p_max': 20, 'pool': 'city', 'dt': 0.05} (YAML values)."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise ConfigError(f"expected key=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = read_yaml(v)
    return out


def set_path(cfg: dict, dotted: str, value):
    """Override one config value: set_path(cfg, 'diagnostics.dla.enabled', False)."""
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = value


def load_config(path_or_dict, overrides: dict | None = None, validate_cfg: bool = True) -> dict:
    """Read a YAML config (or take a dict), apply dotted overrides, fill defaults, validate."""
    cfg = path_or_dict
    if isinstance(path_or_dict, str):
        with open(paths.resolve(path_or_dict), encoding="utf-8") as f:
            cfg = read_yaml(f) or {}
    cfg = copy.deepcopy(cfg)
    for k, v in (overrides or {}).items():
        set_path(cfg, k, v)
    if validate_cfg:
        errs = validate(cfg)
        if errs:
            raise ConfigError("invalid config:\n  - " + "\n  - ".join(errs))
    return deep_update(DEFAULT_CFG, cfg)


# ------------------------------------------------------------------ validation


def _near(k, allowed):
    m = difflib.get_close_matches(str(k), [str(a) for a in allowed], n=1)
    return f" (did you mean {m[0]!r}?)" if m else ""


def _check(d, schema, where, errs):
    if not isinstance(d, dict):
        errs.append(f"{where or 'config'}: expected a mapping, got {type(d).__name__}")
        return
    for k, v in d.items():
        if k not in schema:
            errs.append(f"{where + '.' if where else ''}{k}: unknown key{_near(k, schema)}")
            continue
        s = schema[k]
        if isinstance(s, dict):
            _check(v, s, f"{where + '.' if where else ''}{k}", errs)
        elif (
            s is not None
            and not isinstance(v, s)
            and not (s in ((int, float), (int, float, type(None))) and isinstance(v, (int, float)))
        ):
            want = s.__name__ if isinstance(s, type) else "/".join(t.__name__ for t in s)
            errs.append(f"{where + '.' if where else ''}{k}: expected {want}, got {type(v).__name__} ({v!r})")


def problem_errors(spec: dict, where: str) -> list[str]:
    from hpcqc.problems.base import resolve_spec

    spec = {k: (v[0] if isinstance(v, list) and v and (k not in NESTED or _is_sweep(v)) else v)
            for k, v in spec.items() if k != "seeds"}
    try:
        resolve_spec(spec)
    except (KeyError, TypeError) as e:
        return [f"{where}: {e.args[0]}"]
    return []


def method_errors(entry: dict, where: str) -> list[str]:
    from hpcqc.methods.registry import load_methods

    reg = load_methods()
    errs = [f"{where}.{k}: unknown key{_near(k, METHOD_KEYS)}" for k in entry if k not in METHOD_KEYS]
    name = entry.get("name")
    if name not in reg:
        return errs + [f"{where}.name: unknown method {name!r}{_near(name, reg)}; `hpcqc list methods`"]
    allowed = set(reg[name].params)
    errs += [
        f"{where}.params.{k}: not a parameter of {name}{_near(k, allowed)}; `hpcqc explain {name}`"
        for k in (entry.get("params") or {})
        if k not in allowed
    ]
    return errs


def _dla_needed_errors(cfg: dict, m: dict, where: str) -> list[str]:
    """A method that selects with the exact algebra (select: dla_cap) cannot run with the DLA logger off.

    Found 2026-12-21: the GUI started adapt_dla_capped with "dim(DLA)" unticked and the run failed at step 0.
    """
    if not isinstance(m, dict):
        return []
    dla_on = ((cfg.get("diagnostics") or {}).get("dla") or {}).get("enabled", True)
    if dla_on is not False:
        return []
    try:
        from hpcqc.methods.registry import load_methods

        spec = load_methods().get(m.get("name"))
    except Exception:
        return []
    select = (m.get("params") or {}).get("select", (spec.params if spec else {}).get("select"))
    sel = select if isinstance(select, list) else [select]
    if "dla_cap" in sel:
        return [
            f"{where}: {m.get('name')} chooses its operators with the exact dim(DLA), so dim(DLA) must be on "
            "(GUI: step 4, 'dim(DLA)'; config: diagnostics.dla.enabled: true)"
        ]
    return []


def validate(cfg: dict) -> list[str]:
    """All problems of a raw (not yet defaulted) config, as readable strings; [] = valid."""
    errs: list[str] = []
    _check(cfg, SCHEMA, "", errs)
    if not isinstance(cfg, dict) or any(
        not isinstance(cfg.get(k, []), list) for k in ("problems", "methods", "blocks")
    ):
        return errs  # structure broken: the checks below would only add noise
    if cfg.get("seeds_policy") not in (None, *SEEDS):
        errs.append(f"seeds_policy: {cfg['seeds_policy']!r} is not one of {sorted(SEEDS)} or null")
    nz = (cfg.get("diagnostics") or {}).get("noise") or {}
    for k in ("p2", "p1", "readout"):
        v = nz.get(k, 0)
        if isinstance(v, (int, float)) and not 0 <= v <= 1:
            errs.append(f"diagnostics.noise.{k}: a chance between 0 and 1, got {v}")
    if isinstance(nz.get("trajectories"), int) and nz["trajectories"] < 2:
        errs.append("diagnostics.noise.trajectories: at least 2")
    blocks = cfg.get("blocks") or [{"problems": cfg.get("problems", []), "methods": cfg.get("methods", [])}]
    if cfg.get("blocks") and (cfg.get("problems") or cfg.get("methods")):
        errs.append("use either top-level problems/methods or blocks, not both")
    for b, blk in enumerate(blocks):
        w = f"blocks[{b}]" if cfg.get("blocks") else ""
        extra = set(blk) - {"problems", "methods", "budget"}
        errs += [f"{w}.{k}: unknown key in a block" for k in extra]
        bb = blk.get("budget", {})
        if not isinstance(bb, dict) or set(bb) - {"B"} or not isinstance(bb.get("B"), (int, float, type(None))):
            errs.append(f"{w}.budget: a block budget is {{B: number}} (overrides the top-level B for this block)")
        if not blk.get("problems"):
            errs.append(f"{w + '.' if w else ''}problems: empty")
        if not blk.get("methods"):
            errs.append(f"{w + '.' if w else ''}methods: empty")
        for i, p in enumerate(blk.get("problems") or []):
            errs += problem_errors(p, f"{w + '.' if w else ''}problems[{i}]")
        for i, m in enumerate(blk.get("methods") or []):
            errs += method_errors(m, f"{w + '.' if w else ''}methods[{i}]")
            errs += _dla_needed_errors(cfg, m, f"{w + '.' if w else ''}methods[{i}]")
    for i, o in enumerate(cfg.get("optimizers") or []):
        if o.get("name") not in OPTIMIZERS:
            errs.append(f"optimizers[{i}].name: unknown optimizer {o.get('name')!r}{_near(o.get('name'), OPTIMIZERS)}")
        errs += [f"optimizers[{i}].{k}: unknown key{_near(k, OPTIMIZER_KEYS)}" for k in o if k not in OPTIMIZER_KEYS]
    return errs


# ------------------------------------------------------------------ expansion


# list-valued problem fields that are ONE value (a graph, city positions, a cost matrix)
NESTED = ("edges", "coords", "pos", "dist", "roads", "quadratic", "equalities", "clauses")
FLAT = ("linear",)  # the same, but a plain list of numbers


def _is_sweep(v):
    """A list of graphs / position lists (a sweep), not a single one: [[[a, b], ...], ...]."""
    return bool(v) and isinstance(v[0], list) and bool(v[0]) and isinstance(v[0][0], list)


def _expand(d: dict, keys_skip=()):
    """Cartesian product over list-valued entries of a flat dict."""
    keys = [k for k in d if k not in keys_skip]
    vals = [d[k] if isinstance(d[k], list) else [d[k]] for k in keys]
    for combo in itertools.product(*vals):
        out = {k: d[k] for k in keys_skip if k in d}
        out.update(dict(zip(keys, combo)))
        yield out


def expand_problems(entries):
    out = []
    for e in entries:
        e = dict(e)
        seeds = e.pop("seeds", None)
        if seeds is not None:
            e["seed"] = seeds
        for k in NESTED:  # one explicit graph / set of positions; a list of them is a sweep like any other list
            g = e.get(k)
            if g is not None and not _is_sweep(g):
                e[k] = [g]
        for k in FLAT:
            if e.get(k) and not isinstance(e[k][0], list):
                e[k] = [e[k]]
        out.extend(_expand(e, keys_skip=("preset",)))
    return out


def expand_methods(entries):
    out = []
    for e in entries:
        params = e.get("params", {}) or {}
        seeds = e.get("seeds", [None])
        for pc in _expand(params):
            for sd in seeds if isinstance(seeds, list) else [seeds]:
                pc2 = dict(pc)
                if sd is not None:
                    pc2["seed"] = sd
                out.append({"name": e["name"], "params": pc2, "label": e.get("label")})
    return out


def problem_id(spec):
    if "preset" in spec and len(spec) == 1:
        return spec["preset"]
    parts = [str(spec.get("preset", spec.get("type", "p")))]
    if spec.get("type") == "molecule" and "preset" not in spec:
        parts.append(str(spec.get("name", "H2")))  # the molecule is the problem's identity
    for k in sorted(spec):
        if k in ("type", "preset", "name", "integrals"):  # integrals: where a molecule is read from, not what it is
            continue
        if k in NESTED:  # explicit graph / positions: a short content hash keeps the run id readable
            if k == "pos":
                continue  # drawing positions do not change the problem
            h = hashlib.sha1(str([list(e) for e in spec[k]]).encode()).hexdigest()[:8]
            parts.append(("g" if k == "edges" else k[0]) + h)
            continue
        if k in FLAT:
            parts.append(k[0] + hashlib.sha1(str(spec[k]).encode()).hexdigest()[:8])
            continue
        parts.append(f"{k}{spec[k]}")
    return "_".join(parts).replace(" ", "")


def method_id(m):
    """label (or the method name) + the non-seed parameters, e.g. adapt_qaoa[poolcity]."""
    skip = {"seed", "pool_filter"} if m.get("label") else {"seed"}
    ps = "_".join(f"{k}{v}" for k, v in sorted(m["params"].items()) if k not in skip)
    return (m.get("label") or m["name"]) + (f"[{ps}]" if ps else "")


def check_seed(spec, policy):
    s = spec.get("seed")
    if s is None or policy is None:
        return True
    lo, hi = SEEDS[policy]
    return lo <= int(s) <= hi


def safe_id(s):
    s = s.replace("/", "_").replace(" ", "").replace(":", "").replace("'", "")
    if len(s) > 180:
        s = s[:150] + "-" + hashlib.sha1(s.encode()).hexdigest()[:10]
    return s


def optimizer_ids(opts):
    """Name of every optimiser for the run ids. The same optimiser with other settings gets those settings added, e.g.
    sgd[lr0.1]; an optimiser that appears once keeps its plain name."""
    out = []
    for o in opts:
        same = [x for x in opts if x["name"] == o["name"]]
        keys = [k for k in sorted({k for x in same for k in x}) if len({str(x.get(k)) for x in same}) > 1]
        out.append(o["name"] + ("[" + "_".join(f"{k}{o.get(k)}" for k in keys) + "]" if keys else ""))
    return out


def expand(cfg):
    """-> (runs, skipped). A run = {run_id, problem, method, optimizer}; skipped = (problem, method, reason)."""
    from hpcqc.methods.registry import compatible, load_methods, make_policy
    from hpcqc.problems.base import problem_traits

    reg = load_methods()
    runs, skipped, cache = [], [], {}
    blocks = cfg.get("blocks") or [{"problems": cfg["problems"], "methods": cfg["methods"]}]
    elsewhere = cfg.get("backend", {}).get("engine", "numpy") != "numpy"
    for blk in blocks:
        probs = expand_problems(blk["problems"])
        meths = expand_methods(blk["methods"])
        for m in meths:  # fail early on parameter typos
            make_policy(m["name"], **m["params"])
        for ps in probs:
            if not check_seed(ps, cfg.get("seeds_policy")) and "preset" not in ps:
                raise ConfigError(f"seed {ps.get('seed')} violates seeds_policy {cfg.get('seeds_policy')}")
            pid = problem_id(ps)
            key = json.dumps(ps, sort_keys=True)
            if key not in cache:
                cache[key] = problem_traits(ps)
            pr = cache[key]
            for m in meths:
                spec = reg[m["name"]]
                ok, why = compatible(spec, pr)
                if ok and elsewhere and pr.kind == "feasible":
                    ok, why = False, "PennyLane cannot hold valid tours only: this short form has no qubits"
                if not ok:
                    skipped.append((pid, method_id(m), why))
                    continue
                needs_opt = spec.uses_optimizer
                opts = cfg["optimizers"] if needs_opt else [{"name": "none"}]
                for opt, oid in zip(opts, optimizer_ids(opts)):
                    sd = m["params"].get("seed", 0)
                    rid = f"{cfg['name']}-{pid}-{method_id(m)}-{oid}-s{sd}"
                    run = {"run_id": safe_id(rid), "problem": ps, "method": m, "optimizer": opt}
                    if "budget" in blk:
                        run["B"] = blk["budget"].get("B")
                    runs.append(run)
    seen = set()
    for r in runs:
        if r["run_id"] in seen:
            raise ConfigError(f"duplicate run id {r['run_id']} (give the method entries a label)")
        seen.add(r["run_id"])
    return runs, skipped


def shard(runs, spec):
    """--shard i/N: every N-th run starting at i (deterministic, disjoint, complete)."""
    if not spec:
        return runs
    i, n = (int(x) for x in spec.split("/"))
    return [r for k, r in enumerate(runs) if k % n == i]


def output_dir(cfg) -> str:
    return paths.resolve(cfg["output"]["dir"].format(name=cfg["name"]))
