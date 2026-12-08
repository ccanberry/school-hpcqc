"""YAML -> expanded run list -> execution (plan 4.9).

Expansion: problems x method parameter combinations x optimisers x method seeds (list-valued fields expand as a
Cartesian product inside an entry). Incompatible (method, problem) pairs are skipped and listed in --dry-run.
Run id: {name}-{problem}-{method_id}-{optimizer}-s{seed}. One JSON per run in output.dir.
Blocks: instead of one top-level problems x methods product, `blocks: [{problems: [...], methods: [...]}, ...]`
expands each block separately (different arms per problem family in one config, e.g. spec E1).
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import os
import time
import traceback

import numpy as np
import yaml

from hpcqc.conventions import SEEDS

DEFAULT_CFG = {
    "name": "run", "seeds_policy": "learn", "problems": [], "methods": [],
    "optimizers": [{"name": "bfgs", "gtol": 1e-5, "maxiter": 500}],
    "backend": {"engine": "numpy", "device": "auto"}, "budget": {"B": None},
    "diagnostics": {"dla": {"enabled": True, "spaces": ["auto"], "backend": "auto", "time_cap_s": 30,
                            "dim_cap": 20000, "mem_cap_gb": 8, "worker": False, "draws": [0]},
                    "metric_rank": True, "monitor": {"enabled": False, "interval_s": 0.5}},
    "trace": {"verbosity": 1, "file": True},
    "output": {"dir": "results/{name}", "plots": True},
}


def deep_update(a, b):
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path_or_dict):
    cfg = path_or_dict
    if isinstance(path_or_dict, str):
        with open(path_or_dict) as f:
            cfg = yaml.safe_load(f)
    return deep_update(DEFAULT_CFG, cfg)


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
        for p in _expand(e, keys_skip=("preset",)):
            out.append(p)
    return out


def expand_methods(entries):
    out = []
    for e in entries:
        e = dict(e)
        params = e.get("params", {}) or {}
        seeds = e.get("seeds", [None])
        for pc in _expand(params):
            for sd in (seeds if isinstance(seeds, list) else [seeds]):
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
        parts.append(str(spec.get("name", "H2")))       # the molecule is the problem's identity
    for k in sorted(spec):
        if k in ("type", "preset", "name"):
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


def expand(cfg):
    from hpcqc.policy import REGISTRY, load_methods, compatible
    from hpcqc.problems import make_problem
    load_methods()
    runs, skipped = [], []
    cache = {}
    blocks = cfg.get("blocks") or [{"problems": cfg["problems"], "methods": cfg["methods"]}]
    for blk in blocks:
        _expand_block(cfg, blk, cache, runs, skipped, REGISTRY, compatible, make_problem)
    seen = set()
    for r in runs:
        if r["run_id"] in seen:
            raise ValueError(f"duplicate run id {r['run_id']} (give the method entries a label)")
        seen.add(r["run_id"])
    return runs, skipped


def _expand_block(cfg, blk, cache, runs, skipped, REGISTRY, compatible, make_problem):
    probs = expand_problems(blk["problems"])
    meths = expand_methods(blk["methods"])
    from hpcqc.policy import make_policy
    for m in meths:                       # fail early on parameter typos
        make_policy(m["name"], **m["params"])
    for ps in probs:
        if not check_seed(ps, cfg.get("seeds_policy")) and "preset" not in ps:
            raise ValueError(f"seed {ps.get('seed')} violates seeds_policy {cfg.get('seeds_policy')}")
        pid = problem_id(ps)
        key = json.dumps(ps, sort_keys=True)
        if key not in cache:
            cache[key] = make_problem(ps)
        pr = cache[key]
        for m in meths:
            spec = REGISTRY[m["name"]]
            ok, why = compatible(spec, pr)
            if not ok:
                skipped.append((pid, method_id(m), why))
                continue
            needs_opt = spec.family not in (3, 4) and m["name"] not in ()
            for opt in (cfg["optimizers"] if needs_opt else [{"name": "none"}]):
                sd = m["params"].get("seed", 0)
                rid = f"{cfg['name']}-{pid}-{method_id(m)}-{opt['name']}-s{sd}"
                runs.append({"run_id": _safe(rid), "problem": ps, "method": m, "optimizer": opt})


def _safe(s):
    s = s.replace("/", "_").replace(" ", "").replace(":", "").replace("'", "")
    if len(s) > 180:
        s = s[:150] + "-" + hashlib.sha1(s.encode()).hexdigest()[:10]
    return s


def shard(runs, spec):
    if not spec:
        return runs
    i, n = (int(x) for x in spec.split("/"))
    return [r for k, r in enumerate(runs) if k % n == i]


def run_one(run, cfg, verbosity=None, out_dir=None, problem=None):
    """Execute one expanded run. Returns the result dict (also written as JSON)."""
    from hpcqc.budget import BudgetCounter
    from hpcqc.diagnostics.dla import AlgebraTracker
    from hpcqc.logger import RunLogger
    from hpcqc.policy import Ctx, grow, make_policy
    from hpcqc.problems import make_problem
    from hpcqc.trace import Trace
    pr = problem or make_problem(run["problem"])
    m = run["method"]
    pol = make_policy(m["name"], **m["params"])
    out_dir = out_dir or cfg["output"]["dir"].format(name=cfg["name"])
    path = os.path.join(out_dir, run["run_id"] + ".json") if out_dir else None
    v = cfg["trace"]["verbosity"] if verbosity is None else verbosity
    tfile = os.path.join(out_dir, "traces", run["run_id"] + ".log") if (out_dir and cfg["trace"].get("file")) else None
    if tfile:
        os.makedirs(os.path.dirname(tfile), exist_ok=True)
    trace = Trace(v, tag=f"{m['name']}|{pr.name}", file=tfile)
    dcfg = cfg["diagnostics"]["dla"]
    engine = _engine(cfg["backend"])
    ctx = Ctx(pr, engine=engine, budget=BudgetCounter(cfg["budget"].get("B")), trace=trace,
              opt_spec=None if run["optimizer"]["name"] == "none" else run["optimizer"],
              rng=np.random.default_rng(m["params"].get("seed", 0)),
              diagnostics={"metric_rank": cfg["diagnostics"].get("metric_rank", True),
                           "dla_wait_at_end_s": dcfg.get("wait_at_end_s", 0.0),
                           "max_wall_s": cfg["budget"].get("max_wall_s")})
    if dcfg.get("enabled", True):
        hint = pol.hint_generators(ctx)
        ctx.tracker = AlgebraTracker(pr, spaces=tuple(dcfg.get("spaces", ["auto"])), backend=dcfg.get("backend", "auto"),
                                     time_cap_s=dcfg.get("time_cap_s", 30), dim_cap=dcfg.get("dim_cap", 20000),
                                     mem_cap_gb=dcfg.get("mem_cap_gb", 8), draws=tuple(dcfg.get("draws", [0])),
                                     worker=dcfg.get("worker", False), rule=_rule(pol), hint_gens=hint)
    mon = None
    if cfg["diagnostics"].get("monitor", {}).get("enabled"):
        from hpcqc.monitor import Monitor
        mon = Monitor(cfg["diagnostics"]["monitor"].get("interval_s", 0.5)).start()
    ctx.monitor = mon
    header = {"problem": pr.summary(), "problem_spec": run["problem"], "method": {**pol.describe(),
              "reference": pol.spec.reference, "code_source": pol.spec.code_source},
              "optimizer": run["optimizer"], "backend": {**cfg["backend"], **_device_used(cfg["backend"], pr)}, "budget_B": cfg["budget"].get("B"),
              "config_name": cfg["name"], "trace_file": tfile}
    ctx.logger = RunLogger(path, run["run_id"], header, partial=bool(cfg["output"].get("partial")))
    if v >= 1:
        trace.out(f"=== {run['run_id']}  ({pol.spec.doc})")
    t0 = time.time()
    grow(pol, ctx)
    res = ctx.logger.as_dict()
    res["final"]["total_wall_s"] = round(time.time() - t0, 3)
    return res


def _rule(pol):
    fam = pol.family
    if pol.name in ("qaoa", "qaoa_layerwise", "falqon", "fqa", "fqa_multi", "fqa_pool", "falqon_c"):
        return "fixed set {H_C, mixer(s)} (spec 8.1)"
    if pol.name in ("hea_vqe", "vans") or fam == 4:
        return "gate-level: rotations conjugated through later Clifford gates (plan 4.6)"
    if pol.name == "pect":
        return "gates with active or nonzero parameters"
    if pol.name == "quantum_dropout":
        return "each distinct thinned H_C is a generator"
    return "{H_C (if cost layer)} + distinct selected operators; removed with the last copy (spec 8.1)"


def _device_used(backend, pr):
    if backend.get("engine", "numpy") != "numpy":
        return {}
    from hpcqc.sim import device
    return {"device_used": device.describe(pr.d)}


def _engine(backend):
    eng = backend.get("engine", "numpy")
    if eng == "numpy":
        from hpcqc.sim import device, numpy_sv
        device.configure(backend.get("device", "auto"), backend.get("gpu_min_dim"))
        return numpy_sv
    if eng == "pennylane":
        from hpcqc.sim.pennylane_backend import PennyLaneEngine
        return PennyLaneEngine(device=backend.get("device", "default.qubit"),
                               interface=backend.get("interface", "autograd"))
    raise ValueError(eng)


def _worker(args):
    run, cfg, out_dir = args
    try:
        run_one(run, cfg, verbosity=0, out_dir=out_dir)
        return run["run_id"], None
    except Exception:
        return run["run_id"], traceback.format_exc()


def _parallel(runs, cfg, out_dir, jobs):
    """Run up to `jobs` runs at a time, each in its own NON-daemonic forked process.

    multiprocessing.Pool workers are daemonic and may not start children, so every run with the DLA worker process
    (diagnostics.dla.worker: true) failed under --jobs > 1 ("daemonic processes are not allowed to have children";
    found in probe P3). A child that dies without reporting (OOM kill, segfault) is reported as a failure."""
    import multiprocessing as mp
    import queue as _q
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    pending = list(runs)
    active = {}

    def target(r):
        q.put(_worker((r, cfg, out_dir)))

    while pending or active:
        while pending and len(active) < jobs:
            r = pending.pop(0)
            p = ctx.Process(target=target, args=(r,), daemon=False)
            p.start()
            active[r["run_id"]] = p
        try:
            rid, err = q.get(timeout=5)
        except _q.Empty:
            for rid, p in list(active.items()):
                if p.exitcode is not None:          # died without reporting
                    p.join(1)
                    try:                            # it may have reported just before exiting
                        rid2, err2 = q.get_nowait()
                        active.pop(rid2).join(1)
                        yield rid2, err2
                        break
                    except _q.Empty:
                        pass
                    active.pop(rid)
                    yield rid, f"run process exited with code {p.exitcode} without a result (killed / crashed)"
                    break
            continue
        active.pop(rid).join(5)
        yield rid, err


def _estimates(runs, cfg):
    from hpcqc.estimate import estimate, worst_seconds
    dl = cfg["diagnostics"]["dla"]
    out = {}
    for r in runs:
        try:
            out[r["run_id"]] = worst_seconds(estimate(r["method"]["name"], r["problem"], r["method"]["params"],
                                                      dl.get("enabled", True), dl.get("time_cap_s", 30)))
        except Exception:                                   # noqa: BLE001 - no estimate never blocks a run
            out[r["run_id"]] = None
    return out


def run_config(cfg, shard_spec=None, resume=False, jobs=1, dry_run=False, verbosity=None, plots=True, max_time=None,
               force=False):
    from hpcqc.estimate import fmt_t
    cfg = load_config(cfg)
    runs, skipped = expand(cfg)
    runs = shard(runs, shard_spec)
    out_dir = cfg["output"]["dir"].format(name=cfg["name"])
    if resume:
        runs = [r for r in runs if not os.path.exists(os.path.join(out_dir, r["run_id"] + ".json"))]
    est = _estimates(runs, cfg)
    tot = sum(v for v in est.values() if v)
    print(f"{len(runs)} runs; estimated {fmt_t(tot)} single-core in total, {fmt_t(tot / max(jobs, 1))} with --jobs {jobs} "
          f"(laptop; `hpcqc estimate --help` for the basis)")
    too_long = [r for r in runs if max_time and (est.get(r["run_id"]) or 0) > max_time]
    if dry_run:
        print(f"({len(skipped)} skipped as incompatible)")
        for r in runs:
            v = est.get(r["run_id"])
            flag = "  > --max-time" if r in too_long else ""
            print(f"   {fmt_t(v) if v else '?':>10s}  {r['run_id']}{flag}")
        for s in skipped:
            print("   skip", s)
        return runs, skipped
    if too_long and not force:
        print(f"not starting {len(too_long)} run(s) estimated above --max-time {max_time:.0f} s (use --force):")
        for r in too_long:
            print(f"   {fmt_t(est[r['run_id']]):>10s}  {r['run_id']}")
        runs = [r for r in runs if r not in too_long]
    os.makedirs(out_dir, exist_ok=True)
    errors = []
    if jobs > 1:
        for rid, err in _parallel(runs, cfg, out_dir, jobs):
                print(("FAIL " if err else "done ") + rid, flush=True)
                if err:
                    errors.append((rid, err))
                    print(err[-1500:], flush=True)
    else:
        for r in runs:
            try:
                run_one(r, cfg, verbosity=verbosity, out_dir=out_dir)
            except Exception:
                errors.append((r["run_id"], traceback.format_exc()))
                print("FAIL", r["run_id"], errors[-1][1][-1500:], flush=True)
    if errors:                                           # keep every traceback next to the results
        with open(os.path.join(out_dir, "errors.log"), "a") as f:
            for rid, err in errors:
                f.write(f"=== {rid} ({time.strftime('%Y-%m-%d %H:%M:%S')})\n{err}\n")
    if plots and cfg["output"].get("plots", True):
        try:
            from hpcqc.figures import make_figures
            for p in make_figures([out_dir], out_dir=os.path.join(out_dir, "figures")):
                print("figure:", p)
        except Exception as e:  # pragma: no cover
            print("plotting failed:", e)
    return runs, errors
