"""Execute experiment runs: one expanded run (`run_one`) or a whole config (`run_config`).

What to run comes from `hpcqc.experiments.config` (load, validate, expand); this module only executes: it builds the
problem, the policy, the engine, the DLA tracker and the logger, runs the policy loop (`hpcqc.core.policy.grow`), and
writes one JSON per run (plus a trace log and, at the end, the standard figures).
"""

from __future__ import annotations

import os
import time
import traceback

import numpy as np

from hpcqc.experiments.config import ConfigError, expand, load_config, output_dir, shard


def run_one(run, cfg, verbosity=None, out_dir=None, problem=None):
    """Execute one expanded run. Returns the result dict (also written as JSON)."""
    from hpcqc.core.budget import BudgetCounter
    from hpcqc.core.policy import Ctx, grow
    from hpcqc.dla import AlgebraTracker
    from hpcqc.experiments.logger import RunLogger
    from hpcqc.experiments.trace import Trace
    from hpcqc.methods.registry import make_policy
    from hpcqc.problems import make_problem

    pr = problem or make_problem(run["problem"])
    m = run["method"]
    pol = make_policy(m["name"], **m["params"])
    out_dir = out_dir or output_dir(cfg)
    path = os.path.join(out_dir, run["run_id"] + ".json") if out_dir else None
    v = cfg["trace"]["verbosity"] if verbosity is None else verbosity
    tfile = os.path.join(out_dir, "traces", run["run_id"] + ".log") if (out_dir and cfg["trace"].get("file")) else None
    if tfile:
        os.makedirs(os.path.dirname(tfile), exist_ok=True)
    trace = Trace(v, tag=f"{m['name']}|{pr.name}", file=tfile)
    dcfg = cfg["diagnostics"]["dla"]
    engine = _engine(cfg["backend"])
    ctx = Ctx(
        pr,
        engine=engine,
        budget=BudgetCounter(run.get("B", cfg["budget"].get("B"))),
        trace=trace,
        opt_spec=None if run["optimizer"]["name"] == "none" else run["optimizer"],
        rng=np.random.default_rng(m["params"].get("seed", 0)),
        diagnostics={
            "metric_rank": cfg["diagnostics"].get("metric_rank", True),
            "dla_wait_at_end_s": dcfg.get("wait_at_end_s", 0.0),
            "max_wall_s": cfg["budget"].get("max_wall_s"),
        },
    )
    ncfg = cfg["diagnostics"].get("noise") or {}
    if ncfg.get("enabled"):
        from hpcqc.diagnostics.noise import make_evaluator

        ctx.diag["noise"], ctx.diag["noise_every_step"] = make_evaluator(pr, ncfg), bool(ncfg.get("every_step"))
    if dcfg.get("enabled", True):
        hint = pol.hint_generators(ctx)
        ctx.tracker = AlgebraTracker(
            pr,
            spaces=tuple(dcfg.get("spaces", ["auto"])),
            backend=dcfg.get("backend", "auto"),
            time_cap_s=dcfg.get("time_cap_s", 30),
            dim_cap=dcfg.get("dim_cap", 20000),
            mem_cap_gb=dcfg.get("mem_cap_gb", 8),
            draws=tuple(dcfg.get("draws", [0])),
            worker=dcfg.get("worker", False),
            rule=_rule(pol),
            hint_gens=hint,
            gpu_switch=m["name"] not in DLA_METHODS,
        )
    mon = None
    if cfg["diagnostics"].get("monitor", {}).get("enabled"):
        from hpcqc.experiments.monitor import Monitor

        mon = Monitor(cfg["diagnostics"]["monitor"].get("interval_s", 0.5)).start()
    ctx.monitor = mon
    header = {
        "problem": pr.summary(),
        "problem_spec": run["problem"],
        "method": {**pol.describe(), "reference": pol.spec.reference, "code_source": pol.spec.code_source},
        "optimizer": run["optimizer"],
        "backend": {**cfg["backend"], **_device_used(cfg["backend"], pr)},
        "budget_B": run.get("B", cfg["budget"].get("B")),
        "config_name": cfg["name"],
        "trace_file": tfile,
    }
    ctx.logger = RunLogger(path, run["run_id"], header, partial=bool(cfg["output"].get("partial")))
    events = None
    if out_dir and cfg["output"].get("events", True):
        from hpcqc.experiments.live import EventStream, live_path

        events = EventStream(live_path(out_dir, run["run_id"]), run["run_id"], pol)
        events.start(header, pr)
        ctx.logger.events = events
    trace.policy = pol
    if v >= 1:
        trace.out(f"=== {run['run_id']}  ({pol.spec.doc})")
    if v >= 2:
        from hpcqc.experiments.teach import intro

        for ln in intro(pol, pr):
            trace.out(ln, 2)
    from hpcqc.core.gpulock import GpuLock

    card = GpuLock()  # a state vector on the GPU holds the card, so that no closure of another run moves onto it
    if header["backend"].get("device_used") == "gpu":
        card.try_acquire()
    t0 = time.time()
    try:
        grow(pol, ctx)
    except BaseException:
        if events is not None:
            events.error()
        raise
    finally:
        card.release()
    res = ctx.logger.as_dict()
    res["final"]["total_wall_s"] = round(time.time() - t0, 3)
    from hpcqc.sim import device

    if device.FALLBACKS:  # auto mode hit a full GPU and continued on the CPU (sim/device.py)
        res["final"]["device_fallback"] = list(device.FALLBACKS)
    return res


def _rule(pol):
    """Which operators count as generators of the ansatz algebra for this method (written into every result)."""
    return getattr(pol, "dla_rule", None) or (
        "gate-level: rotations conjugated through later Clifford gates (plan 4.6)" if pol.family == 4 else ""
    )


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

        return PennyLaneEngine(
            device=backend.get("device", "default.qubit"), interface=backend.get("interface", "autograd")
        )
    raise ValueError(eng)


def _worker(args):
    run, cfg, out_dir = args
    try:
        run_one(run, cfg, verbosity=0, out_dir=out_dir)
        return run["run_id"], None
    except Exception:
        return run["run_id"], traceback.format_exc()


def _child(q, args, shares_gpu):
    """Body of one run process (module level: spawned children on Windows and macOS import it by name)."""
    if shares_gpu:  # cap each memory pool (8 GB card)
        os.environ.setdefault("CUPY_GPU_MEMORY_LIMIT", str(3 * 2**30))
    q.put(_worker(args))


# these methods read the DLA while they choose operators (trial closures): they stay on the CPU
DLA_METHODS = {"adapt_dla_weight", "adapt_dla_capped", "adapt_algebra_aware", "adapt_sat_reuse", "adapt_sat_feedback",
               "algebraic_prune"}  # fmt: skip
DEFAULT_JOBS = 20  # runs at a time on the laptop (22 cores; author, 2026-12-16): leaves 2 for the desktop
GPU_PARALLEL = 2  # GPU runs at a time with backend.sequential: false; 6 at once crashed the laptop's GPU driver


def default_jobs() -> int:
    return max(1, min(DEFAULT_JOBS, os.cpu_count() or 1))


def uses_gpu(run, cfg) -> bool:
    """Will this run open the GPU? Decided from the problem size, without touching CUDA: the runs are forked from
    this process, and a child of a CUDA parent cannot use the card."""
    import importlib.util

    from hpcqc.experiments.estimate import estimate
    from hpcqc.sim import device

    if importlib.util.find_spec("cupy") is None:
        return False
    b, dla = cfg["backend"], cfg["diagnostics"]["dla"]
    if dla.get("enabled", True) and dla.get("backend") == "gpu":
        return True
    if b.get("engine", "numpy") != "numpy":
        return "gpu" in str(b.get("device", ""))
    if b.get("device", "auto") != "auto":
        return b["device"] == "gpu"
    try:
        e = estimate(run["method"]["name"], run["problem"], run["method"]["params"])
    except Exception:  # noqa: BLE001 - unknown size: assume it does, so that the card is never shared by accident
        return True
    from hpcqc.methods.registry import get

    if get(run["method"]["name"]).family == 4:  # outer search: trains on the GPU unless told otherwise
        return bool(e.get("gpu"))
    return (e.get("d") or 0) >= (b.get("gpu_min_dim") or device._MIN_DIM)


def _parallel(runs, cfg, out_dir, jobs):
    """Run up to `jobs` runs at a time, each in its own NON-daemonic forked process. Runs that use the GPU go one
    at a time (backend.sequential, the default) or at most GPU_PARALLEL at a time; CPU runs fill the other slots.

    multiprocessing.Pool workers are daemonic and may not start children, so every run with the DLA worker process
    (diagnostics.dla.worker: true) failed under --jobs > 1 ("daemonic processes are not allowed to have children";
    found in probe P3). A child that dies without reporting (OOM kill, segfault) is reported as a failure."""
    import queue as _q

    from hpcqc.core import procs

    ctx = procs.context()
    q = ctx.Queue()
    pending = list(runs)
    active = {}
    gpu = {r["run_id"] for r in runs if uses_gpu(r, cfg)}
    gpu_max = 1 if cfg["backend"].get("sequential", True) else GPU_PARALLEL

    def next_run():
        """The first waiting run that may start now (a GPU run waits for the card, CPU runs overtake it)."""
        free = sum(rid in gpu for rid in active) < gpu_max
        return next((i for i, r in enumerate(pending) if free or r["run_id"] not in gpu), None)

    while pending or active:
        while pending and len(active) < jobs and (i := next_run()) is not None:
            r = pending.pop(i)
            p = ctx.Process(
                target=_child, args=(q, (r, cfg, out_dir), gpu_max > 1 and r["run_id"] in gpu), daemon=False
            )
            p.start()
            active[r["run_id"]] = p
        try:
            rid, err = q.get(timeout=5)
        except _q.Empty:
            for rid, p in list(active.items()):
                if p.exitcode is not None:  # died without reporting
                    p.join(1)
                    try:  # it may have reported just before exiting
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


def engine_factor(cfg) -> float:
    """How many times longer a run takes than with the built-in simulator: 13 to 26 with PennyLane's lightning.qubit and
    6 to 10 qubits, about 20 on average."""
    return 20.0 if cfg["backend"].get("engine", "numpy") == "pennylane" else 1.0


def estimate_runs(runs, cfg):
    """{run_id: estimated worst-case seconds or None} for expanded runs (laptop basis; see `hpcqc estimate`)."""
    from hpcqc.experiments.estimate import estimate, worst_seconds

    dl = cfg["diagnostics"]["dla"]
    out, slower = {}, engine_factor(cfg)
    for r in runs:
        try:
            t = worst_seconds(
                estimate(
                    r["method"]["name"],
                    r["problem"],
                    r["method"]["params"],
                    dl.get("enabled", True),
                    dl.get("time_cap_s", 30),
                )
            )
            out[r["run_id"]] = None if t is None else t * slower
        except Exception:  # noqa: BLE001 - no estimate never blocks a run
            out[r["run_id"]] = None
    return out


def run_config(
    cfg,
    shard_spec=None,
    resume=False,
    jobs=1,
    dry_run=False,
    verbosity=None,
    plots=True,
    max_time=None,
    force=False,
    overrides=None,
    only=None,
):
    from hpcqc.experiments.estimate import fmt_t

    cfg = load_config(cfg, overrides)
    runs, skipped = expand(cfg)
    if only:  # run ids: just these runs of the config
        missing = sorted(set(only) - {r["run_id"] for r in runs})
        if missing:
            raise ConfigError(f"not in this config (it may have changed since): {', '.join(missing)}")
        runs = [r for r in runs if r["run_id"] in set(only)]
    runs = shard(runs, shard_spec)
    out_dir = output_dir(cfg)
    if resume:
        runs = [r for r in runs if not os.path.exists(os.path.join(out_dir, r["run_id"] + ".json"))]
    jobs = max(1, min(jobs or default_jobs(), len(runs)))
    est = estimate_runs(runs, cfg)
    tot = sum(v for v in est.values() if v)
    print(
        f"{len(runs)} runs; estimated {fmt_t(tot)} single-core in total, {fmt_t(tot / max(jobs, 1))} with --jobs {jobs} "  # noqa: E501
        f"(laptop; `hpcqc estimate --help` for the basis)"
    )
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
        how = "one after another" if cfg["backend"].get("sequential", True) else f"up to {GPU_PARALLEL} at a time"
        print(f"up to {jobs} runs at a time; GPU runs {how}", flush=True)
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
    if errors:  # keep every traceback next to the results
        with open(os.path.join(out_dir, "errors.log"), "a", encoding="utf-8") as f:
            for rid, err in errors:
                f.write(f"=== {rid} ({time.strftime('%Y-%m-%d %H:%M:%S')})\n{err}\n")
    if plots and cfg["output"].get("plots", True):
        try:
            from hpcqc.analysis.figures import make_figures

            for p in make_figures([out_dir], out_dir=os.path.join(out_dir, "figures")):
                print("figure:", p)
        except Exception as e:  # pragma: no cover
            print("plotting failed:", e)
    return runs, errors
