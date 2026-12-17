"""Add dim(DLA) to finished runs that were made without it: `hpcqc add-dla results/my_experiment`.

Nothing is simulated again. The operators the method added at each step are stored in the run JSON; the exact closure
(the same code as during a run) is computed for the growing set of them, and the result is written into the same JSON,
exactly where a run with the logger on would have put it. Energies, angles and budgets are not touched. Open pages of
the GUI draw the curve while it is computed (every step is also written to the run's live file at once).

Which operators belong to which step
    runs made since 2026-12-16   stored per step ("gens_added" / "gens_removed"): every method
    older runs                   read from the final circuit and the number of parameters per step. That is only
                                 possible if operators were never removed and the circuit has no fixed gates; the count
                                 is checked against the stored number of distinct operators at every step. Other runs
                                 are left alone, with the reason.

  hpcqc add-dla results/my_experiment                 the runs that have no dim(DLA) yet
  hpcqc add-dla results/my_experiment --redo          also steps that ended as a lower bound (give them more time:
                                                      --time-cap 600)
  hpcqc add-dla results/a/run.json results/b --dry-run
"""

from __future__ import annotations

import glob
import json
import os
import time

FINAL = ("exact", "saturated")


class CannotAdd(Exception):
    """This run does not store what is needed; the message says why."""


# ------------------------------------------------------------------ which operators at which step


def operators_per_step(run: dict) -> list[tuple[list[str], list[str]]]:
    """[(names added, names removed)] for every stored step."""
    steps = run["steps"]
    if all("gens_added" in s for s in steps):
        return [(s["gens_added"], s["gens_removed"]) for s in steps]
    ops = (run.get("circuit") or {}).get("ops")
    if not ops:
        raise CannotAdd("the run stores no circuit")
    if any(o["param"] is None for o in ops):
        raise CannotAdd("gate-level circuit: an old run of this kind does not store its operators per step")
    n = [s["n_params"] for s in steps]
    if any(s.get("prune") for s in steps) or any(a > b for a, b in zip(n, n[1:])):
        raise CannotAdd("the method removed operators, and old runs do not store which")
    out, seen = [], set()
    for s in steps:
        now = {o["gen"]: None for o in ops if o["param"] < s["n_params"]}  # in circuit order, without repeats
        if len(now) != s.get("n_generators", len(now)):
            raise CannotAdd(
                f"step {s['step']} stores {s['n_generators']} distinct operators, the circuit gives {len(now)}"
            )
        out.append(([g for g in now if g not in seen], []))
        seen |= set(now)
    return out


def _operators(problem, policy, names: set[str]) -> dict:
    """The operator objects by name: what the method may use first, then everything else the problem knows."""
    from hpcqc.core.policy import Ctx

    found: dict = {}

    def take(gens):
        for g in gens:
            for x in (g, *((getattr(g, "meta", None) or {}).get("qes") or [])):
                if x.name in names:
                    found.setdefault(x.name, x)

    try:
        take(policy.hint_generators(Ctx(problem)))
    except Exception:  # noqa: BLE001 - some methods need a started state; the pools below usually have the operators
        pass
    take(g for g in (getattr(problem, "HC", None), problem.H, problem.mixer) if g is not None)
    take(g for g in (getattr(problem, "parts", None) or {}).values() if hasattr(g, "gfp"))
    for pool in problem.pools:
        if names <= set(found):
            break
        try:
            take(problem.pool(pool))
        except Exception:  # noqa: BLE001 - a pool that does not exist for this problem
            continue
    missing = sorted(names - set(found))
    if missing:
        raise CannotAdd(
            f"operator {missing[0]!r} cannot be rebuilt from its name"
            + (f" (and {len(missing) - 1} more)" if len(missing) > 1 else "")
        )
    return found


# ------------------------------------------------------------------ one run


def needs(run: dict, redo: bool = False) -> bool:
    st = [(s.get("dla") or {}).get("status") for s in run["steps"]]
    return any(x is None for x in st) or (redo and any(not str(x).startswith(FINAL) for x in st))


def compute(run: dict, time_cap_s=60.0, dim_cap=20000, mem_cap_gb=4.0, device="auto", log=None) -> list[dict]:
    """One DLA record per stored step (the same fields as during a run)."""
    from hpcqc.dla import AlgebraTracker
    from hpcqc.experiments.logger import _clean
    from hpcqc.experiments.runner import _rule
    from hpcqc.methods.registry import make_policy
    from hpcqc.problems import make_problem

    plan = operators_per_step(run)
    m = run["method"]
    pol = make_policy(m["name"], **{k: v for k, v in (m.get("params") or {}).items() if k in _params(m["name"])})
    problem = make_problem(run["problem_spec"])
    gens = _operators(problem, pol, {g for add, _ in plan for g in add})
    tr = AlgebraTracker(
        problem,
        backend=device,
        time_cap_s=time_cap_s,
        dim_cap=dim_cap,
        mem_cap_gb=mem_cap_gb,
        rule=_rule(pol),
        hint_gens=list(gens.values()),
        gpu_switch=device == "auto",
    )
    out, low, open_steps = [], 0, 0
    try:
        for s, (add, rem) in zip(run["steps"], plan):
            r = None
            if rem:
                low = open_steps = 0
            for g in rem:
                r = tr.remove(g)
            for g in add:
                if open_steps >= 3:  # three steps in a row did not finish: it only grows, keep the bound
                    r = {"dim": None, "lower_bound": low, "status": "abandoned", "seconds": 0.0}
                    break
                r = tr.add(g, gens[g])
            r = _clean(r if r is not None else tr.current() if open_steps < 3 else out[-1])
            if r["status"] not in (*FINAL, "skipped"):
                low = r["lower_bound"] = max(low, r["lower_bound"] or 0)
                open_steps += bool(add)
            elif add:
                open_steps = 0
            r["offline"] = True
            out.append(r)
            if log:
                log(s["step"], r)
    finally:
        tr.close()
    return out


def _params(name):
    from hpcqc.methods.registry import get

    return set(get(name).params)


def _tell_page(live: str, steps: list, dla: list):
    """One more event in the run's live file (runs without a live file: the page reads the JSON again)."""
    if os.path.exists(live):
        with open(live, "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "type": "dla", "steps": steps, "dla": dla}) + "\n")


def add_to_file(path: str, redo=False, log=None, **kw) -> dict:
    """Compute and store. Returns {"status": added | has it | cannot | failed, ...}. The file is replaced in one go,
    and only if nobody changed it meanwhile."""
    with open(path, encoding="utf-8") as f:
        run = json.load(f)
    if not (isinstance(run, dict) and run.get("steps") and "method" in run and "problem_spec" in run):
        return {"status": "cannot", "why": "not a finished run"}
    if not needs(run, redo):
        return {"status": "has it"}
    stamp = os.stat(path).st_mtime_ns
    t0 = time.time()
    live = os.path.join(os.path.dirname(path), "live", run["run_id"] + ".jsonl")
    exact = {s["step"] for s in run["steps"] if str((s.get("dla") or {}).get("status")).startswith(FINAL)}

    def step_done(step, r):
        if step not in exact:
            _tell_page(live, [step], [r])
        if log:
            log(step, r)

    try:
        dla = compute(run, log=step_done, **kw)
    except CannotAdd as e:
        return {"status": "cannot", "why": str(e)}
    old = [s.get("dla") or {} for s in run["steps"]]
    for s, o, d in zip(run["steps"], old, dla):
        if not str(o.get("status")).startswith(FINAL):  # an exact value from the run itself stays
            s["dla"] = d
    run["final"]["dla_final"] = run["steps"][-1]["dla"]
    run["dla_generator_rule"] = dla[-1].get("rule") or run.get("dla_generator_rule")
    run["dla_offline"] = {"computed": time.strftime("%Y-%m-%dT%H:%M:%S"), "seconds": round(time.time() - t0, 1), **kw}
    if os.stat(path).st_mtime_ns != stamp:
        return {"status": "failed", "why": "the file changed while dim(DLA) was computed"}
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(run, f, indent=1)
    os.replace(tmp, path)
    _tell_page(live, [s["step"] for s in run["steps"]], [s["dla"] for s in run["steps"]])
    n = sum(s["dla"]["status"].startswith(FINAL) for s in run["steps"])
    last = run["steps"][-1]["dla"]
    return {
        "status": "added",
        "steps": len(dla),
        "exact": n,
        "dim": last["dim"],
        "lower_bound": last["lower_bound"],
        "seconds": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------ command


def run_files(targets: list[str]) -> list[str]:
    from hpcqc import paths

    out = []
    for t in targets:
        p = paths.resolve(t)
        if os.path.isdir(p):
            fs = glob.glob(os.path.join(p, "**", "*.json"), recursive=True)
            skip = (f"{os.sep}_deleted{os.sep}", f"{os.sep}live{os.sep}", f"{os.sep}figures{os.sep}")
            out += sorted(f for f in fs if not any(x in f[len(p) :] for x in skip))
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise SystemExit(f"{t}: no such file or folder")
    return out


def add_dla_main(a):
    files, todo = run_files(a.targets), []
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                run = json.load(fh)
        except ValueError:
            continue
        if isinstance(run, dict) and run.get("steps") and "method" in run and "problem_spec" in run:
            todo.append((f, run["run_id"], needs(run, a.redo)))
    have = sum(not x[2] for x in todo)
    todo = [x for x in todo if x[2]]
    print(f"{len(todo)} run(s) without a complete dim(DLA), {have} already have it", flush=True)
    if a.dry_run:
        for _, rid, _ in todo:
            print("   ", rid)
        return
    count = {"added": 0, "cannot": 0, "failed": 0}
    kw = dict(redo=a.redo, time_cap_s=a.time_cap, dim_cap=a.dim_cap, mem_cap_gb=a.mem_cap, device=a.device)
    jobs = max(1, min(a.jobs, len(todo)))
    if jobs == 1:
        results = (_one(f, rid, a.v, kw) for f, rid, _ in todo)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        from hpcqc.core import procs

        pool = ProcessPoolExecutor(jobs, mp_context=procs.context())
        results = (f.result() for f in as_completed([pool.submit(_one, f, rid, a.v, kw) for f, rid, _ in todo]))
    for i, (rid, r) in enumerate(results, 1):
        count[r["status"]] = count.get(r["status"], 0) + 1
        if r["status"] == "added":
            d = r["dim"] if r["dim"] is not None else f">= {r['lower_bound']}"
            what = f"dim {d} at the last step, {r['exact']} of {r['steps']} steps exact, {r['seconds']} s"
        else:
            what = r.get("why", "")
        print(f"[{i}/{len(todo)}] {rid}: {r['status']}: {what}", flush=True)
    print(f"done: {count['added']} added, {count['cannot']} not possible, {count['failed']} failed")
    if count["failed"]:
        raise SystemExit(1)


def _one(path, rid, verbose, kw):
    """One run (module level: also the body of a pool process)."""

    def log(step, r):
        if verbose:
            d = r["dim"] if r["dim"] is not None else f">= {r['lower_bound']}"
            t = r["seconds"] + (r.get("block_seconds") or 0)
            print(f"    {rid} step {step}: {d} {r['status']} {t:.1f} s", flush=True)

    try:
        return rid, add_to_file(path, log=log, **kw)
    except Exception as e:  # noqa: BLE001 - one broken run must not stop the others; its file is unchanged
        return rid, {"status": "failed", "why": f"{type(e).__name__}: {e}"}


def add_parser(sub):
    p = sub.add_parser(
        "add-dla",
        help="compute dim(DLA) for finished runs that were made without it",
        description=__doc__,
        formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
    )
    p.add_argument("targets", nargs="+", help="result folders or run JSON files")
    p.add_argument("--redo", action="store_true", help="also recompute steps that are only a lower bound")
    p.add_argument("--time-cap", type=float, default=60, help="seconds per step (default 60)")
    p.add_argument("--dim-cap", type=int, default=20000, help="stop counting at this dimension (default 20000)")
    p.add_argument("--mem-cap", type=float, default=4, help="GB of RAM for the basis (default 4)")
    p.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto", help="auto: CPU, then GPU when slow")
    p.add_argument("--jobs", type=int, default=1, help="runs at a time (default 1; one CPU core each)")
    p.add_argument("--dry-run", action="store_true", help="only list the runs")
    p.add_argument("-v", action="store_true", help="one line per step")
    p.set_defaults(f=add_dla_main)
