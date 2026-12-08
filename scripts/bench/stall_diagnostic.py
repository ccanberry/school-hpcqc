"""Why did adaptive runs stop, and can a pool reach the ground state at all? (ideas doc, step 1)

Part A, stall classification: for every pool-based run JSON in the given result folders, rebuild the final state and
classify the stop with hpcqc.diagnostics.stalls.diagnose (target | eigenstate | algebra | trapped | stationary |
pool | visible).
Part B, pool floors: for problem x pool pairs, the reachable block, the exact algebra on it and the energy floor
(lowest energy any circuit from the pool can reach), before any run.

Usage:
    python scripts/bench/stall_diagnostic.py [--runs results/probe/p3,results/probe/p4,results/probe/p1]
        [--floors default|none] [--jobs 16] [--max-d 1024] [--time-cap 600] [--out reports/generated/stalls]
Writes <out>/stalls.json, <out>/floors.json and <out>/stall_diagnostic.md.
"""

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _env import header  # noqa: E402

FLOOR_CASES = (
    [({"type": "tsp", "encoding": "feasible", "cities": c, "seed": s}, pool, True)
     for c in (4, 5) for s in range(1090, 1100) for pool in ("city", "pos", "adj", "G_all")]
    + [({"type": "tsp", "encoding": "feasible", "cities": 6, "seed": s}, pool, True)
       for s in (1090, 1091) for pool in ("city", "pos")]
    + [({"preset": r}, pool, True) for r in ("ring6", "ring8") for pool in ("x_single", "x_plus")]
    + [({"preset": "maxcut6"}, pool, True) for pool in ("multi_qubit", "x_single", "x_plus")]
    + [({"preset": m}, pool, False) for m in ("h2", "h4", "lih") for pool in ("fermionic", "qubit")]
)  # fmt: skip


def _key(spec, pool, cost):
    return json.dumps([spec, pool, bool(cost)], sort_keys=True)


def _load(path, max_d):
    run = json.load(open(path))
    base = {"file": path, "run_id": run.get("run_id")}
    if "problem_spec" not in run or not (run.get("method") or {}).get("params", {}).get("pool"):
        return base, None, "no pool"
    if run["problem"]["d"] > max_d:
        return base, None, f"d = {run['problem']['d']} > {max_d}"
    p = run["method"]["params"]
    return base, _key(run["problem_spec"], p["pool"], p.get("cost_layer")), None


def _diag(path, info, time_cap):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from hpcqc.diagnostics.stalls import diagnose

    run = json.load(open(path))
    base = {"file": path, "run_id": run.get("run_id")}
    try:
        return {**base, **diagnose(run, time_cap_s=time_cap, info=info)}
    except Exception as e:  # noqa: BLE001
        return {**base, "skipped": f"error: {e!r}"[:300]}


def _floor(case, time_cap):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from hpcqc.diagnostics.stalls import pool_floor

    spec, pool, cost = case
    try:
        return pool_floor(spec, pool, cost, time_cap_s=time_cap)
    except Exception as e:  # noqa: BLE001
        return {"spec": spec, "pool": pool, "skipped": f"error: {e!r}"[:300]}


def _is_floor_case(k):
    return k in {_key(*c) for c in FLOOR_CASES}


def _fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}g}"
    return str(x)


def report(stalls, floors, out):
    L = ["# Stall classification and pool floors", "", f"Generated {time.strftime('%Y-%m-%d %H:%M')} by "
         "scripts/bench/stall_diagnostic.py (definitions: src/hpcqc/diagnostics/stalls.py).", ""]  # fmt: skip
    ok = [r for r in stalls if "wall" in r]
    L += ["## A. Why the runs stopped", "", f"{len(ok)} runs classified, {len(stalls) - len(ok)} skipped.", ""]
    from collections import Counter

    c = Counter(r["wall"] for r in ok)
    L += ["| wall | runs |", "|---|---|"] + [f"| {k} | {v} |" for k, v in c.most_common()] + [""]
    L += ["| run | stop reason | wall | var_rel | f_alg | f_pool | f_layer | block | algebra on block | full | "
          "floor - E0 | E - floor |", "|" + "---|" * 12]  # fmt: skip
    for r in sorted(ok, key=lambda r: (r["wall"], r["run_id"])):
        L.append(
            f"| {r['run_id']} | {r.get('stop_reason')} | **{r['wall']}** | {_fmt(r['var_rel'])}"
            f" | {_fmt(r.get('f_alg'))} | {_fmt(r.get('f_pool'))} | {_fmt(r.get('f_layer'))}"
            f" | {_fmt(r.get('block_size_float'))}"
            f" | {_fmt(r.get('dim_block'))} | {_fmt(r.get('algebra_full_on_block'))}"
            f" | {_fmt(r.get('floor_minus_E0'))} | {_fmt(r.get('E_minus_floor'))} |"
        )
    sk = [r for r in stalls if "wall" not in r]
    if sk:
        c2 = Counter(r["skipped"].split(":")[0] for r in sk)
        L += ["", "Skipped: " + ", ".join(f"{k} ({v})" for k, v in c2.items())]
    L += ["", "## B. Pool floors (before any run)", "",
          "| problem | pool | block (exact / float) | algebra on block | full | floor - E0 | ground state in block |",
          "|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in floors:
        if "skipped" in r:
            L.append(f"| {r['spec']} | {r['pool']} | {r['skipped']} | | | | |")
            continue
        alg = r["dim_block"] if r["dim_block"] is not None else f">= {r.get('dim_block_lb')} ({r['dim_block_status']})"
        L.append(
            f"| {r['problem']} | {r['pool']} | {_fmt(r['block_size'])} / {r['block_size_float']} | {alg}"
            f" | {_fmt(r['algebra_full_on_block'])} | {_fmt(r['floor_minus_E0'])} | {_fmt(r['ground_in_block'])} |"
        )
    open(os.path.join(out, "stall_diagnostic.md"), "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/probe/p3,results/probe/p4,results/probe/p1")
    ap.add_argument("--floors", default="default", choices=["default", "none"])
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--max-d", type=int, default=1024)
    ap.add_argument("--time-cap", type=float, default=600.0)
    ap.add_argument("--out", default="reports/generated/stalls")
    a = ap.parse_args()
    header("stall_diagnostic: stall classification + pool floors")
    from hpcqc.paths import resolve

    out = str(resolve(a.out))
    os.makedirs(out, exist_ok=True)
    files = []
    for d in a.runs.split(","):
        if d:
            files += sorted(glob.glob(os.path.join(str(resolve(d)), "*.json")))
    t0 = time.time()
    stalls, keys = [], {}
    for f in files:
        base, k, why = _load(f, a.max_d)
        if why:
            stalls.append({**base, "skipped": why})
        else:
            keys.setdefault(k, []).append(f)
    cases = {}
    if a.floors == "default":
        cases.update({_key(*c): c for c in FLOOR_CASES})
    for k in keys:
        spec, pool, cost = json.loads(k)
        cases.setdefault(k, (spec, pool, cost))

    def heavy(c):
        spec = c[0]
        return spec.get("cities", 0) >= 6 or spec.get("n", 0) >= 9 or spec.get("preset") in ("maxcut8", "lih")

    # phase 1: one exact block algebra + floor per (problem, pool, cost layer); heavy ones on few workers
    floors = []
    for group, jobs in ((False, a.jobs), (True, max(1, a.jobs // 8))):
        todo = {k: c for k, c in cases.items() if heavy(c) == group}
        with ProcessPoolExecutor(jobs) as ex:
            futs = {ex.submit(_floor, c, a.time_cap): k for k, c in todo.items()}
            for fu in as_completed(futs):
                try:
                    r = fu.result()
                except Exception as e:  # noqa: BLE001
                    c = todo[futs[fu]]
                    r = {"spec": c[0], "pool": c[1], "skipped": f"error: {e!r}"[:300]}
                r["key"] = futs[fu]
                floors.append(r)
                print(f"[{time.time() - t0:7.1f}s] floor {r.get('problem') or r.get('spec')} {r.get('pool')}: "
                      f"{r.get('skipped') or r.get('dim_block_status')}", flush=True)  # fmt: skip
    info = {r["key"]: r.get("info") for r in floors}
    # phase 2: the runs, reusing the per-key algebra
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(_diag, f, info.get(k), a.time_cap): f for k, fs in keys.items() for f in fs}
        for fu in as_completed(futs):
            try:
                r = fu.result()
            except Exception as e:  # noqa: BLE001
                r = {"file": futs[fu], "skipped": f"error: {e!r}"[:300]}
            stalls.append(r)
            print(f"[{time.time() - t0:7.1f}s] run {r.get('run_id')}: {r.get('wall') or r.get('skipped')}", flush=True)
    floors.sort(key=lambda r: (str(r.get("problem")), str(r.get("pool"))))
    json.dump(stalls, open(os.path.join(out, "stalls.json"), "w"), indent=1, default=str)
    plain = [{k: v for k, v in r.items() if k != "info"} for r in floors]
    json.dump(plain, open(os.path.join(out, "floors.json"), "w"), indent=1, default=str)
    report(stalls, floors, out)
    print(f"done in {time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
