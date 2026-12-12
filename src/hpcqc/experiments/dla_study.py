"""`hpcqc dla` (one structure) and `hpcqc dla-scaling` (probe P2: how far can dim(DLA) be computed?).

Rungs measured by dla-scaling (each a separate, isolated subprocess with time and memory caps):
    R1     exact GF(p), all-pairs brackets (the old algorithm's structure, but exact)
    R12    + brackets with the generators only (pilot lie_mod)
    R123   + incremental: per-step dims along the generator sequence (vs recomputing every step with R12)
    R4     + smaller space (TSP R-sectors, molecular sector / reachable block)
    R5     + Pauli backend (single strings: set closure; weighted sums: GF(p) sentences)
    R6     + known upper bound (saturation stop), including the string-closure bound for Pauli sums
    RS     + sparse exact elimination over GF(p) (the default since 2026-12-07; FINDINGS D5, D9, D14-D16)
    R8     dense GF(p2) closure with GEMMs on the GPU (dla/gpu.py, p2 < 2^21), joint two-block closure under the
           spin flip / tour reversal when every generator commutes with it, no bound (opt-in: --rungs R8; not
           part of "all", so earlier P2 tables reproduce). Budget: HPCQC_R8_BUDGET_GB (default 6 GB of VRAM).
R1-R6 run the dense GF(p) path (HPCQC_DLA_SPARSE=0 semantics) so each rung's gain is measured on its own.
Output: CSV rows family,size,set,rung,dim,status,seconds,peak_mb (+ per-step seconds for R123).
"""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import time

import numpy as np

from hpcqc.problems import make_problem
from hpcqc.problems import pools as P

# ---------------------------------------------------------------- generator sets per family


def gen_sets(family, size, sets="all"):
    """Returns list of (set_name, problem, generators, extra_space)."""
    out = []
    if family == "tsp":
        pr = make_problem({"type": "tsp", "cities": size, "encoding": "feasible", "seed": 9100})
        out += [
            ("HC+HM", pr, [pr.H, pr.mixer]),
            ("HC+city", pr, [pr.H] + pr.pool("city")),
            ("HC+pos", pr, [pr.H] + pr.pool("pos")),
            ("HC+adj", pr, [pr.H] + pr.pool("adj")),
        ]
    elif family in ("ring", "path"):
        for w in (False, True):
            pr = make_problem({"type": family, "n": size, "weighted": w, "seed": 9200})
            tag = "w" if w else "u"
            out += [
                (f"qaoa-{tag}", pr, [pr.H, P.sum_x(size)]),
                (f"PX-{tag}", pr, [pr.H] + P.x_single(size)),
                (f"PX+-{tag}", pr, [pr.H] + P.x_plus(size)),
            ]
    elif family == "maxcut":
        pr = make_problem({"type": "maxcut", "n": size, "weighted": True, "seed": 9000 + size})
        out.append(("qaoa", pr, [pr.H, P.sum_x(size)]))
        seq = adapt_sequence(pr, 4)
        out.append(("adapt4", pr, [pr.H] + seq))
    elif family == "molecule":
        name = {2: "h2", 4: "h4", 10: "lih"}.get(size, size)
        pr = make_problem({"preset": name})
        out += [("fermionic", pr, pr.pool("fermionic")), ("qubit", pr, pr.pool("qubit"))]
    else:
        raise ValueError(family)
    if sets != "all":
        keep = set(sets.split(","))
        out = [o for o in out if o[0] in keep]
    return out


def adapt_sequence(pr, k):
    """First k operators chosen by gradient ADAPT-QAOA (no DLA) on this instance."""
    from hpcqc.core.policy import Ctx, grow
    from hpcqc.methods.registry import make_policy

    s = grow(make_policy("adapt_qaoa", p_max=k), Ctx(pr, diagnostics={"metric_rank": False}))
    names = [L.name for L in s.layers]
    pool = {g.name: g for g in pr.pool()}
    return [pool[nm] for nm in names]


# ---------------------------------------------------------------- one measurement (child process)


def _measure(rung, pr, gens, time_cap, mem_cap_gb, q):
    import resource as res

    import hpcqc.dla.gfp as GFP
    import hpcqc.dla.pauli as PAULI
    from hpcqc.dla.gfp import LieClosure, closure_dim

    GFP.SPARSE_DEFAULT = rung == "RS"  # child process: module flags only affect this measurement
    PAULI.STRING_BOUND = rung in ("R6", "RS")
    t0 = time.time()
    deadline = time.monotonic() + time_cap
    out = {"rung": rung}
    try:
        if rung == "R1":
            out.update(_allpairs(pr, gens, deadline, mem_cap_gb))
        elif rung == "R12":
            dims = []
            secs = []
            for k in range(1, len(gens) + 1):  # recompute from scratch at every step (old behaviour)
                t1 = time.time()
                d, st = closure_dim(
                    [g.gfp() for g in gens[:k]],
                    max_dim=pr.d**2 + 1,
                    time_cap_s=max(0.0, deadline - time.monotonic()),
                    mem_cap_gb=mem_cap_gb,
                )
                dims.append(d)
                secs.append(time.time() - t1)
                if st != "exact" and st != "saturated":
                    out["status"] = st
                    break
            out.update(dim=dims[-1], steps=dims, step_seconds=secs)
            out.setdefault("status", "exact")
        elif rung == "R123":
            C = LieClosure(pr.d, max_dim=pr.d**2 + 1, mem_cap_gb=mem_cap_gb)
            dims, secs = [], []
            for g in gens:
                t1 = time.time()
                C.add_generator(g.gfp(), deadline)
                dims.append(C.dim)
                secs.append(time.time() - t1)
                if C.status in ("timeout", "cap"):
                    break
            out.update(dim=C.dim, status=C.status, steps=dims, step_seconds=secs)
        elif rung == "R8":
            from hpcqc.dla.gpu import P2_DEFAULT, R8_BUDGET_GB, auto_involution, closure_dim_gpu

            mats = [g.gfp(P2_DEFAULT, 0) for g in gens]
            dim, st, info = closure_dim_gpu(
                mats,
                p=P2_DEFAULT,
                time_cap_s=max(0.0, deadline - time.monotonic()),
                mem_budget_gb=R8_BUDGET_GB,
                involution=auto_involution(pr, mats, P2_DEFAULT),
            )
            out.update(dim=dim, status=st, extra=info)
        elif rung in ("R4", "R5", "R6", "RS"):
            spaces = ("auto",)
            backend = "gfp" if rung == "R4" else "auto"
            from hpcqc.dla import AlgebraTracker

            t = AlgebraTracker(
                pr,
                spaces=spaces,
                backend=backend,
                time_cap_s=time_cap,
                mem_cap_gb=mem_cap_gb,
                hint_gens=gens if rung in ("R6", "RS") else None,
                dim_cap=None,
            )
            if rung not in ("R6", "RS"):
                t._bound = lambda view, d: None if view in ("pauli", "sentence") else d * d + 1
            if rung == "R4":
                import hpcqc.dla.tracker as TR

                orig = TR.choose_views
                TR.choose_views = lambda prob, gs, spaces=("auto",), backend="auto": (
                    ["feasible", "sector:R"]
                    if prob.kind == "feasible"
                    else (["sector", "block"] if prob.kind == "molecule" else ["full"])
                )
            r = None
            dims, secs = [], []
            for i, g in enumerate(gens):
                t1 = time.time()
                r = t.add(f"g{i}", g)
                dims.append(r["dim"] if r["dim"] is not None else r.get("lower_bound"))
                secs.append(time.time() - t1)
                if r["status"] in ("timeout", "cap"):
                    break
            if rung == "R4":
                TR.choose_views = orig
            r = dict(r.refresh())
            out.update(
                dim=r["dim"] if r["dim"] is not None else r["lower_bound"],
                status=r["status"],
                steps=dims,
                step_seconds=secs,
                extra={k: v for k, v in r.items() if k.startswith("dim_") or k == "block_size"},
            )
    except MemoryError:
        out["status"] = "cap"
    out["seconds"] = time.time() - t0
    out["peak_mb"] = res.getrusage(res.RUSAGE_SELF).ru_maxrss / 1024
    q.put(out)


def _allpairs(pr, gens, deadline, mem_cap_gb):
    """R1 only: exact closure that brackets every pair of basis elements (old structure, exact arithmetic)."""
    from hpcqc.dla.gfp import Span, matmul_mod, rem

    p = 16777213
    d = pr.d
    S = Span(d * d, p)
    mats = []
    for g in gens:
        M = np.asarray(g.gfp(), dtype=float) % p
        if S.add(M.ravel()):
            mats.append(M)
    i = 0
    while i < len(mats):
        A = mats[i]
        for j in range(i):
            B = mats[j]
            C = rem(matmul_mod(A, B, p) - matmul_mod(B, A, p), p)
            if S.add(C.ravel()):
                mats.append(C)
            if time.monotonic() > deadline:
                return {"dim": S.dim, "status": "timeout"}
            if S.nbytes() / 2**30 > mem_cap_gb:
                return {"dim": S.dim, "status": "cap"}
        i += 1
    return {"dim": S.dim, "status": "exact"}


def measure(rung, pr, gens, time_cap=3600, mem_cap_gb=12):
    ctx = mp.get_context("fork" if hasattr(os, "fork") else "spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_measure, args=(rung, pr, gens, time_cap, mem_cap_gb, q))
    t0 = time.time()
    proc.start()
    proc.join(time_cap + 30)
    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {"rung": rung, "dim": None, "status": "killed", "seconds": time.time() - t0}
    try:
        return q.get(timeout=5)
    except Exception:
        return {"rung": rung, "dim": None, "status": f"crashed (exit {proc.exitcode})", "seconds": time.time() - t0}


RUNGS = ["R1", "R12", "R123", "R4", "R5", "R6", "RS"]


def scaling_main(a):
    sizes = [int(s) for s in a.sizes.split(",")]
    rungs = RUNGS if a.rungs == "all" else a.rungs.split(",")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"dla_scaling_{a.family}.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(
                [
                    "family",
                    "size",
                    "set",
                    "rung",
                    "dim",
                    "status",
                    "seconds",
                    "peak_mb",
                    "steps",
                    "step_seconds",
                    "extra",
                ]
            )
        for n in sizes:
            for name, pr, gens in gen_sets(a.family, n, a.sets):
                for rung in rungs:
                    r = measure(rung, pr, gens, a.time_cap, a.mem_cap)
                    row = [
                        a.family,
                        n,
                        name,
                        rung,
                        r.get("dim"),
                        r.get("status"),
                        round(r.get("seconds", 0), 3),
                        round(r.get("peak_mb", 0) or 0, 1),
                        r.get("steps"),
                        [round(x, 3) for x in r.get("step_seconds", [])],
                        r.get("extra"),
                    ]
                    w.writerow(row)
                    f.flush()
                    print(
                        f"{a.family:8s} n={n:<3d} {name:10s} {rung:5s} dim={r.get('dim')} {r.get('status'):10s} "
                        f"{r.get('seconds', 0):8.2f}s peak {r.get('peak_mb', 0) or 0:8.0f} MB",
                        flush=True,
                    )
    print("csv:", path)


def dla_main(a):
    from hpcqc.dla import AlgebraTracker

    pr = make_problem({"preset": a.preset, **({} if not a.set else dict(kv.split("=", 1) for kv in a.set))})
    spec = a.generators
    if spec == "qaoa":
        gens = [pr.HC, pr.mixer]
    elif spec.startswith("cost+pool:"):
        gens = [pr.HC] + pr.pool(spec.split(":", 1)[1])
    elif spec.startswith("pool:"):
        gens = pr.pool(spec.split(":", 1)[1])
    else:
        raise ValueError(spec)
    draws = tuple(int(x) for x in a.draws.split(","))
    t = AlgebraTracker(
        pr, spaces=tuple(a.spaces.split(",")), backend=a.backend, time_cap_s=a.time_cap, draws=draws, hint_gens=gens
    )
    t0 = time.time()
    r = None
    for _i, g in enumerate(gens):
        r = t.add(g.name, g)
        if a.incremental:
            print(f"  +{g.name:20s} dim={r['dim']} {r['status']} {r['seconds']:.2f}s", flush=True)
    r = dict(r.refresh())
    print(f"{pr.name}: {len(gens)} generators -> dim = {r['dim']} ({r['status']}), {time.time() - t0:.2f}s")
    for k, v in r.items():
        if k.startswith("dim_") or k in ("block_size", "space"):
            print(f"  {k} = {v}")
