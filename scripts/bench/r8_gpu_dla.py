"""Rung R8 (exact GF(p2) closure with GPU GEMMs) on the cases where the CPU paths are slow (FINDINGS 2.6).

Usage: python scripts/bench/r8_gpu_dla.py CASE [CASE ...] [--cap S] [--budget GB] [--batch B] [--mode fp64|fp32x9]
                                          [--device gpu|cpu] [--bound] [--no-involution] [--draws 0,1]
                                          [--primes 2097133,2097097]
    CASE = maxcut:N:SEED (weighted, {H_C, sum X}; 3-regular for even N, Erdos-Renyi p=0.5 for odd N)
         | maxcutY:N:SEED ({H_C, sum X, sum Y}: breaks the spin flip, full su(2^N))
         | tspcity:C:SEED | tsppos:C:SEED | tspadj:C:SEED | tsphm:C:SEED (feasible TSP: {H_C} + pool / {H_C, H_M};
           the tour-reversal blocks are used only if every generator commutes with R)
Prints one tab-separated row per (case, prime, draw); the JSON column has the R8 stats (device memory, GFLOP,
time split). --bound stops at the commutant bound 2 (h^2 - 1) (R6, MaxCut only). Generic weights: draw s (spec 8.1).
Output used in FINDINGS 2.6: reports/generated/bench/r8_gpu_dla.txt
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from _env import header  # noqa: E402

from hpcqc.dla.gpu import P2_PRIMES, auto_involution, closure_dim_gpu, spin_flip_perm  # noqa: E402
from hpcqc.problems import make_problem  # noqa: E402
from hpcqc.problems import pools as P  # noqa: E402


def case(spec):
    kind, n, seed = spec.split(":")
    n, seed = int(n), int(seed)
    if kind in ("maxcut", "maxcutY"):
        g = "3regular" if n % 2 == 0 else "er"
        pr = make_problem({"type": "maxcut", "n": n, "weighted": True, "graph": g, "seed": seed})
        gens = [pr.H, P.sum_x(n)] + ([P.sum_y(n)] if kind == "maxcutY" else [])
        h = pr.d // 2
        return pr, gens, spin_flip_perm(pr.d), 2 * (h * h - 1)
    pr = make_problem({"type": "tsp", "cities": n, "encoding": "feasible", "seed": seed})
    if kind == "tsphm":
        gens = [pr.H, pr.mixer]
    else:  # tspcity | tsppos | tspadj
        gens = [pr.H] + pr.pool(kind[3:])
    return pr, gens, pr.dla.get("R"), None


ap = argparse.ArgumentParser()
ap.add_argument("cases", nargs="+")
ap.add_argument("--cap", type=float, default=1800)
ap.add_argument("--budget", type=float, default=6.0)
ap.add_argument("--batch", type=int, default=512)
ap.add_argument("--panel", type=int, default=128)
ap.add_argument("--mode", default="fp64")
ap.add_argument("--device", default="gpu")
ap.add_argument("--bound", action="store_true")
ap.add_argument("--no-involution", action="store_true")
ap.add_argument("--draws", default="0")
ap.add_argument("--primes", default=str(P2_PRIMES[0]))
a = ap.parse_args()
header(f"R8 exact GPU DLA: {' '.join(a.cases)}; cap {a.cap} s, budget {a.budget} GB, mode {a.mode}, batch {a.batch}")
print("case\tname\td\tprime\tdraw\tinvolution\tbound\tdim\tstatus\tseconds\tstats")
for spec in a.cases:
    pr, gens, perm, bound = case(spec)
    for p in (int(x) for x in a.primes.split(",")):
        for s in (int(x) for x in a.draws.split(",")):
            mats = [g.gfp(p, s) for g in gens]
            inv = None if a.no_involution else ("auto" if spec.startswith("maxcut") else auto_involution(pr, mats, p))
            t = time.time()
            dim, st, info = closure_dim_gpu(
                mats,
                p=p,
                max_dim=bound if a.bound else None,
                time_cap_s=a.cap,
                mem_budget_gb=a.budget,
                involution=inv,
                device=a.device,
                mode=a.mode,
                batch=a.batch,
                panel=a.panel,
            )
            print(
                f"{spec}\t{pr.name}\t{pr.d}\t{p}\t{s}\t{info['involution']}\t{bound if a.bound else '-'}\t{dim}\t{st}\t"
                f"{time.time() - t:.1f}\t{json.dumps(info)}",
                flush=True,
            )
