"""Exact matrix DLA (feasible-subspace TSP etc.), sparse vs dense, with a time cap (FINDINGS 2.3, decision D9).

Generators: H_C plus either the mixer H_M ("HM") or a named pool. Generic weights draw 0.
Usage: python scripts/bench/dla_matrix_closure.py tsp6f city 120 > reports/bench/dla_matrix_tsp6f_city.txt
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from _env import header  # noqa: E402

from hpcqc.diagnostics.dla.gfp import LieClosure  # noqa: E402
from hpcqc.problems import make_problem  # noqa: E402

preset, pool, cap = sys.argv[1], sys.argv[2], float(sys.argv[3])
header(f"matrix DLA {preset} H_C + {pool}, cap {cap} s")
pr = make_problem({"preset": preset})
gens = [pr.HC] + ([pr.mixer] if pool == "HM" else pr.pool(pool))
print("mode\td\tdim\tstatus\tseconds\tnnz_per_row")
for sparse in (True, False):
    C = LieClosure(pr.d, sparse=sparse)
    t = time.time()
    dl = time.monotonic() + cap
    for g in gens:
        C.add_generator(g.gfp(draw=0), deadline=dl)
        if C.status == "timeout":
            break
    fill = round(C.sp.fill(), 1) if C.mode == "sparse" else "-"
    print(f"{'sparse' if sparse else 'dense'}\t{pr.d}\t{C.dim}\t{C.status}\t{time.time() - t:.1f}\t{fill}", flush=True)
