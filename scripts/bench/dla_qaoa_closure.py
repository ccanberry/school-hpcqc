"""Exact DLA of QAOA generators {H_C, sum X} for a preset, sparse vs dense (FINDINGS 2.3, decisions D5, D6, D8).

Usage: python scripts/bench/dla_qaoa_closure.py maxcut6 [cap_s] > reports/generated/bench/dla_qaoa_maxcut6.txt
Generic weights: draw 0 (spec 8.1).
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from _env import header  # noqa: E402

from hpcqc.dla.pauli import SentenceClosure  # noqa: E402
from hpcqc.problems import make_problem  # noqa: E402
from hpcqc.problems import pools as P  # noqa: E402

preset = sys.argv[1]
cap = float(sys.argv[2]) if len(sys.argv) > 2 else 600
header(f"DLA of QAOA {{H_C, sum X}} on {preset}, cap {cap} s")
pr = make_problem({"preset": preset})
print("mode_start\tdim\tstatus\tupper\tmode_end\tseconds")
for sparse in (True, False):
    C = SentenceClosure(pr.n, sparse=sparse)
    t = time.time()
    for g in (pr.HC, P.sum_x(pr.n)):
        C.add_generator(g.sentence(draw=0), deadline=time.monotonic() + cap)
    print(
        f"{'sparse' if sparse else 'dense'}\t{C.dim}\t{C.status}\t{C.upper}\t{C.mode}\t{time.time() - t:.1f}",
        flush=True,
    )
