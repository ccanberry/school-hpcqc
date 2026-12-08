"""Exact DLA of the heis8 / exchange-pool ADAPT sequence from benchmark D1 (FINDINGS 2.3, decisions D4-D8).

Replays the generator sequence that ADAPT-VQE selected in D1 (reports/generated/d1_dla_before_after.json) through the
incremental Pauli-sentence closure, printing per step the dimension, the seconds, and D1's numbers for the same step.
Usage: python scripts/bench/dla_heis8_exchange.py [sparse|dense] [k_max] \
       > reports/generated/bench/dla_heis8_exchange_<mode>.txt
(the dense mode with batch 8 reproduces the pre-change cost: HPCQC_DLA_BATCH=8)
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
from _env import header  # noqa: E402

from hpcqc.dla.pauli import SentenceClosure  # noqa: E402
from hpcqc.problems import pools as P  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "sparse"
kmax = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
header(f"DLA heis8/exchange D1 sequence, mode={mode}, batch={os.environ.get('HPCQC_DLA_BATCH', '512')}")
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = json.load(open(os.path.join(root, "reports", "d1_dla_before_after.json")))
case = [c for c in d["cases"] if c["problem"] == "heis8" and c["pool"] == "exchange"][0]
pool = {g.name: g for g in P.exchange(8)}
C = SentenceClosure(8, sparse=(mode == "sparse"))
t0 = time.time()
print("k\top\tdim\tstatus\tseconds\tmode\tupper\tD1_exact_dim\tD1_exact_s")
for s in case["steps"][:kmax]:
    t = time.time()
    C.add_generator(pool[s["op"]].sentence())
    print(
        f"{s['k']}\t{s['op']}\t{C.dim}\t{C.status}\t{time.time() - t:.2f}\t{C.mode}\t{C.upper}\t"
        f"{s['exact_dim']}\t{s['exact_s']}",
        flush=True,
    )
print(f"# total {time.time() - t0:.1f} s")
