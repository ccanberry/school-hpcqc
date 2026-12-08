"""Engine speed CPU vs GPU (FINDINGS 4, decisions E1-E3).

Workload per size n: H = weighted ZZ sum (each pair with probability 0.3, weights U(0.1, 1), seed 0), circuit =
exp(-i t H) + 40 Pauli rotations from {X_q, Y_q Z_{q+1}} (seed 0); time = mean of 3 adjoint energy+gradient
evaluations after one warm-up; also one candidate-gradient batch over the 2n pool operators.
Usage: python scripts/bench/engine_gpu_vs_cpu.py 10,12,14,15,16,18,20,22 > reports/generated/bench/engine_gpu_vs_cpu.txt
"""

import sys
import time

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from _env import header  # noqa: E402

from hpcqc.core.generators import PauliSum  # noqa: E402
from hpcqc.core.ir import Op  # noqa: E402
from hpcqc.problems import pools as P  # noqa: E402
from hpcqc.sim import device as D  # noqa: E402
from hpcqc.sim import numpy_sv as sv

header("engine CPU vs GPU: adjoint energy+gradient and candidate gradients")
print("n\tgrad_cpu_s\tcand_cpu_s\tgrad_gpu_s\tcand_gpu_s\tspeedup_grad")
for n in map(int, sys.argv[1].split(",")):
    rng = np.random.default_rng(0)
    pool = [P.single(n, f"X{q}") for q in range(n)] + [P.single(n, f"Y{q}Z{(q + 1) % n}") for q in range(n)]
    terms = [
        (rng.uniform(0.1, 1), 0, (1 << a) | (1 << b)) for a in range(n) for b in range(a + 1, n) if rng.random() < 0.3
    ]
    H = PauliSum("HC", n, terms)
    ops = [Op(H, 0, 1.0)] + [Op(pool[rng.integers(len(pool))], k + 1, 1.0) for k in range(40)]
    x = rng.normal(size=41)
    psi0 = np.full(1 << n, 2 ** (-n / 2), dtype=complex)
    row = []
    for m in ("cpu", "gpu"):
        D.configure(m)
        sv.energy_grad(ops, x, psi0, H)
        t = time.perf_counter()
        for _ in range(3):
            sv.energy_grad(ops, x, psi0, H)
        row.append((time.perf_counter() - t) / 3)
        t = time.perf_counter()
        sv.cand_grads(psi0, H, pool)
        row.append(time.perf_counter() - t)
    print(f"{n}\t{row[0]:.4f}\t{row[1]:.4f}\t{row[2]:.4f}\t{row[3]:.4f}\t{row[0] / row[2]:.1f}", flush=True)
