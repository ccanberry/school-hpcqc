"""Exploratory (FINDINGS 13): at two stalled ADAPT-QAOA states (calibration seeds), the best energy drop of one new
layer exp(-i beta P) exp(-i gamma H_C) over the multi-qubit pool, for gamma on a grid and the exact best beta.

Usage: python scripts/thesis/x1_stall_probe.py
"""

import _env  # noqa: F401  (puts src/ on the path)
import numpy as np

from hpcqc.core.policy import Ctx, grow
from hpcqc.methods.registry import make_policy
from hpcqc.problems import make_problem
from hpcqc.sim import numpy_sv as sv

CASES = ((10, 1093, 7), (12, 1097, 9))  # (n, seed, layers at the stall) from results/thesis/x1_stall_escape_calib


def stalled_state(n, seed, k):
    pr = make_problem({"type": "maxcut", "n": n, "graph": "3regular", "weighted": True, "seed": seed})
    pol = make_policy("adapt_qaoa", pool="multi_qubit", p_max=k, stop_at_target=False, stop_rule="relative",
                      stop_delta=0.0, stop_tau=0.0)
    return pr, grow(pol, Ctx(pr))


def best_drop(pr, psi, E0, gens, gamma):
    pt = pr.HC.expm(gamma, psi)
    Et = float(np.vdot(pt, pr.H.matvec(pt)).real)
    g = sv.cand_grads(pt, pr.H, gens)
    best, name = 0.0, None
    for j, G in enumerate(gens):
        c = G.terms[0][0]
        v = G.matvec(pt) / c
        EP = float(np.vdot(v, pr.H.matvec(v)).real)
        A, B = 0.5 * (Et - EP), g[j] / (2 * c)
        drop = E0 - (Et - A - np.hypot(A, B))
        if drop > best:
            best, name = drop, G.name
    return best, name


def main():
    for n, seed, k in CASES:
        pr, s = stalled_state(n, seed, k)
        psi = s.psi
        E0 = float(np.vdot(psi, pr.H.matvec(psi)).real)
        gens = [G for G in pr.pool("multi_qubit") if getattr(G, "involutory", False)]
        print(f"n={n} seed={seed} layers={len(s.layers)} E={E0:.6f} r={s.history[-1]['metrics']['r']:.4f}")
        rows = [(gam, *best_drop(pr, psi, E0, gens, gam)) for gam in np.linspace(-1.5, 1.5, 61)]
        for gam, d, name in rows[::5]:
            print(f"  gamma={gam:+.2f}  best drop vs stalled E: {d:.3e} ({name})")
        print("  max over gamma:", max(rows, key=lambda x: x[1]))


if __name__ == "__main__":
    main()
