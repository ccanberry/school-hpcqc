"""Exploratory (FINDINGS 13): Hessian of two stalled ADAPT-QAOA circuits (calibration seeds), and 20 BFGS starts of
the circuit extended by 3 random (H_C, pool operator) layers with perturbed angles.

Usage: python scripts/thesis/x1_stall_hessian.py
"""

import _env  # noqa: F401  (puts src/ on the path)
import numpy as np
from scipy.optimize import minimize
from x1_stall_probe import CASES, stalled_state

from hpcqc.core.ir import Op
from hpcqc.sim import numpy_sv as sv


def hessian(fun, x0, h=1e-4):
    rows = [(np.asarray(fun(x0 + h * e)[1]) - np.asarray(fun(x0 - h * e)[1])) / (2 * h) for e in np.eye(len(x0))]
    H = np.array(rows)
    return 0.5 * (H + H.T)


def main(starts=20, extra=3, seed=0):
    rng = np.random.default_rng(seed)
    for n, s_, k in CASES:
        pr, s = stalled_state(n, s_, k)
        ops, x0 = s.ops(), s.params.copy()

        def fun(x, ops=ops, pr=pr):
            return sv.energy_grad(ops, x, pr.psi0, pr.H)

        E0, g0 = fun(x0)
        ev = np.linalg.eigvalsh(hessian(fun, x0))
        print(f"n={n} seed={s_}: params {len(x0)}, E={E0:.6f}, |grad|={np.linalg.norm(g0):.1e}, "
              f"Hessian eig min {ev[0]:.3e}, #neg {int((ev < -1e-6).sum())}")
        pool = [G for G in pr.pool("multi_qubit") if getattr(G, "involutory", False)]
        best = E0
        for _ in range(starts):
            ops2, P = list(ops), len(x0)
            for i in rng.choice(len(pool), extra, replace=False):
                ops2 += [Op(pr.HC, P, 1.0), Op(pool[i], P + 1, 1.0)]
                P += 2
            x = np.concatenate([x0 + rng.normal(0, 0.05, len(x0)), rng.normal(0, 0.3, 2 * extra)])
            r = minimize(lambda y, o=ops2, pr=pr: sv.energy_grad(o, y, pr.psi0, pr.H), x, jac=True, method="BFGS",
                         options={"gtol": 1e-6, "maxiter": 2000})
            best = min(best, r.fun)
        print(f"   +{extra} random layers, perturbed, {starts} BFGS starts: best E {best:.6f} (stalled {E0:.6f}, "
              f"exact {pr.E0})")


if __name__ == "__main__":
    main()
