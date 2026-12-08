"""Optimisers. minimize(fun_grad, x0, spec, budget) -> OptResult.

scipy: bfgs (default, gtol 1e-5, maxiter 500; spec 5.2), lbfgsb, cobyla, nelder-mead.
gradient descent on the exact engine: adam, sgd (lr, epochs), spsa (a, c, epochs).
The seminar PennyLane/JAX/optax "levels" 0-4 live in sim/pennylane_backend.py (run_level).
Charging (spec 5.3): scipy nfev*1 + njev*2p; adam/sgd 1 + 2p per epoch; spsa 2 per epoch.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize as sp_minimize


@dataclass
class OptResult:
    x: np.ndarray
    fun: float
    nit: int = 0
    nfev: int = 0
    njev: int = 0
    units: int = 0
    history: list = field(default_factory=list)
    message: str = ""

    def summary(self):
        return {
            "nit": self.nit,
            "nfev": self.nfev,
            "njev": self.njev,
            "units": self.units,
            "fun": self.fun,
            "message": self.message,
        }


DEFAULT = {"name": "bfgs", "gtol": 1e-5, "maxiter": 500}


def minimize(fun_grad, x0, spec=None, budget=None, mask=None, rng=None):
    """fun_grad(x) -> (E, grad) on the full vector. mask: boolean array of trainable entries."""
    spec = dict(DEFAULT if spec is None else spec)
    name = spec.get("name", "bfgs").lower()
    x0 = np.asarray(x0, dtype=float)
    if mask is None:
        mask = np.ones(len(x0), dtype=bool)
    idx = np.flatnonzero(mask)
    p = len(idx)
    if p == 0:
        E, _ = fun_grad(x0)
        if budget is not None:
            budget.charge("expectation", 1)
        return OptResult(x0.copy(), E, 0, 1, 0, 1, [E], "no trainable parameters")

    cache = {}

    def full(z):
        x = x0.copy()
        x[idx] = z
        return x

    def fg(z):
        key = z.tobytes()
        if key not in cache:
            cache.clear()
            E, g = fun_grad(full(z))
            cache[key] = (E, g[idx])
        return cache[key]

    counts = {"f": 0, "g": 0}
    hist = []

    def f(z):
        counts["f"] += 1
        E = fg(z)[0]
        hist.append(E)
        return E

    def g(z):
        counts["g"] += 1
        return fg(z)[1]

    if name in ("bfgs", "lbfgsb", "l-bfgs-b", "cg"):
        method = {"bfgs": "BFGS", "lbfgsb": "L-BFGS-B", "l-bfgs-b": "L-BFGS-B", "cg": "CG"}[name]
        opts = {"maxiter": spec.get("maxiter", 500)}
        if method in ("BFGS", "CG"):
            opts["gtol"] = spec.get("gtol", 1e-5)
        else:
            opts["gtol"] = spec.get("gtol", 1e-5)
        res = sp_minimize(f, x0[idx], jac=g, method=method, options=opts)
        units = counts["f"] + 2 * p * counts["g"]
        out = OptResult(
            full(res.x), float(res.fun), int(res.nit), counts["f"], counts["g"], units, hist, str(res.message)
        )
    elif name in ("cobyla", "nelder-mead", "powell"):
        method = {"cobyla": "COBYLA", "nelder-mead": "Nelder-Mead", "powell": "Powell"}[name]
        res = sp_minimize(f, x0[idx], method=method, options={"maxiter": spec.get("maxiter", 2000)})
        out = OptResult(
            full(res.x),
            float(res.fun),
            int(getattr(res, "nit", 0) or 0),
            counts["f"],
            0,
            counts["f"],
            hist,
            str(res.message),
        )
    elif name in ("adam", "sgd"):
        lr = spec.get("lr", 0.05)
        epochs = spec.get("epochs", 200)
        b1, b2, eps = 0.9, 0.999, 1e-8
        z = x0[idx].copy()
        m = np.zeros(p)
        v = np.zeros(p)
        E = None
        for t in range(1, epochs + 1):
            E, gr = fg(z)
            hist.append(E)
            if name == "adam":
                m = b1 * m + (1 - b1) * gr
                v = b2 * v + (1 - b2) * gr**2
                z = z - lr * (m / (1 - b1**t)) / (np.sqrt(v / (1 - b2**t)) + eps)
            else:
                z = z - lr * gr
            if spec.get("tol") and np.linalg.norm(gr) < spec["tol"]:
                break
        E_final = fg(z)[0]
        units = t * (1 + 2 * p) + 1
        out = OptResult(full(z), float(E_final), t, t + 1, t, units, hist, name)
    elif name == "spsa":
        rng = rng or np.random.default_rng(spec.get("seed", 0))
        a, c = spec.get("a", 0.1), spec.get("c", 0.1)
        epochs = spec.get("epochs", 200)
        z = x0[idx].copy()
        for k in range(1, epochs + 1):
            ak, ck = a / (k + 1) ** 0.602, c / k**0.101
            delta = rng.choice([-1.0, 1.0], size=p)
            ep = fg(z + ck * delta)[0]
            em = fg(z - ck * delta)[0]
            z = z - ak * (ep - em) / (2 * ck) * delta
            hist.append(0.5 * (ep + em))
        E_final = fg(z)[0]
        out = OptResult(full(z), float(E_final), epochs, 2 * epochs + 1, 0, 2 * epochs + 1, hist, "spsa")
    else:
        raise ValueError(f"unknown optimizer {name}")
    if budget is not None:
        budget.charge("expectation", out.nfev)
        budget.charge("gradient_component", out.units - out.nfev)
    return out
