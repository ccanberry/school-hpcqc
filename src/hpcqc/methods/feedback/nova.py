"""NoVa-ADAPT angle rules (Tang et al. 2024, arXiv:2411.09736, Sec. III): ADAPT selection, the new angle is set
without optimisation and old angles are never re-optimised.

Paper (Eq. 4-10): psi_n = exp(i eta_n A_n) psi_{n-1},  eta_n = -gamma dE/dtheta|_0, with
    gamma constant (the paper's runs use gamma = 1 and 0.75)            -> angle_rule = gradient_step (default),
                                                                           nova_eta = gamma (default 1)
    gamma* = -(d^2E/d eta^2|_0)^-1, the Newton step (2 extra energies)  -> angle_rule = newton
In our convention the gate is exp(-i theta G) and g = dE/dtheta at theta = 0, so theta = -gamma g.
newton: E'' from a central difference with h = 1e-3 (exact statevector); if E'' <= 0 the Newton step is not a
minimum and gamma = nova_eta is used instead (the paper does not discuss this case).
angle_rule = exact_1d is OUR addition (not in the paper; an exact line search, stronger than the paper's rules):
    involutory G (G^2 = I): E = a + b cos 2t + c sin 2t from E(0), E(+-pi/4) (2 units), closed-form minimum;
    G^3 = G (fermionic excitations): E = a0 + a1 cos t + b1 sin t + a2 cos 2t + b2 sin 2t from 5 equispaced
    samples (4 units), minimum of that curve; otherwise a 5-point scan (5 units).
Checked against the paper 2026-12-08 (FINDINGS 3.6): before that the default was exact_1d.
"""

from __future__ import annotations

import numpy as np


def set_new_angles(pol, s, L, ctx):
    pr = ctx.problem
    rule = pol.p["angle_rule"]
    i = len(s.layers) - 1
    off = s.offsets()[i]
    slot = 1 if L.meta.get("cost") else 0
    k = off + slot
    if L.meta.get("cost"):
        s.params[off] = pol.p["gamma0"] * getattr(pol, "_gunit", 1.0) / getattr(pol, "_cscale", 1.0)
    s.trainable[off : off + len(L.params)] = False
    ops = s.ops()
    g_new = ctx.engine.energy_grad(ops, s.params, pr.psi0, pr.H)[1][k]  # derivative wrt the new angle
    if rule == "gradient_step":
        theta = -pol.p["nova_eta"] * g_new
    elif rule == "newton":
        h = 1e-3
        x = s.params.copy()
        x[k] = h
        Ep = ctx.engine.energy(ops, x, pr.psi0, pr.H)
        x[k] = -h
        Em = ctx.engine.energy(ops, x, pr.psi0, pr.H)
        E0 = ctx.engine.energy(ops, s.params, pr.psi0, pr.H)
        ctx.budget.charge("expectation", 2)
        d2 = (Ep - 2 * E0 + Em) / h**2
        gamma = 1.0 / d2 if d2 > 1e-12 else pol.p["nova_eta"]
        theta = -gamma * g_new
    else:
        gen = L.ops[slot][0]
        E0 = s.E if False else ctx.engine.energy(ops, s.params, pr.psi0, pr.H)

        def E(t):
            x = s.params.copy()
            x[k] = t
            return ctx.engine.energy(ops, x, pr.psi0, pr.H)

        if gen.involutory:
            Ep, Em = E(np.pi / 4), E(-np.pi / 4)
            ctx.budget.charge("expectation", 2)
            a = (Ep + Em) / 2
            b = E0 - a
            c = (Ep - Em) / 2
            theta = 0.5 * np.arctan2(-c, -b)
        elif getattr(gen, "_cubic", False):
            theta = _min_trig2(E0, E)
            ctx.budget.charge("expectation", 4)
        else:
            ts = np.linspace(-np.pi / 2, np.pi / 2, 5)
            Es = [E(t) for t in ts]
            ctx.budget.charge("expectation", 5)
            theta = ts[int(np.argmin(Es))]
    s.params[k] = theta
    s.refresh(ctx)
    s.info["extra"] = {"nova": f"{L.name}: g={g_new:.4g} -> theta={theta:.4g} ({rule})"}


def _min_trig2(E0, E):
    """Minimise E(t) = a0 + a1 cos t + b1 sin t + a2 cos 2t + b2 sin 2t from 5 equispaced samples (E(0) = E0)."""
    from scipy.optimize import minimize_scalar

    ts = 2 * np.pi * np.arange(5) / 5
    Es = np.array([E0] + [E(t) for t in ts[1:]])
    a0 = Es.mean()
    a1, b1 = 0.4 * np.sum(Es * np.cos(ts)), 0.4 * np.sum(Es * np.sin(ts))
    a2, b2 = 0.4 * np.sum(Es * np.cos(2 * ts)), 0.4 * np.sum(Es * np.sin(2 * ts))

    def f(t):
        return a0 + a1 * np.cos(t) + b1 * np.sin(t) + a2 * np.cos(2 * t) + b2 * np.sin(2 * t)

    grid = np.linspace(-np.pi, np.pi, 2001)
    t0 = grid[int(np.argmin(f(grid)))]
    h = grid[1] - grid[0]
    r = minimize_scalar(f, bounds=(t0 - h, t0 + h), method="bounded", options={"xatol": 1e-10})
    return float(r.x) if f(r.x) <= f(t0) else float(t0)
