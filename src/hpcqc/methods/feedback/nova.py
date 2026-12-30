"""NoVa-ADAPT angle rules (Tang et al. 2024, arXiv:2411.09736, Sec. III): ADAPT selection, the new angle is set
without optimisation and old angles are never re-optimised.

Paper (Eq. 4-10): psi_n = exp(i eta_n A_n) psi_{n-1},  eta_n = -gamma dE/dtheta|_0, with
    gamma constant (the paper's runs use gamma = 1 and 0.75)            -> angle_rule = gradient_step (default),
                                                                           nova_eta = gamma (default 1)
    gamma* = -(d^2E/d eta^2|_0)^-1, the Newton step (2 extra energies)  -> angle_rule = newton
In our convention the gate is exp(-i theta G) and g = dE/dtheta at theta = 0, so theta = -gamma g.
newton: the paper puts a parabola through the energy at the old state and takes its lowest point. It does not say what
to do when the curvature E'' is negative (then this point is a highest one) or zero. We use |E''|, so that the step
always goes downhill, and the first rule with gamma = nova_eta where |E''| < 1e-5. Before 28 December 2026 a negative
curvature got the first rule, and E'' came from a difference of energies: where it is zero, rounding gave angles like
-5961 (FINDINGS 25.79, 25.80). Now it is exact, E'' = 2 <G H G> - 2 Re <H G^2>. Price: two energies (for G^2 = 1 the
energy now and after a quarter turn).
angle_rule = exact_1d is OUR addition (not in the paper; an exact line search, stronger than the paper's rules):
    involutory G (G^2 = I): E = a + b cos 2t + c sin 2t from E(0), E(+-pi/4) (2 units), closed-form minimum;
    G^3 = G (fermionic excitations): E = a0 + a1 cos t + b1 sin t + a2 cos 2t + b2 sin 2t from 5 equispaced
    samples (4 units), minimum of that curve; otherwise a 5-point scan (5 units).
Checked against the paper 2026-12-08 (FINDINGS 3.6): before that the default was exact_1d.
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.ir import FixedGate, Op
from hpcqc.sim.device import xp_of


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
    # Old angles never change, so s.psi is still the state in front of the new layer: only this layer is calculated (the
    # same arithmetic as the whole circuit, 100 times faster on long ones)
    ops = [
        Op(g, None, tag="fixed")
        if isinstance(g, FixedGate)
        else Op(g, j, sc, fa, tag=L.kind)
        if j is None
        else Op(g, j, sc, tag=L.kind)
        for g, j, sc, fa in L.ops
    ]
    before, x0, k = s.psi, s.params[off : off + len(L.params)].copy(), slot
    g_new = ctx.engine.energy_grad(ops, x0, before, pr.H)[1][k]  # derivative wrt the new angle
    if rule == "gradient_step":
        theta = -pol.p["nova_eta"] * g_new
    elif rule == "newton":
        gen = L.ops[slot][0]
        psi = ctx.engine.run(ops[:slot], x0, before) if slot else before  # in front of the new gate
        vdot = xp_of(psi).vdot
        turned, pulled = gen.matvec(psi), pr.H.matvec(psi)
        bend = 2 * float(vdot(turned, pr.H.matvec(turned)).real - vdot(pulled, gen.matvec(turned)).real)
        ctx.budget.charge("expectation", 2)
        flat = abs(bend) < 1e-5
        theta = -pol.p["nova_eta"] * g_new if flat else -g_new / abs(bend)
        rule = f"newton, curvature {bend:.3g}" + (": gradient step" if flat else "")
    else:
        gen = L.ops[slot][0]
        E0 = ctx.engine.energy(ops, x0, before, pr.H)

        def E(t):
            x = x0.copy()
            x[k] = t
            return ctx.engine.energy(ops, x, before, pr.H)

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
    s.params[off + k] = x0[k] = theta
    s.psi = ctx.engine.run(ops, x0, before)
    s.E = pr.energy(s.psi)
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
