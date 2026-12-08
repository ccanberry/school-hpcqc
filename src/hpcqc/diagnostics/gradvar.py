"""Gradient variance (spec 8.3).

fixed_depth(problem, pool, depth, S=400): circuits of `depth` layers, each layer's operator drawn uniformly at
random from the pool (new structure and new angles for every sample):
    cost-layer problems: layer l = exp(-i b_l A_l) exp(-i c_l H^)        H^ = (H_C - mean) / max|eig - mean|
    no cost layer:       layer l = exp(-i t_l A_l)
    angles: b, t ~ U[0, 2 pi);  c ~ U[0, 2 pi) * 8  (spec: phases of the normalised H_C cover the circle)
Derivative with respect to the middle mixer angle (layer depth // 2), exact adjoint gradient of <H>.
Normalisation: each derivative is divided by ||A_mid||_HS (so the variance is divided by ||A_mid||_HS^2), with
the HS norm taken in the simulated space (the feasible subspace for TSP), as the spec asks when pools are
compared. Both the raw and the normalised variance are returned.

during_growth(problem, layers, S=200): keeps a grown structure fixed and redraws the angles; derivatives with
respect to the first and the last mixer angle (spec 8.3, first bullet).
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.ir import Op
from hpcqc.sim import numpy_sv as sv

C_COST = 8.0


def _hs2(g, d):
    """||G||_HS^2 = sum_k ||G e_k||^2 (exact for every generator type; d <= a few thousand)."""
    tot = 0.0
    e = np.zeros(d, dtype=complex)
    for k in range(d):
        e[k] = 1.0
        tot += float(np.vdot(v := g.matvec(e), v).real)
        e[k] = 0.0
    return tot


def cost_scale(HC, d):
    """(mean, scale) with scale = max |eig - mean|, so that (H_C - mean)/scale has spectrum in [-1, 1]."""
    diag = getattr(HC, "diag", None)
    if callable(diag):
        diag = diag()
    if diag is None:
        try:
            diag = HC.matvec(np.ones(d, dtype=complex)).real if getattr(HC, "is_diagonal", False) else None
        except Exception:
            diag = None
    ev = np.asarray(diag).real if diag is not None else np.linalg.eigvalsh(HC.dense())
    mean = float(np.mean(ev))
    return mean, float(np.max(np.abs(ev - mean))) or 1.0


def fixed_depth(problem, pool, depth, S=400, seed=0, cost_layer=None):
    pr = problem
    if cost_layer is None:
        from hpcqc.problems.base import default_cost_layer

        cost_layer = default_cost_layer(pr)
    rng = np.random.default_rng(seed)
    d = pr.d
    norms = {}
    scale = cost_scale(pr.HC, d)[1] if cost_layer else 1.0
    mid = depth // 2
    raw, nrm = [], []
    for _ in range(S):
        ops, params = [], []
        A_mid = None
        for l in range(depth):
            A = pool[int(rng.integers(len(pool)))]
            if cost_layer:
                # exp(-i c H^) = exp(-i (c/scale) H_C) up to a global phase from the mean
                ops.append(Op(pr.HC, len(params), 1.0 / scale))
                params.append(rng.uniform(0, 2 * np.pi) * C_COST)
            ops.append(Op(A, len(params), 1.0))
            if l == mid:
                k_mid, A_mid = len(params), A
            params.append(rng.uniform(0, 2 * np.pi))
        _, g = sv.energy_grad(ops, np.array(params), pr.psi0, pr.H, n_params=len(params))
        if A_mid.name not in norms:
            norms[A_mid.name] = np.sqrt(_hs2(A_mid, d))
        raw.append(g[k_mid])
        nrm.append(g[k_mid] / norms[A_mid.name])
    raw, nrm = np.array(raw), np.array(nrm)
    return {
        "depth": depth,
        "S": S,
        "cost_layer": bool(cost_layer),
        "mean": float(raw.mean()),
        "var": float(raw.var(ddof=1)),
        "var_norm": float(nrm.var(ddof=1)),
        "hs2_mean": float(np.mean([v**2 for v in norms.values()])),
    }


def during_growth(problem, state, S=200, seed=0):
    """Fixed structure of `state`; redraw trainable angles; derivatives w.r.t. first and last trainable angle."""
    pr = problem
    rng = np.random.default_rng(seed)
    ops = state.ops()
    n = state.n_params
    scale = cost_scale(pr.HC, pr.d)[1]
    cost_slots = {op.param for op in ops if op.gen is pr.HC and op.param is not None}
    first, last = [], []
    for _ in range(S):
        x = rng.uniform(0, 2 * np.pi, n)
        for k in cost_slots:
            x[k] = x[k] * C_COST / scale
        _, g = sv.energy_grad(ops, x, pr.psi0, pr.H, n_params=n)
        mix = [k for k in range(n) if k not in cost_slots]
        if mix:
            first.append(g[mix[0]])
            last.append(g[mix[-1]])
    return {
        "S": S,
        "var_first": float(np.var(first, ddof=1)) if first else None,
        "var_last": float(np.var(last, ddof=1)) if last else None,
    }
