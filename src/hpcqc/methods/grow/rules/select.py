"""Selection rules beyond plain gradient: Geo-ADAPT (pool metric), DLA-in-the-loop scores, symmetry filters."""

from __future__ import annotations

import numpy as np

from hpcqc.sim import numpy_sv as sv


def geometric_scores(pol, psi_t, gens, g, ctx, full=True):
    """Geo-ADAPT (Sohail et al. 2026, arXiv:2603.10325, Sec. III, Eq. 3-4, Alg. 1; checked 2026-12-08):
    pool metric F_ij = Cov(O_i, O_j) at the current state, natural gradient nu = F^-1 g, select argmax |nu_j|,
    stop when ||nu||_F = sqrt(g^T F^-1 g) < eps. F^-1 is the pseudo-inverse (relative cutoff geo_rcond = 1e-6;
    eigenvalues below it amplify numerical noise into huge steps, found on H4) when geo_eps = 0 (default;
    the paper assumes F is positive definite), else (F + geo_eps I)^-1 (the pre-2026-12-08 default 1e-3).
    diag (our variant, not in the paper): nu_j = g_j / F_jj (+ geo_eps), norm sqrt(sum g_j^2 / F_jj)."""
    eps = pol.p["geo_eps"]
    M = len(gens)
    if full:
        F = sv.pool_metric(psi_t, gens, full=True)
        ctx.budget.charge("metric_element", 4 * M * (M + 1) // 2)
        Finv = (
            np.linalg.pinv(F, rcond=pol.p["geo_rcond"], hermitian=True)
            if eps == 0
            else np.linalg.inv(F + eps * np.eye(M))
        )
        nu = Finv @ g
        pol._geo_norm = float(np.sqrt(max(float(g @ nu), 0.0)))
        Fd = np.diag(F)
    else:
        Fd = sv.pool_metric(psi_t, gens, full=False)
        ctx.budget.charge("metric_diag", M)
        den = Fd + eps if eps > 0 else np.where(Fd > 1e-10, Fd, np.inf)
        nu = g / den
        pol._geo_norm = float(np.sqrt(max(float(g @ nu), 0.0)))
    jg, jn = int(np.argmax(np.abs(g))), int(np.argmax(np.abs(nu)))
    order = np.argsort(-np.abs(nu))[:5]
    pol._geo_info = {
        "agree_with_gradient": jg == jn,
        "argmax_g": gens[jg].name,
        "argmax_nu": gens[jn].name,
        "top_nu": [
            (gens[i].name, round(float(abs(nu[i])), 5), round(float(abs(g[i])), 5), round(float(Fd[i]), 5))
            for i in order
        ],
    }
    if ctx.trace and ctx.trace.v >= 2:
        ctx.trace.method_line(
            f"geo: argmax|g|={gens[jg].name} argmax|nu|={gens[jn].name} "
            f"{'same' if jg == jn else 'DIFFERENT'}; top (name,|nu|,|g|,F_jj): "
            f"{pol._geo_info['top_nu']}"
        )
    return np.abs(nu)


def dla_scores(pol, s, cands, g, ctx, mode):
    """DLA-in-the-loop selection (plan P4 a/b).
    dla_weight: |g|/max|g| + c * delta/delta_max
    algebra_aware (spec 7 optional): |g| / (1 + lambda * delta / d0)
    delta_j = dimension candidate j adds to the current ansatz algebra (tracker.delta; exact or capped)."""
    tr = ctx.tracker
    ag = np.abs(g)
    deltas = np.zeros(len(cands))
    if tr is None or tr.views is None:
        return ag
    # only score candidates that could win (avoid closures for hopeless ones)
    lam = pol.p["dla_lambda"]
    c = pol.p["dla_c"]
    for i, cand in enumerate(cands):
        if ag[i] < 1e-12:
            continue
        d, st = tr.delta(cand.gens[0], mode=pol.p["dla_delta"], time_cap_s=pol.p["dla_delta_cap_s"])
        deltas[i] = d if isinstance(d, (int, float, np.integer)) else np.nan  # None / worker error -> unknown
    unknown = np.isnan(deltas)
    if unknown.any():
        known_max = np.nanmax(deltas) if (~unknown).any() else 1.0
        deltas[unknown] = max(known_max, 1.0)
    if mode == "dla_weight":
        sc = ag / max(ag.max(), 1e-15) + c * deltas / max(deltas.max(), 1.0)
    else:
        d0 = pol.p["dla_d0"] or getattr(pol, "_d0", None) or _d0(ctx)
        pol._d0 = d0
        sc = ag / (1 + lam * deltas / max(d0, 1))
    s.info["extra"] = {
        "dla_select": "deltas top: "
        + ", ".join(f"{cands[i].name}:d={int(deltas[i])},|g|={ag[i]:.3g}" for i in np.argsort(-sc)[:5])
    }
    return sc


def _d0(ctx):
    """Dimension of the fixed-mixer algebra {H_C, mixer} (normaliser d0)."""
    from hpcqc.dla import dla_of

    pr = ctx.problem
    if pr.mixer is None:
        return 1
    r = dla_of(pr, [pr.HC, pr.mixer], time_cap_s=30)
    return r["dim"] or r["lower_bound"] or 1


def symmetry_filter(cands, problem, kind):
    """Keep candidates that commute with a symmetry: R (tour reversal), NSz (molecules), spinflip (X^n).
    kind="auto": R on the feasible TSP, NSz on molecules, spinflip on MaxCut / chains."""
    if kind == "auto":
        t = problem.tags
        kind = (
            "R"
            if problem.kind == "feasible"
            else ("NSz" if problem.kind == "molecule" else ("spinflip" if t & {"maxcut", "chain"} else None))
        )
        if kind is None:
            return list(cands)
    out = []
    for c in cands:
        g = c.gens[0]
        ok = True
        if kind == "R":
            R = problem.dla["R"]
            if g.kind == "perm":
                ok = np.array_equal(g.perm[R], R[g.perm]) and (g.mask is None or np.array_equal(g.mask[R], g.mask))
            else:
                M = g.dense()
                ok = np.allclose(M[np.ix_(R, R)], M)
        elif kind == "spinflip":
            if g.kind == "pauli":
                ok = all(bin(int(z)).count("1") % 2 == 0 for _, x, z in g.terms)
        elif kind == "NSz":
            n = problem.n
            b = np.arange(1 << n)
            N = np.array([bin(x).count("1") for x in b])
            Sz = np.array([sum((1 if w % 2 == 0 else -1) for w in range(n) if (x >> (n - 1 - w)) & 1) for x in b])
            M = g.dense()
            ok = np.allclose(M * (N[:, None] - N[None, :]), 0) and np.allclose(M * (Sz[:, None] - Sz[None, :]), 0)
        if ok:
            out.append(c)
    return out
