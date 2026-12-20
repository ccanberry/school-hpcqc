"""Selection rules beyond plain gradient: Geo-ADAPT (pool metric), DLA-in-the-loop scores, symmetry filters."""

from __future__ import annotations

import numpy as np

from hpcqc.sim import numpy_sv as sv


def visibility_scores(pol, psi_t, gens, g, ctx):
    """Visibility selection (our rule, not from a paper; FINDINGS 3.12 / 19). Robertson's inequality gives
    |g_j| = |<[H, G_j]>| <= 2 dH dG_j at the trial state, with dG_j = sqrt(Var G_j) = sqrt(F_jj) (the diagonal of
    the Geo-ADAPT pool metric). So c_j = |g_j| / (2 dH dG_j) is in [0, 1]: the correlation between the energy
    slope and the operator's motion, i.e. the energy decrease per unit of Fubini-Study distance the state moves.
    dH is the same for every candidate, so the rule ranks by |g_j| / dG_j. Compared with Geo-ADAPT diag
    (|g_j| / F_jj) it divides by the spread, not the variance; compared with the scale-free stop rule (3.12,
    s_j = |g_j| / (2 dH ||G_j||)) it uses the state's spread dG_j instead of the operator norm (dG_j <= ||G_j||,
    so c_j >= s_j). Candidates with Var(G_j) <= vis_tol ||G_j||^2 (the state is an eigenvector of G_j, so g_j = 0
    as well) score 0. Cost: 1 unit per candidate (metric_diag), as Geo-ADAPT diag."""
    M = len(gens)
    Fd = np.maximum(np.asarray(sv.pool_metric(psi_t, gens, full=False), dtype=float), 0.0)
    ctx.budget.charge("metric_diag", M)
    nrm2 = np.array([float(G.op_norm()) ** 2 for G in gens])
    ok = Fd > pol.p["vis_tol"] * nrm2
    dG = np.sqrt(np.where(ok, Fd, 1.0))
    score = np.where(ok, np.abs(g) / dG, 0.0)
    H = ctx.problem.H
    E = float(np.real(np.vdot(psi_t, H.matvec(psi_t))))
    dH = float(np.sqrt(max(float(np.real(np.vdot(H.matvec(psi_t), H.matvec(psi_t)))) - E * E, 0.0)))
    jg, jv = int(np.argmax(np.abs(g))), int(np.argmax(score))
    order = np.argsort(-score)[:5]
    pol._geo_info = {
        "agree_with_gradient": jg == jv,
        "argmax_g": gens[jg].name,
        "argmax_vis": gens[jv].name,
        "c_max": float(score[jv] / (2 * dH)) if dH > 1e-300 else None,
        "top_vis": [
            (gens[i].name, round(float(score[i]), 5), round(float(abs(g[i])), 5), round(float(dG[i] * ok[i]), 5))
            for i in order
        ],
    }
    if ctx.trace and ctx.trace.v >= 2:
        ctx.trace.method_line(
            f"visibility: argmax|g|={gens[jg].name} argmax|g|/dG={gens[jv].name} "
            f"{'same' if jg == jv else 'DIFFERENT'}; c_max={pol._geo_info['c_max']}; top (name,|g|/dG,|g|,dG): "
            f"{pol._geo_info['top_vis']}"
        )
    return score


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


D0_CAP = 2048  # the reference algebra stops at this size, never after a time; 6-dot MaxCut graphs (2046) stay exact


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
        + (f"; {int(unknown.sum())} of {len(cands)} sizes unknown after {pol.p['dla_delta_cap_s']:g} s, counted as the "
           "largest: this choice depends on the speed of the machine" if unknown.any() else "")
    }
    return sc


def dla_cap_size(ctx):
    """System size n for the cap c * n^k: qubits, or cities for the feasible-subspace TSP."""
    pr = ctx.problem
    return pr.n if pr.n else int((pr.meta or {}).get("cities") or max(2, round(np.log2(pr.d))))


def dla_cap_pick(pol, s, cands, g, order, ctx):
    """Hard algebra cap (select="dla_cap"; the thesis question "keep dim g polynomial"):
    walk the candidates in order of |g| and take the first whose addition keeps dim g <= cap, with
    cap = dla_cap_abs or dla_cap_c * n^dla_cap_power (n = qubits; cities for feasible TSP). Candidates already in
    the algebra (Delta = 0) always pass. Each test is an exact trial closure that stops just past the cap, so
    rejections are cheap; an unknown Delta (time cap) counts as a rejection. If no candidate with |g| >= eps
    fits, the run stops with reason "algebra cap". The DLA logger must be on (diagnostics.dla.enabled).
    The test needs the exact current dim g: a closure the logger left unfinished (time cap) is completed first,
    for at most dla_cap_finish_s; if it still is not exact the run stops ("dim g unknown"), because a cap checked
    against an incomplete basis would not be a cap."""
    tr = ctx.tracker
    if tr is None or not tr.enabled:
        raise RuntimeError("select=dla_cap needs the exact DLA logger (diagnostics: dla: enabled: true)")
    pr = ctx.problem
    if getattr(pol, "cost_layer", False) and pr.HC.name not in tr.gens:
        tr.add(pr.HC.name, pr.HC)  # the cost layer joins with the first operator: count it in the test (idempotent)
    if tr.views is None:  # empty algebra, no cost layer: any single operator gives dim 1
        return cands[int(order[0])], None
    n = dla_cap_size(ctx)
    cap = int(pol.p["dla_cap_abs"] or round(pol.p["dla_cap_c"] * n ** pol.p["dla_cap_power"]))
    cur = tr.current() or {}
    if cur.get("dim") is None and cur.get("status") == "timeout":
        cur = tr.finish(time_cap_s=pol.p["dla_cap_finish_s"]) or {}
    if cur.get("dim") is None:
        return None, (f"algebra cap: dim g unknown (closure {cur.get('status')} at >= {cur.get('lower_bound')}"
                      f" after {pol.p['dla_cap_finish_s']:g} s), so the cap cannot be checked")
    dim = int(cur["dim"])
    rejected = []
    for i in order:
        if abs(g[i]) < pol.eps:
            break
        room = cap - dim
        if room < 0:
            room = 0
        d, st = tr.delta(cands[i].gens[0], mode="full", time_cap_s=pol.p["dla_delta_cap_s"], limit=room)
        if isinstance(d, (int, float, np.integer)) and dim + d <= cap:
            info = s.info.get("extra") or {}
            info["dla_cap"] = (f"cap {cap} (= {pol.p['dla_cap_c']:g}*{n}^{pol.p['dla_cap_power']:g}"
                               if not pol.p["dla_cap_abs"] else f"cap {cap}") + \
                (f"): dim {dim} -> {dim + int(d)}; chose {cands[i].name} (|g| {abs(g[i]):.3g}, rank "
                 f"{len(rejected) + 1}); rejected {len(rejected)}: " + ", ".join(rejected[:6]))
            s.info["extra"] = info
            if rejected:
                s.info["selection"]["rule"] = f"dla_cap: best |g| would exceed the cap, took rank {len(rejected) + 1}"
            return cands[i], None
        rejected.append(f"{cands[i].name}(+{'?' if d is None else ('>' if d > room else '') + str(int(d))})")
    s.info["extra"] = {"dla_cap": f"cap {cap}, dim {dim}: no candidate with |g| >= {pol.eps:g} fits; rejected "
                                  f"{len(rejected)}: " + ", ".join(rejected[:6])}
    return None, f"algebra cap: every candidate with |g| >= {pol.eps:g} would push dim g above {cap}"


def _d0(ctx):
    """Dimension of the fixed-mixer algebra {H_C, mixer} (normaliser d0), at most D0_CAP. It used to stop after 30 s and
    then returned 720-1517 instead of 2046 for 6-dot MaxCut, depending on the load of the machine (FINDINGS 22.33)."""
    from hpcqc.dla import dla_of

    pr = ctx.problem
    if pr.mixer is None:
        return 1
    r = dla_of(pr, [pr.HC, pr.mixer], dim_cap=D0_CAP)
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
