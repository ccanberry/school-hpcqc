"""Pruning rules (Family 2, post_accept hook).

pruned_adapt  Vaquero-Sabater et al. 2025 (arXiv:2504.04652), Sec. 3, Eq. 2-5, Alg. 1 (checked 2026-12-08):
              decision factor f_i = F1(theta_i) F2(x_i) = exp(-alpha x_i) / theta_i^2, x_i = i / N (position i = 1..N
              in the ansatz, alpha = 10); the operator j with the largest f_j is removed if |theta_j| < tau,
              tau = 0.1 * mean(|theta| of the N_L = 4 most recently added operators); at most one removal per
              iteration; no re-optimisation and no undo (the energy is re-evaluated once, 1 unit).
              Stops (paper Sec. 2, criteria 1 and 3): the newest operator's optimised coefficient is zero
              (|theta| < 1e-8), or the removed operator is the newest one (the ansatz is back to its previous form,
              so the same operator would be selected and removed again). `prune_cycle_stop` (ours, off): also stop when
              the ansatz after a removal has the same operators as at any earlier time (H4 showed a 2-cycle A,B -> B ->
              B,A -> A -> A,B). It was always on before 27 December 2026 and also ended runs that still improved.
              For QAOA-type layers theta is the mixer angle and the removed layer's gamma is added to the next
              cost layer (our extension; the paper is VQE only).
pruned_adapt_spec  the spec 7 rule (the pre-2026-12-08 implementation): among operators older than the last m
              layers take the smallest |beta|; remove if |beta| < kappa * mean(|beta| of the last m layers); undo
              if the energy got worse by more than 1e-6.
ha_adapt      He et al. 2026, see methods/grow/ha_adapt.py (own policy). `ha_adapt_placeholder` keeps the old rule:
              Delta E_l = E(theta_l -> 0) - E (1 unit each); remove argmin if Delta E_l < alpha * max|g|; undo rule.
algebraic     pruned_adapt_spec, but remove only if the removal does not shrink the ansatz algebra (plan P4 e).
"""

from __future__ import annotations

import numpy as np

from hpcqc.core.ties import best


def _fixed(pol):
    """chance only decides between new operators; between equally good candidates for removal the first one goes"""
    return "first" if pol.p["ties"] == "random" else pol.p["ties"]


def _mixer_slot(L):
    return 1 if L.meta.get("cost") else 0


def _beta(s, i):
    L = s.layers[i]
    return float(s.layer_params(i)[_mixer_slot(L)]) if len(L.params) > _mixer_slot(L) else 0.0


def _remove_with_merge(s, i):
    """Remove layer i; for cost layers add its gamma to the next cost layer. Returns an undo closure."""
    saved = s.copy()
    L = s.layers[i]
    gamma = s.layer_params(i)[0] if L.meta.get("cost") else None
    s.remove_layer(i)
    if gamma is not None:
        for j in range(i, len(s.layers)):
            if s.layers[j].meta.get("cost"):
                off = s.offsets()[j]
                s.params[off] += gamma
                break
    return saved


def apply(rule, pol, s, ctx):
    pr = ctx.problem
    m = pol.p["prune_m"]
    n = len(s.layers)
    if n <= (1 if rule == "pruned_adapt" else m):
        return s
    old = list(range(max(n - m, 0)))
    recent = list(range(n - m, n))
    E_before = s.E
    rec = {"rule": rule}
    if rule == "pruned_adapt":
        if abs(_beta(s, n - 1)) < pol.p["prune_zero_tol"]:  # criterion 1: newest coefficient optimised to zero
            pol._prune_stop = "the newest coefficient is zero (Vaquero-Sabater 2025 criterion 1)"
        allb = np.array([abs(_beta(s, i)) for i in range(n)])
        x = np.arange(1, n + 1) / n
        f = np.exp(-pol.p["prune_alpha"] * x) / np.maximum(allb, 1e-150) ** 2
        i = best(f, _fixed(pol))
        thr = pol.p["prune_kappa"] * float(np.mean(allb[-m:]))
        rec.update(candidate=s.layers[i].name, position=i + 1, value=float(allb[i]), f=float(f[i]), threshold=thr)
        if allb[i] >= thr:
            rec["removed"] = False
            s.info["prune"] = rec
            return s
        _remove_with_merge(s, i)
        s.refresh(ctx)
        ctx.budget.charge("expectation", 1)
        rec.update(removed=True, undone=False, dE=float(s.E - E_before))
        if i == n - 1:  # paper's convergence criterion 3: the ansatz is back to its previous form
            pol._prune_stop = "the last operator was removed (Vaquero-Sabater 2025 criterion 3)"
        sig = tuple(L.name for L in s.layers)
        seen = pol.__dict__.setdefault("_prune_seen", set())
        if (
            pol.p["prune_cycle_stop"] and sig in seen
        ):  # criterion 3 generalised (ours): the ansatz repeats an earlier form -> add/remove cycle
            pol._prune_stop = "the ansatz returned to an earlier form (criterion 3, generalised to cycles)"
        seen.add(sig)
        s.info["prune"] = rec
        if ctx.trace:
            ctx.trace.method_line(f"prune[{rule}] {rec}", 2)
        return s
    if rule in ("pruned_adapt_spec", "algebraic"):
        betas = np.array([abs(_beta(s, i)) for i in old])
        j = best(-betas, _fixed(pol))
        i = old[j]
        thr = pol.p["prune_kappa"] * float(np.mean([abs(_beta(s, k)) for k in recent]))
        rec.update(candidate=s.layers[i].name, value=float(betas[j]), threshold=thr)
        if betas[j] >= thr:
            rec["removed"] = False
            s.info["prune"] = rec
            return s
        if rule == "algebraic" and not _algebra_kept(s, i, ctx, rec):
            rec["removed"] = False
            rec["blocked_by_algebra"] = True
            s.info["prune"] = rec
            return s
    elif rule == "ha_adapt_placeholder":
        gmax = float(s.info.get("selection", {}).get("max_grad", 0.0)) if s.info.get("selection") else 0.0
        tau = pol.p["ha_alpha"] * gmax
        dE = []
        ops = s.ops()
        for i in old:
            x = s.params.copy()
            off = s.offsets()[i]
            sl = _mixer_slot(s.layers[i])
            x[off + sl] = 0.0
            dE.append(ctx.engine.energy(ops, x, pr.psi0, pr.H) - s.E)
        ctx.budget.charge("expectation", len(old))
        j = best(-np.array(dE), _fixed(pol))
        i = old[j]
        rec.update(candidate=s.layers[i].name, value=float(dE[j]), threshold=tau)
        if dE[j] >= tau:
            rec["removed"] = False
            s.info["prune"] = rec
            return s
    else:
        raise ValueError(rule)
    saved = _remove_with_merge(s, i)
    s.refresh(ctx)
    ctx.budget.charge("expectation", 1)
    if s.E > E_before + pol.p["prune_undo_tol"]:
        rec.update(removed=False, undone=True, dE=float(s.E - E_before))
        s.__dict__.update(saved.__dict__)
    else:
        rec.update(removed=True, undone=False, dE=float(s.E - E_before))
    s.info["prune"] = rec
    if ctx.trace:
        ctx.trace.method_line(f"prune[{rule}] {rec}", 2)
    return s


def _algebra_kept(s, i, ctx, rec):
    """True if removing layer i keeps the generator set's algebra dimension (exact, capped)."""
    from hpcqc.dla import dla_of

    names = s.gen_counter()
    gens_i = [g.name for g in s.layers[i].gens()]
    lost = [nm for nm in gens_i if names[nm] == 1]
    if not lost:
        rec["algebra"] = "not the last copy"
        return True
    keep = [s.gen_objs[nm] for nm in names if nm not in lost]
    allg = [s.gen_objs[nm] for nm in names]
    cap = ctx.diag.get("prune_dla_cap_s", 10)
    a = dla_of(ctx.problem, allg, time_cap_s=cap)
    b = dla_of(ctx.problem, keep, time_cap_s=cap) if keep else {"dim": 0}
    rec["algebra"] = f"{a['dim']} -> {b['dim']}"
    return a["dim"] is not None and a["dim"] == b["dim"]
