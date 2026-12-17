"""Teaching narration for verbose runs (-vv): what the method is about to do, and in plain words what each step did.

intro(policy, problem)        printed once before step 1: the problem, the method's rule (from `hpcqc explain`),
                              the pool and the stop rule.
narrate(rec, prev, policy)    printed after every step: how the candidates were scored, what was chosen and why, what
                              changed in the circuit, what the optimiser did, the effect on the energy and quality
                              metrics, and on the algebra (dim g) and the metric rank.
stop_reason(reason)           the stop reason in words.
Everything is read from the step record the logger writes, so the narration describes exactly what happened.
"""

from __future__ import annotations

import textwrap

CHEM_ACC = 1.6e-3

SCORE = {  # selection rule -> how the candidates were scored
    "gradient": "by the energy gradient |dE/dtheta| = |2 Im<psi'|H G|psi'>| of each operator appended at theta = 0",
    "geometric_full": "by the natural gradient |(F^-1 g)_j| (Geo-ADAPT): the gradient corrected by the pool metric F, "
    "so operators that move the state in new directions count more",
    "geometric_diag": "by g_j / F_jj (diagonal natural gradient): gradient divided by how much the operator moves the "
    "state",
    "visibility": "by |g_j| / dG_j: the energy slope per unit of state motion (the gradient divided by the operator's "
    "spread in the current state); always <= 2 dH, the energy spread",
    "dla_weight": "by the gradient mixed with the growth of the Lie algebra (DLA in the loop)",
    "algebra_aware": "by |g| / (1 + lambda * algebra growth): gradient, penalised for enlarging the algebra",
    "random": "not at all: a random pool operator was taken (the control for gradient selection)",
}

STOP = [  # (substring of the stop reason, explanation)
    ("max|g| <", "every pool gradient is below eps: no single operator can lower the energy to first order"),
    ("||nu||_F <", "the natural-gradient norm sqrt(g F^-1 g) is below eps: Geo-ADAPT's convergence test"),
    ("max|nu| <", "every natural-gradient score is below eps"),
    ("error <", "the energy error is below the stop threshold: the exact ground state is reached"),
    ("p_max", "the step limit p_max was reached"),
    ("layers=", "the fixed number of feedback layers was run"),
    ("rounds=", "the fixed number of rounds was run"),
    ("iterations=", "the fixed number of iterations was run"),
    ("optimised", "the fixed ansatz was optimised once"),
    ("stalled", "the same operator won again and re-optimising changed nothing"),
    ("earlier form", "pruning brought the ansatz back to an earlier form: continuing would cycle"),
    ("oscillat", "the energy oscillated between rounds: the active set keeps changing without progress"),
    ("theta*", "the predicted angles of all candidates are ~0: no operator helps"),
    ("budget", "the measurement budget B is used up"),
    ("time_limit", "the wall-clock limit was reached"),
    ("energy gain", "adding another operator gained less than the tolerance"),
    ("adapter finished", "the official code finished its search; its best circuit was re-evaluated here"),
]


def _wrap(text, indent="      "):
    return textwrap.fill(text, width=110, initial_indent=indent, subsequent_indent=indent)


def _f(x, nd=4):
    return "-" if x is None else (f"{x:.{nd}g}" if isinstance(x, float) else str(x))


def intro_parts(policy, problem) -> list[dict]:
    """The introduction as sections [{"h": heading, "level": 0|1|2, "p": [paragraphs]}] (unwrapped; the console
    wraps them, the GUI renders them)."""
    from hpcqc.methods.explain import rule_text

    spec = policy.spec
    s = problem.summary()
    parts = [{"h": f"{spec.name}: {spec.doc}", "level": 0, "p": [f"{spec.reference}; {spec.code_source}"]}]
    prob = []
    if problem.E0 is not None:
        prob.append(
            f"Goal: minimise the energy <H>. Exact minimum E0 = {problem.E0:.6f}"
            + (" (Hartree; 'chemical accuracy' = error below 1.6 mHa)." if problem.kind == "molecule" else ".")
        )
    for k in ("start", "encoding", "graph", "weighted", "penalty"):
        if k in s and s[k] is not None:
            prob.append(f"{k}: {s[k]}")
    parts.append(
        {
            "h": f"the problem: {problem.name} ({problem.kind}; "
            + (f"{problem.n} qubits, " if problem.n else "")
            + f"dimension {problem.d})",
            "level": 1,
            "p": prob,
        }
    )
    parts.append({"h": "the method", "level": 1, "p": []})
    for title, text in rule_text(spec):
        parts.append({"h": title, "level": 2, "p": [p.strip() for p in text.split("\n\n") if p.strip()]})
    pool = policy.p.get("pool") or getattr(problem, "default_pool", None)
    if pool and pool in getattr(problem, "pools", {}):
        try:
            ops = problem.pool(pool)
            names = ", ".join(g.name for g in ops[:8]) + (", ..." if len(ops) > 8 else "")
            parts.append({"h": f"the pool '{pool}': {len(ops)} operators ({names})", "level": 1, "p": []})
        except Exception:  # noqa: BLE001 - the intro never stops a run
            pass
    parts.append(
        {
            "h": "reading the step lines",
            "level": 1,
            "p": [
                "k = step, +X = operator(s) added, E = energy, p = parameters, budget = measurement units used "
                "(sel = spent on choosing), dim g = dimension of the Lie algebra generated so far (how much of the "
                "state space the circuit can explore), rank = rank of the circuit's metric (independent directions "
                "the parameters can move the state in). With -vv each step is followed by a short explanation."
            ],
        }
    )
    return parts


def intro(policy, problem) -> list[str]:
    """The introduction as console lines (printed once before step 1 at -vv)."""
    L = []
    for sec in intro_parts(policy, problem):
        if sec["level"] == 0:
            L += ["", f"=== {sec['h']}"] + [f"    ({p})" for p in sec["p"]]
        elif sec["level"] == 1:
            L += ["", f"--- {sec['h']}"] + [_wrap(p) for p in sec["p"]]
        else:
            L += [f"    [{sec['h']}]"] + [_wrap(p) for p in sec["p"]]
    return L + [""]


def narrate_paragraphs(rec, prev, policy) -> list[str]:
    """What the step did, as unwrapped paragraphs (console: `narrate`; GUI: the live event stream)."""
    out = []
    sel = rec.get("selection") or {}
    rule = sel.get("rule")
    top = sel.get("top") or []
    n = rec.get("n_candidates")
    chosen = rec.get("chosen") or []
    if top and rule:
        how = SCORE.get(rule, f"by the rule '{rule}'")
        txt = f"Scored {n} candidates {how}." if n else f"Scored the candidates {how}."
        if rule != "random":
            best = top[0]
            txt += f" Best: {best[0]} (score {_f(best[1], 3)})"
            if len(top) > 1:
                txt += f"; runner-up {top[1][0]} ({_f(top[1][1], 3)})"
                if abs(best[1]) > 0 and abs(top[1][1] - best[1]) / abs(best[1]) < 0.02:
                    txt += " - nearly tied, the choice between them is arbitrary"
            txt += "."
        out.append(txt)
    if chosen:
        if chosen == ["reoptimize"]:
            out.append("Nothing was appended; the existing angles were optimised again.")
        elif rec.get("feedback"):
            fb = rec["feedback"]
            a = fb.get("A", fb.get("A_max"))
            out.append(
                f"Added one feedback layer (no optimiser). Its angle comes from the measured commutator "
                f"A = <i[H_d, H_p]> = {_f(a, 3)}; the next layer gets beta = -A, which keeps the energy falling."
            )
        else:
            dcost = rec.get("n_cost_layers", 0) - (prev or {}).get("n_cost_layers", 0)
            what = "Appended " + " + ".join(chosen)
            if dcost > 0:
                what += " behind a new cost layer exp(-i gamma H_C)"
            elif (
                prev is not None
                and rec.get("n_cost_layers") == prev.get("n_cost_layers")
                and rec.get("n_cost_layers", 0) > 0
            ):
                what += " without a cost layer"
            out.append(what + ".")
    o = rec.get("opt")
    if o:
        out.append(
            f"Re-optimised {rec.get('n_params')} angles with {o.get('steps')} natural-gradient steps of size "
            f"{o.get('eta')}."
            if o.get("method") == "qngd"
            else f"Re-optimised {rec.get('n_params')} angles: {o.get('nit')} optimiser iterations, "
            f"{o.get('nfev')} energy and {o.get('njev')} gradient evaluations ({o.get('units')} budget units)."
        )
    pr = rec.get("prune")
    if pr and pr.get("candidate"):
        verdict = (
            "removed it"
            if pr.get("removed")
            else ("removed it, then undid the removal (energy rose)" if pr.get("undone") else "kept it")
        )
        out.append(
            f"Pruning ({pr.get('rule')}): looked at {pr['candidate']} (value {_f(pr.get('value'), 3)}, "
            f"threshold {_f(pr.get('threshold'), 3)}) and {verdict}."
        )
    if prev is not None:
        dE = rec["E"] - prev["E"]
        m, mp = rec.get("metrics", {}), prev.get("metrics", {})
        eff = f"Energy {prev['E']:.6f} -> {rec['E']:.6f} ({'+' if dE >= 0 else ''}{dE:.3g})"
        if "err" in m and m["err"] is not None:
            eff += f"; error {m['err']:.3g}"
            if m["err"] < CHEM_ACC <= (mp.get("err") or 1):
                eff += " - chemical accuracy reached now"
        for k, name in (("r", "approximation ratio r"), ("p_opt", "P(optimal solution)"), ("feas", "P(feasible)")):
            if k in m and k in mp and abs(m[k] - mp[k]) > 1e-4:
                eff += f"; {name} {mp[k]:.3f} -> {m[k]:.3f}"
        if dE > 1e-9 and not rec.get("prune"):
            eff += " (the energy ROSE: the step did not help)"
        out.append(eff + ".")
        d, dp = rec.get("dla") or {}, prev.get("dla") or {}
        if d.get("dim") is not None and dp.get("dim") is not None and d["dim"] != dp["dim"]:
            out.append(
                f"Lie algebra: dim g {dp['dim']} -> {d['dim']} (the new operator lets the circuit reach "
                f"{'more' if d['dim'] > dp['dim'] else 'fewer'} directions)."
            )
        elif d.get("dim") is not None and dp.get("dim") is not None and chosen and chosen != ["reoptimize"]:
            out.append(
                f"Lie algebra unchanged (dim g = {d['dim']}): the new operator adds parameters but no new "
                "directions in the algebra."
            )
    rank, p = rec.get("metric_rank"), rec.get("n_params")
    if rank is not None and p and rank < p:
        out.append(f"Metric rank {rank} < {p} parameters: {p - rank} parameter direction(s) are redundant.")
    if rec.get("reached") and not (prev or {}).get("reached"):
        out.append("TARGET REACHED at this step.")
    return out


def narrate(rec, prev, policy) -> list[str]:
    return [_wrap(t) for t in narrate_paragraphs(rec, prev, policy)]


def stop_reason(reason: str | None) -> str:
    r = reason or ""
    for key, text in STOP:
        if key in r:
            return f"Stopped: {r} - {text}."
    return f"Stopped: {r}."
