"""Explain a method in words: what it does, from which paper, with which parameters (`hpcqc explain METHOD`).

The text is assembled from the code itself, so it cannot drift from what runs: the catalogue entry (reference,
code source, demo), the parameters (class defaults and the values this method sets), and the docstrings of exactly
the rules this method uses (selection, step, angle and pruning rules for ADAPT-type methods; the class / module
docstring otherwise). Those docstrings state the paper's equations and sections.
"""

from __future__ import annotations

import inspect
import re
import textwrap

from hpcqc.methods.registry import FAMILY_NAMES, get, load_methods

ADAPT_LOOP = """\
Every step: (1) score every operator G_j of the pool at the current state; (2) select one (or several) by the
selection rule; (3) append exp(-i theta G_j) at theta = 0 (QAOA-type problems: after a cost layer exp(-i gamma H_C));
(4) {reopt}; (5) stop when the scores fall below eps, the target is reached, or p_max steps.
Scores use the trial state psi' = exp(-i gamma0 H_C) psi (cost layer) or psi (VQE). The gradient of a new operator at
theta = 0 is g_j = 2 Im <psi'| H G_j |psi'> (2 measurement units per candidate)."""

SELECT_TEXT = {
    "gradient": "Selection: argmax_j |g_j|, the operator whose angle lowers the energy fastest at theta = 0.",
    "random": "Selection: a uniformly random pool operator (the control: no scoring, 0 selection units).",
}


def _doc(obj) -> str:
    return inspect.cleandoc(obj.__doc__ or "")


def _paragraph(doc: str, key: str) -> str:
    """The paragraph of a 'key   text' docstring table that starts with `key` (continuation lines included)."""
    lines, out, on = doc.splitlines(), [], False
    for ln in lines:
        head = re.match(r"^(\S+)\s{2,}", ln)
        if head:
            on = head.group(1) == key
        elif ln and not ln.startswith(" "):
            on = False
        if on:
            out.append(ln)
    return "\n".join(out)


def rule_text(spec) -> list[tuple[str, str]]:
    """[(title, text)] describing the rules of a method, from the docstrings of the code that implements them."""
    from hpcqc.methods.grow import adapt

    p = spec.params
    cls = spec.factory
    out = []
    if cls is adapt.AdaptPolicy:
        reopt = (
            "set the new angle by the angle rule below; earlier angles stay fixed (no optimiser)"
            if p.get("reopt") == "none"
            else "re-optimise all angles with the configured optimiser"
        )
        out.append(("ADAPT loop", ADAPT_LOOP.format(reopt=reopt)))
        sel = p.get("select", "gradient")
        if sel in SELECT_TEXT:
            out.append(("selection", SELECT_TEXT[sel]))
        elif sel == "dla_cap":
            from hpcqc.methods.grow.rules.select import dla_cap_pick

            out.append(("selection (hard algebra cap)", _doc(dla_cap_pick)))
        elif sel.startswith("geometric"):
            from hpcqc.methods.grow.rules.select import geometric_scores

            out.append(("selection (Geo-ADAPT)", _doc(geometric_scores)))
            out.append(("inner optimiser", _doc(adapt.AdaptPolicy._inner)))
        else:
            from hpcqc.methods.grow.rules.select import dla_scores

            out.append(("selection (DLA in the loop)", _doc(dla_scores)))
        if p.get("ceo_variant") == "mixed":
            out.append(("CEO-ADAPT-VQE*", _doc(adapt.AdaptPolicy._ceo_mvp)))
        if p.get("step_rule") == "tetris":
            from hpcqc.methods.grow.rules.step import tetris_pick

            out.append(("step rule (TETRIS)", _doc(tetris_pick)))
        if p.get("step_rule") == "dynamic":
            out.append(("step rule (Dynamic-ADAPT-QAOA)", _doc(adapt.AdaptPolicy._dynamic_scores)))
        if p.get("reopt") == "none":
            from hpcqc.methods.feedback import nova

            out.append(("angle rule (NoVa-ADAPT)", _doc(nova)))
        if p.get("prune"):
            from hpcqc.methods.grow.rules import prune

            key = {"ha_adapt_placeholder": "ha_adapt"}.get(p["prune"], p["prune"])
            out.append((f"pruning rule ({p['prune']})", _paragraph(_doc(prune), key) or _doc(prune)))
        if p.get("sat_stop"):
            out.append(("saturation rule", _paragraph(_doc(adapt), "sat_stop")))
    else:
        mod = inspect.getmodule(cls)
        text = _doc(mod) if mod is not None and len(_doc(mod)) > len(_doc(cls)) else _doc(cls)
        out.append(("how it works", text))
    return out


# ADAPT parameters that belong to one rule: shown only for methods that use that rule
RULE_GROUPS = {
    "geo_": lambda p: str(p.get("select", "")).startswith("geometric"),
    "dyn_": lambda p: p.get("step_rule") == "dynamic",
    "prune_": lambda p: bool(p.get("prune")),
    "ha_alpha": lambda p: p.get("prune") == "ha_adapt_placeholder",
    "dla_": lambda p: p.get("select") in ("dla_weight", "algebra_aware"),
    "sat_": lambda p: bool(p.get("sat_stop")),
    "ceo_": lambda p: bool(p.get("ceo_variant")),
    "tetris_": lambda p: p.get("step_rule") == "tetris",
    "nova_eta": lambda p: p.get("reopt") == "none",
    "angle_rule": lambda p: p.get("reopt") == "none",
}


def parameters(spec, all_params: bool = False) -> tuple[list[tuple[str, object, bool]], int]:
    """([(name, value, set_by_this_method)], number hidden): own settings first, then the parameters that matter
    for this method's rules; parameters of rules the method does not use are hidden unless all_params."""
    own = set(spec.defaults)
    p = spec.params
    shown, hidden = [], 0
    for k, v in p.items():
        grp = next((g for g in RULE_GROUPS if k.startswith(g)), None)
        if all_params or k in own or grp is None or RULE_GROUPS[grp](p):
            shown.append((k, v, k in own))
        else:
            hidden += 1
    return sorted(shown, key=lambda t: (not t[2], t[0])), hidden


def related(spec) -> list:
    return [
        s
        for s in load_methods().values()
        if s.name != spec.name
        and s.factory is spec.factory
        and (s.reference.split()[0] == spec.reference.split()[0] or s.doc.split(":")[0] == spec.doc.split(":")[0])
    ]


def explain(name: str, all_params: bool = False) -> str:
    s = get(name)
    L = [
        f"{s.name} — {s.doc}",
        "",
        f"family     {s.family}: {FAMILY_NAMES.get(s.family, '?')}",
        f"reference  {s.reference}",
        f"code       {s.code_source}",
        f"runs on    {', '.join(sorted(s.applies_to))}"
        + (f"  (needs: {', '.join(sorted(s.needs))})" if s.needs else ""),
        f"class      {s.factory.__module__}.{s.factory.__name__}",
    ]
    if s.is_variant:
        L.append("note       a variant (spec / earlier / our rule), not a paper method; see `code` above")
    for title, text in rule_text(s):
        L += ["", f"## {title}", textwrap.indent(text, "  ")]
    L += ["", "## parameters (* = set by this method; override with --set name=value or params: in a config)"]
    shown, hidden = parameters(s, all_params)
    for k, v, own in shown:
        L.append(f"  {'*' if own else ' '} {k:22s} {'auto (problem default)' if v is None else repr(v)}")
    if hidden:
        L.append(f"    (+ {hidden} parameters of rules this method does not use: `hpcqc explain {s.name} --all`)")
    if s.demo:
        pre, params, note = s.demo
        extra = " ".join(f"--set {k}={v}" for k, v in params.items())
        L += [
            "",
            "## try it",
            f"  hpcqc try {s.name}{' ' + extra if extra else ''}        "
            f"(default problem {pre}; add -vv to see every step explained)",
            f"  look for: {note}",
        ]
    rel = related(s)
    if rel:
        L += ["", "## related methods"] + [f"  {r.name:24s} {r.doc}" for r in rel]
    return "\n".join(L)
