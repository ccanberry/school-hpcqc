"""Exact dynamical-Lie-algebra diagnostics. Entry points: AlgebraTracker (incremental, per step) and dla_of
(one-shot). Never float closures in the harness (legacy_float.py is frozen for benchmark D1 only)."""
from hpcqc.diagnostics.dla.tracker import AlgebraTracker, DlaResult  # noqa: F401


def dla_of(problem, gens, names=None, **kw):
    """One-shot exact DLA of a generator list on a problem (in-process). Returns the result dict."""
    kw.setdefault("time_cap_s", None)
    kw.setdefault("worker", False)
    kw.setdefault("hint_gens", gens)
    t = AlgebraTracker(problem, **kw)
    r = None
    for i, g in enumerate(gens):
        r = t.add(names[i] if names else f"{g.name}#{i}", g)
    t.close()
    return dict(r.refresh()) if r is not None else None
