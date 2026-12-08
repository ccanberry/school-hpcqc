"""Method registry: the `MethodSpec` record, lookup, compatibility checks and policy construction.

The entries themselves live in `hpcqc.methods.catalog` (one table for all methods). Everything that needs to know
about methods (runner, demo, estimates, export, CLI) reads this registry; nothing keeps its own method list.
"""

from __future__ import annotations

from dataclasses import dataclass, field

FAMILY_NAMES = {
    0: "static ansaetze and controls",
    1: "grow from a pool",
    2: "grow and prune",
    3: "feedback (no optimiser)",
    4: "outer search (official codes)",
}


@dataclass
class MethodSpec:
    name: str
    family: int  # 0 = static/control, 1..4 = review families
    applies_to: set  # problem tags the method can run on
    factory: type  # the policy class
    defaults: dict  # parameters that distinguish this method from its class defaults
    reference: str
    code_source: str
    needs: set = field(default_factory=set)  # extra problem tags required, e.g. {"driver_start"}
    doc: str = ""  # one line
    demo: tuple | None = None  # (preset, params, what to look for)
    proxy: dict = field(default_factory=dict)  # lane -> measured method key, for run-time estimates
    dla: str = "grow"  # DLA cost class for estimates: grow | fixed
    rounds: int | None = None  # default rounds for estimates

    @property
    def params(self) -> dict:
        """All parameters with their defaults (class defaults overridden by this method's own)."""
        return {**(getattr(self.factory, "defaults", {}) or {}), **self.defaults}

    @property
    def is_variant(self) -> bool:
        return (
            "variant" in self.code_source
            or self.reference in ("this repo", "spec 7")
            or self.reference.startswith("plan")
        )


REGISTRY: dict[str, MethodSpec] = {}


def add(
    name,
    cls,
    family,
    *,
    applies,
    reference="",
    code_source="",
    doc="",
    needs=(),
    demo=None,
    proxy=None,
    dla="grow",
    rounds=None,
    params=None,
):
    if name in REGISTRY:
        raise ValueError(f"method {name!r} registered twice")
    REGISTRY[name] = MethodSpec(
        name,
        family,
        set(applies),
        cls,
        dict(params or {}),
        reference,
        code_source,
        set(needs),
        doc or (cls.__doc__ or "").strip().split("\n")[0],
        demo,
        dict(proxy or {}),
        dla,
        rounds,
    )
    return REGISTRY[name]


def load_methods() -> dict[str, MethodSpec]:
    """Import the catalogue once; returns the registry."""
    if not REGISTRY:
        from hpcqc.methods import catalog  # noqa: F401
    return REGISTRY


def get(name: str) -> MethodSpec:
    reg = load_methods()
    if name not in reg:
        import difflib

        close = difflib.get_close_matches(name, reg, n=3)
        raise KeyError(
            f"unknown method {name!r}"
            + (f"; did you mean {', '.join(close)}?" if close else "; `hpcqc list methods` shows all")
        )
    return reg[name]


def compatible(spec: MethodSpec, problem) -> tuple[bool, str]:
    if not (spec.applies_to & problem.tags):
        return False, f"{spec.name} applies to {sorted(spec.applies_to)}, problem is {sorted(problem.tags)}"
    for need in spec.needs:
        if need not in problem.tags and not (
            need == "cost" and problem.kind in ("qubit", "feasible") and problem.tags & {"maxcut", "tsp", "chain"}
        ):
            return False, f"{spec.name} needs {need}"
    return True, ""


def make_policy(name, **params):
    spec = get(name)
    allowed = set(spec.params)
    unknown = set(params) - allowed
    if allowed and unknown:
        import difflib

        hints = {u: difflib.get_close_matches(u, allowed, n=1) for u in unknown}
        hint = "; ".join(f"{u} -> {h[0]}?" for u, h in hints.items() if h)
        raise ValueError(
            f"{name}: unknown parameter(s) {sorted(unknown)}"
            + (f" ({hint})" if hint else "")
            + f"; `hpcqc explain {name}` lists the parameters"
        )
    pol = spec.factory(**{**spec.defaults, **params})
    pol.name, pol.family = name, spec.family
    pol.spec = spec
    return pol


def by_family() -> dict[int, list[MethodSpec]]:
    out: dict[int, list[MethodSpec]] = {}
    for s in load_methods().values():
        out.setdefault(s.family, []).append(s)
    return out
