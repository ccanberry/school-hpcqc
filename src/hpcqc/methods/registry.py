"""Method registry: the `MethodSpec` record, lookup, compatibility checks and policy construction.

The entries themselves live in `hpcqc.methods.catalog` (one table for all methods). Everything that needs to know
about methods (runner, demo, estimates, export, CLI) reads this registry; nothing keeps its own method list.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass, field

FAMILY_NAMES = {
    0: "static ansätze and controls",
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
    def uses_optimizer(self) -> bool:
        """False for feedback methods, for outer searches (they bring their own) and for NoVa-ADAPT, which grows like
        ADAPT but never trains."""
        return self.family not in (3, 4) and self.params.get("reopt") != "none"

    @property
    def is_variant(self) -> bool:
        return (
            "variant" in self.code_source
            or self.reference in ("this repo", "spec 7")
            or self.reference.startswith("plan")
        )


REGISTRY: dict[str, MethodSpec] = {}
_LOADED: list = []  # not empty: the catalogue and methods/extra have been imported
_LOADING: list = []  # not empty: the import is going on (a module that asks for the registry then gets it as it is)
PLUGINS: dict[str, list[str]] = {}  # file in plugins/methods/ -> the methods it registered
PLUGIN_ERRORS: dict[str, str] = {}  # file -> why it could not be loaded (the program works without it)
_LOAD_LOCK = threading.RLock()  # the GUI asks from several threads: the others wait until the registry is complete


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
    """Import the catalogue and the own methods in methods/extra once; returns the registry."""
    if not _LOADED:
        with _LOAD_LOCK:
            if not _LOADED and not _LOADING:
                import importlib
                import pkgutil

                _LOADING.append(True)
                try:
                    from hpcqc import paths
                    from hpcqc.methods import catalog, extra  # noqa: F401

                    own = set(paths.plugin_path(extra.__name__))
                    for m in pkgutil.iter_modules([x for x in extra.__path__ if x not in own]):
                        importlib.import_module(f"{extra.__name__}.{m.name}")
                    for m in pkgutil.iter_modules(sorted(own)):
                        load_plugin(m.name)
                    _LOADED.append(True)
                finally:
                    _LOADING.clear()
    return REGISTRY


def load_plugin(stem: str) -> list[str]:
    """Import plugins/methods/<stem>.py (again, if it changed) and return the methods that it registers. A plugin with
    a mistake is left out and named in PLUGIN_ERRORS: it must not stop the whole program."""
    import importlib

    for name in PLUGINS.pop(stem, []):
        REGISTRY.pop(name, None)
    PLUGIN_ERRORS.pop(stem, None)
    before, module = set(REGISTRY), f"hpcqc.methods.extra.{stem}"
    sys.modules.pop(module, None)
    importlib.invalidate_caches()
    try:
        importlib.import_module(module)
    except Exception as e:  # noqa: BLE001 - whatever is wrong in a file of somebody else
        for name in set(REGISTRY) - before:
            REGISTRY.pop(name)
        PLUGIN_ERRORS[stem] = f"{type(e).__name__}: {e}"
        print(f"hpcqc: the plugin methods/{stem}.py was not loaded: {PLUGIN_ERRORS[stem]}", file=sys.stderr)
        return []
    PLUGINS[stem] = sorted(set(REGISTRY) - before)
    return PLUGINS[stem]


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


WITH_COST = {"maxcut", "tsp", "chain", "qcbo", "nae3sat", "maxsat", "qubo"}  # problems that have a cost function


def compatible(spec: MethodSpec, problem) -> tuple[bool, str]:
    if not (spec.applies_to & problem.tags):
        return False, f"{spec.name} applies to {sorted(spec.applies_to)}, problem is {sorted(problem.tags)}"
    for need in spec.needs:
        if need == "cost_terms":  # the clauses of the cost function, e.g. one per edge
            if problem.kind != "qubit" or not problem.tags & WITH_COST:
                return False, f"{spec.name} leaves out terms of the cost; valid tours have no terms, only a length"
            continue
        if need not in problem.tags and not (
            need == "cost" and problem.kind in ("qubit", "feasible") and problem.tags & WITH_COST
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
