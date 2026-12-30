"""Problem dataclass and registry.

A Problem bundles everything a policy needs: the objective H (a Generator), the QAOA cost generator HC, the
start state, the default fixed mixer, the pools that make sense, solution metrics, and DLA information.
`kind` is one of 'qubit' (statevector over n qubits), 'feasible' (TSP feasible subspace), 'molecule' (qubit
statevector with chemistry metrics). Methods declare which kinds they apply to.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class Problem:
    name: str
    kind: str  # 'qubit' | 'feasible' | 'molecule'
    d: int
    H: Any  # Generator: objective (energy = <H>)
    psi0: np.ndarray
    n: int | None = None  # qubits (None for feasible)
    HC: Any = None  # generator of the QAOA cost layer (default: H)
    mixer: Any = None  # default fixed mixer generator
    pools: dict[str, Callable[[], list]] = field(default_factory=dict)
    default_pool: str | None = None
    E0: float | None = None  # ground energy (objective space)
    metrics_fn: Callable[[np.ndarray], dict] | None = None
    target_fn: Callable[[dict], bool] | None = None
    labels_fn: Callable[[int], str] | None = None
    dla: dict = field(default_factory=dict)  # space info, structure id, sector helpers
    tags: set = field(default_factory=set)
    meta: dict = field(default_factory=dict)
    offset: float = 0.0  # constant dropped from H (absolute energy = <H> + offset)

    def __post_init__(self):
        if self.HC is None:
            self.HC = self.H
        self.tags = set(self.tags) | {self.kind}

    def energy(self, psi) -> float:
        return float(np.real(np.vdot(psi, self.H.matvec(psi))))

    def metrics(self, psi) -> dict:
        m = {"E": self.energy(psi)}
        if self.offset:
            m["E_abs"] = m["E"] + self.offset
        if self.E0 is not None:
            m["err"] = m["E"] - self.E0
        if self.metrics_fn is not None:
            m.update(self.metrics_fn(psi))
        return m

    def reached(self, m: dict) -> bool:
        return bool(self.target_fn(m)) if self.target_fn else False

    def pool(self, name: str | None = None) -> list:
        name = name or self.default_pool
        if name not in self.pools:
            raise KeyError(f"pool {name!r} not available for {self.name}; have {sorted(self.pools)}")
        return self.pools[name]()

    def label(self, b: int) -> str:
        return self.labels_fn(b) if self.labels_fn else str(b)

    def summary(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "d": self.d,
            "n": self.n,
            "E0": self.E0,
            "tags": sorted(self.tags),
            **{k: v for k, v in self.meta.items() if _jsonable(v)},
        }


def _jsonable(v):
    return isinstance(v, (int, float, str, bool, list, tuple, type(None)))


def default_cost_layer(problem):
    """Does a QAOA-style cost layer exp(-i gamma H_C) belong in front of each mixer for this problem?"""
    return problem.kind in ("qubit", "feasible") and bool(problem.tags & {"maxcut", "tsp", "chain", "qubo"})


def default_pmax(problem, pool_name):
    """Default step limit of ADAPT-type growth on this problem."""
    t = problem.tags
    if "molecule" in t:
        return 80 if pool_name == "qubit" else 40
    if "chain" in t:
        return 3 * problem.n
    if "tsp" in t:
        return 60
    return 40


PROBLEM_TYPES: dict[str, Callable[..., Problem]] = {}


def register(name):
    def deco(f):
        PROBLEM_TYPES[name] = f
        return f

    return deco


def load_problem_types() -> dict[str, Callable[..., Problem]]:
    from hpcqc.problems import chains, maxcut, maxsat, mis, molecules, nae3sat, qcbo, qubo, spin, tsp  # noqa: F401  (registration)

    return PROBLEM_TYPES


def allowed_params(ptype: str) -> set[str]:
    import inspect

    sig = inspect.signature(load_problem_types()[ptype])
    return {p for p, v in sig.parameters.items() if v.kind != inspect.Parameter.VAR_KEYWORD} | {"seed"}


def resolve_spec(spec: dict) -> dict:
    """Expand a preset and check the parameters: {'preset': 'h4', 'bond': 2.0} -> full spec with `type`."""
    from hpcqc.problems.presets import PRESETS

    spec = dict(spec)
    if "preset" in spec:
        name = spec.pop("preset")
        if name not in PRESETS:
            import difflib

            close = difflib.get_close_matches(name, PRESETS, n=3)
            raise KeyError(f"unknown preset {name!r}" + (f"; did you mean {', '.join(close)}?" if close else ""))
        spec = {**PRESETS[name], **spec}
    t = spec.get("type")
    if t not in load_problem_types():
        raise KeyError(f"unknown problem type {t!r}; have {sorted(PROBLEM_TYPES)}")
    bad = set(spec) - {"type"} - allowed_params(t)
    if bad:
        raise TypeError(f"problem type {t!r} has no parameter(s) {sorted(bad)}; allowed: {sorted(allowed_params(t))}")
    return spec


def problem_traits(spec: dict):
    """What decides whether a method can run on `spec` (kind, tags), without building a large molecule.

    Building H8 takes 14 s and H10 several GB (pools, exact reference energy), and a config check needs neither.
    Small molecules and every other problem type build in well under a second and are built, so a bad geometry of a
    small molecule (SCF guard) is still reported by the check; for large ones it is reported when the run starts."""
    from types import SimpleNamespace

    full = resolve_spec(spec)
    if full["type"] != "molecule":
        return make_problem(spec)
    from hpcqc.problems.molecules import n_qubits

    n, start = n_qubits(full.get("name", "H2")), full.get("start", "hf")
    if n <= 10:
        return make_problem(spec)
    if start not in ("hf", "driver"):
        raise ValueError(start)
    tags = {"molecule", "qubit"} | ({"driver_start"} if start == "driver" else set())
    return SimpleNamespace(kind="molecule", tags=tags, n=n, d=1 << n)


def make_problem(spec: dict) -> Problem:
    """spec = {'type': 'maxcut', 'n': 6, 'seed': 9000, ...} or {'preset': 'maxcut6', ...overrides}."""
    spec = resolve_spec(spec)
    t = spec.pop("type")
    f = PROBLEM_TYPES[t]
    import inspect

    if "seed" in spec and "seed" not in inspect.signature(f).parameters:
        spec.pop("seed")  # deterministic problem (molecule, spin): a seed has no effect
    return f(**spec)
