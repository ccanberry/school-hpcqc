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
    kind: str                                   # 'qubit' | 'feasible' | 'molecule'
    d: int
    H: Any                                      # Generator: objective (energy = <H>)
    psi0: np.ndarray
    n: int | None = None                        # qubits (None for feasible)
    HC: Any = None                              # generator of the QAOA cost layer (default: H)
    mixer: Any = None                           # default fixed mixer generator
    pools: dict[str, Callable[[], list]] = field(default_factory=dict)
    default_pool: str | None = None
    E0: float | None = None                     # ground energy (objective space)
    metrics_fn: Callable[[np.ndarray], dict] | None = None
    target_fn: Callable[[dict], bool] | None = None
    labels_fn: Callable[[int], str] | None = None
    dla: dict = field(default_factory=dict)     # space info, structure id, sector helpers
    tags: set = field(default_factory=set)
    meta: dict = field(default_factory=dict)
    offset: float = 0.0                         # constant dropped from H (absolute energy = <H> + offset)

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
        return {"name": self.name, "kind": self.kind, "d": self.d, "n": self.n, "E0": self.E0,
                "tags": sorted(self.tags), **{k: v for k, v in self.meta.items() if _jsonable(v)}}


def _jsonable(v):
    return isinstance(v, (int, float, str, bool, list, tuple, type(None)))


PROBLEM_TYPES: dict[str, Callable[..., Problem]] = {}


def register(name):
    def deco(f):
        PROBLEM_TYPES[name] = f
        return f
    return deco


def make_problem(spec: dict) -> Problem:
    """spec = {'type': 'maxcut', 'n': 6, 'seed': 9000, ...} or {'preset': 'maxcut6'}."""
    from hpcqc.problems import maxcut, tsp, chains, spin, molecules  # noqa: F401  (registration)
    from hpcqc.problems.presets import PRESETS
    spec = dict(spec)
    if "preset" in spec:
        base = dict(PRESETS[spec.pop("preset")])
        base.update(spec)
        spec = base
    t = spec.pop("type")
    return PROBLEM_TYPES[t](**spec)
