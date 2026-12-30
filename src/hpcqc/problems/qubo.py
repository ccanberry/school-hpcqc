"""Quadratic cost of yes/no variables without constraints (QUBO): MaxCut's neighbour with terms for single variables.

    minimise F(x) = sum_i q_i x_i + sum_(i<j) q_ij x_i x_j,  x_i in {0, 1},  all q drawn uniformly from [-1, 1];
    density: share of the pairs that have a term.

Unlike MaxCut the cost changes when all variables are turned, so there is one best answer and no mirror image, and
single-variable operators can have a slope at the start.
p1 = chance of an answer within 1 % of the range (worst minus best) of the best one, as for MaxCut. Same target rule as
MaxCut (p1 >= target_p)."""

from __future__ import annotations

import numpy as np

from hpcqc.core.generators import PauliSum
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register
from hpcqc.problems.qcbo import bits_table, ising


@register("qubo")
def qubo(n=12, density=1.0, single=1.0, seed=9000, target_p=0.75, name=None):
    """single: factor on the terms of single variables in the Ising form (1: as drawn, 0: none, which is a spin
    glass)."""
    rng = np.random.default_rng([int(seed), 77])
    n = int(n)
    lin = rng.uniform(-1, 1, n)
    quad = {
        (i, j): float(v)
        for i in range(n)
        for j in range(i + 1, n)
        for v, keep in [(rng.uniform(-1, 1), rng.random() < density)]
        if keep
    }
    terms, off = ising(n, 0.0, lin, quad)
    if single != 1.0:
        terms = [(c * single if bin(z).count("1") == 1 else c, x, z) for c, x, z in terms]
        terms = [t for t in terms if t[0]]
    x = 1 - 2 * bits_table(n)  # +1 / -1
    E = np.zeros(1 << n)
    b = np.arange(1 << n)
    for c, _, z in terms:
        sign = np.ones(1 << n)
        for q in range(n):
            if z >> (n - 1 - q) & 1:
                sign = sign * x[:, q]
        E += c * sign
    del b
    near = E <= E.min() + 0.01 * np.ptp(E) + 1e-12
    best = np.isclose(E, E.min())

    def metrics(psi):
        p = np.abs(psi) ** 2
        return {"r": float((E.max() - p @ E) / np.ptp(E)), "p_opt": float(p[best].sum()), "p1": float(p[near].sum())}

    pairs = [[i, j] for i, j in quad]
    return Problem(
        name=name or f"qubo{n}-d{density:g}-h{single:g}-s{seed}",
        kind="qubit",
        d=1 << n,
        n=n,
        H=PauliSum("HC", n, terms, generic=True, meta={"edges": pairs}),
        psi0=np.full(1 << n, (1 << n) ** -0.5, dtype=complex),
        mixer=P.sum_x(n),
        pools=P.qubit_pools(n),
        default_pool="multi_qubit",
        E0=float(E.min()),
        metrics_fn=metrics,
        target_fn=lambda m: m.get("p1", 0) >= target_p - 1e-6,
        labels_fn=lambda k: format(k, f"0{n}b"),
        dla={"space": "full", "structure": f"qubo-{n}"},
        tags={"qubo"},
        offset=off if single == 1.0 else 0.0,
        meta={
            "raw": {"linear": lin.tolist(), "quadratic": [[i, j, v] for (i, j), v in quad.items()]}
            if single == 1.0
            else None,
            "edges": pairs,
            "weights": [quad[i, j] / 4 for i, j in quad],
            "fields": [float(c) for c, _, z in terms if bin(z).count("1") == 1],
            "seed": seed,
            "graph": "qubo",
            "single": single,
        },
    )


@register("mis_qubo")
def mis_qubo(n=8, graph="3regular", seed=9000, p=0.5, penalty=2.0, target_p=0.5, name=None):
    """The largest independent set (problems/mis.py, the same graphs) with a penalty instead of moves that keep the
    rule: minimise -sum_v x_v + penalty * sum_edges x_u x_v.
    With a penalty above 1 every best answer is a largest independent set. For methods that know no such moves (QAOA,
    FALQON, ADAPT-QAOA)."""
    from hpcqc.problems.maxcut import make_graph

    E = [tuple(sorted(e)) for e in make_graph(n, graph, seed, p)]
    terms, off = ising(n, 0.0, [-1.0] * n, {e: float(penalty) for e in E})
    x = bits_table(n)
    size = x.sum(1).astype(float)
    broken = sum((x[:, a] * x[:, b] for a, b in E), np.zeros(1 << n))
    F = -size + penalty * broken
    top, best = size[broken == 0].max(), np.isclose(F, F.min())
    assert np.isclose(-F.min(), top)
    z = 1 - 2 * x
    Ed = np.zeros(1 << n)
    for c, _x, m in terms:
        s = np.ones(1 << n)
        for q in range(n):
            if m >> (n - 1 - q) & 1:
                s = s * z[:, q]
        Ed += c * s

    def metrics(psi):
        w = np.abs(psi) ** 2
        g = float(w[best & (broken == 0)].sum())
        return {"feas": float(w[broken == 0].sum()), "r": float(w @ size) / top, "p_opt": g, "p1": g}

    return Problem(
        name=name or f"misq{n}-{graph}-s{seed}",
        kind="qubit",
        d=1 << n,
        n=n,
        H=PauliSum("HC", n, terms, generic=False, meta={"edges": [list(e) for e in E]}),
        psi0=np.full(1 << n, (1 << n) ** -0.5, dtype=complex),
        mixer=P.sum_x(n),
        pools=P.qubit_pools(n),
        default_pool="multi_qubit",
        E0=float(Ed.min()),
        metrics_fn=metrics,
        target_fn=lambda m: m.get("p1", 0) >= target_p - 1e-6,
        labels_fn=lambda k: format(k, f"0{n}b"),
        dla={"space": "full", "structure": f"misq-{n}-{seed}"},
        tags={"qubo"},
        offset=off,
        meta={
            "raw": {"linear": [-1.0] * n, "quadratic": [[a, b, float(penalty)] for a, b in E]},
            "edges": [list(e) for e in E],
            "seed": seed,
            "graph": graph,
            "penalty": penalty,
            "largest_set": float(top),
        },
    )
