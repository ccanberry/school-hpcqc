"""Largest independent set (Ni et al. 2024, AMA-QAOA+): choose as many nodes as possible, no two of them neighbours.

    H = -sum_v n_v,   n_v = (1 - Z_v) / 2,   start: no node chosen (|0...0>), which obeys the rule
Pool `mis_moves`: M_v = X_v prod_(w next to v) |0><0|_w puts node v in or out, but only if no neighbour is chosen. So
every circuit made of these moves obeys the rule exactly. r = <size> / best size, feas = chance of an allowed set."""

from __future__ import annotations

import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PauliSum, PermInvolution
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register
from hpcqc.problems.maxcut import make_graph


def move(n, v, neighbours):
    b = np.arange(1 << n)
    free = (b & sum(wire_bit(w, n) for w in neighbours)) == 0
    meta = {"type": "mis", "controls": len(neighbours)}
    g = PermInvolution(f"M{v}", np.where(free, b ^ wire_bit(v, n), b), free, meta=meta)
    g.n = n
    return g


@register("mis")
def mis(n=8, graph="3regular", seed=9000, p=0.5, edges=None, target_p=0.5, name=None):
    """graph: 3regular, er (each edge with probability p), or your own `edges`"""
    own = edges is not None
    E = sorted({tuple(sorted((int(a), int(b)))) for a, b in edges}) if own else make_graph(n, graph, seed, p)
    n = max(n, 1 + max(max(e) for e in E)) if own else n
    b = np.arange(1 << n)
    size = sum(((b >> k) & 1 for k in range(n)), np.zeros(1 << n))
    ok = np.ones(1 << n, dtype=bool)
    near = {v: set() for v in range(n)}
    for a, c in E:
        ok &= ((b & wire_bit(a, n)) == 0) | ((b & wire_bit(c, n)) == 0)
        near[a].add(c)
        near[c].add(a)
    top = size[ok].max()
    best = ok & (size == top)

    def metrics(psi):
        q = np.abs(psi) ** 2
        g = float(q[best].sum())
        return {"feas": float(q[ok].sum()), "size": float(q @ size), "r": float(q @ size) / top, "p_opt": g, "p1": g}

    psi0 = np.zeros(1 << n, dtype=complex)
    psi0[0] = 1
    pools = P.qubit_pools(n)
    pools["mis_moves"] = lambda: [move(n, v, sorted(near[v])) for v in range(n)]
    return Problem(
        name=name or f"mis{n}-{'custom' if own else graph}-s{seed}",
        kind="qubit",
        d=1 << n,
        n=n,
        H=PauliSum("H", n, [(0.5, 0, wire_bit(v, n)) for v in range(n)]),
        psi0=psi0,
        mixer=P.sum_x(n),
        pools=pools,
        default_pool="mis_moves",
        E0=n / 2 - float(top),
        metrics_fn=metrics,
        target_fn=lambda m: m.get("p_opt", 0) >= target_p - 1e-6,
        labels_fn=lambda k: format(k, f"0{n}b"),
        dla={"space": "full", "structure": f"mis-{n}-{seed}"},
        tags={"mis", "feasible_start"},
        meta={"graph_edges": [list(e) for e in E], "graph": graph, "best_size": int(top), "seed": seed},
        offset=-n / 2,
    )
