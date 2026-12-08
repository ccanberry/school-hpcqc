"""Weighted MaxCut (spec 3.1). H_C = sum w_ab Z_a Z_b is minimised; C = (W - <H_C>)/2, r = <C>/C_max.

Ported from the seminar `benchmarks/maxcut/maxcut.py` (graph generation, greedy baseline, cut value), plus
exact optimum by enumeration of the diagonal.
"""

from __future__ import annotations

import networkx as nx
import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PauliSum
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register


def make_graph(n: int, graph: str = "3regular", seed: int = 0, p_edge: float = 0.5):
    if graph in ("3regular", "regular3"):
        G = nx.random_regular_graph(3, n, seed=seed)
    elif graph == "er":
        G = nx.erdos_renyi_graph(n, p_edge, seed=seed)
    elif graph == "ring":
        G = nx.cycle_graph(n)
    elif graph == "path":
        G = nx.path_graph(n)
    elif graph == "complete":
        G = nx.complete_graph(n)
    else:
        raise ValueError(graph)
    return sorted(tuple(sorted(e)) for e in G.edges())


def edge_weights(edges, weighted: bool, seed: int, low: float = 0.0):
    if not weighted:
        return np.ones(len(edges))
    rng = np.random.default_rng(seed)
    w = rng.uniform(low, 1.0, len(edges))
    w[w == 0] = 1.0  # uniform on (0, 1]
    return w


def zz_hamiltonian(n, edges, weights, name="HC", generic=None):
    terms = [(float(w), 0, wire_bit(a, n) | wire_bit(b, n)) for (a, b), w in zip(edges, weights)]
    weighted = not np.allclose(weights, 1.0)
    g = PauliSum(
        name, n, terms, generic=weighted if generic is None else generic, meta={"edges": [list(e) for e in edges]}
    )
    return g


def cut_values(n, edges, weights):
    """C(z) for all basis states (bit of wire q = n-1-q)."""
    b = np.arange(1 << n, dtype=np.uint64)
    C = np.zeros(1 << n)
    for (a, c), w in zip(edges, weights):
        za = (b >> np.uint64(n - 1 - a)) & np.uint64(1)
        zc = (b >> np.uint64(n - 1 - c)) & np.uint64(1)
        C += w * (za != zc)
    return C


def greedy_cut(n, edges, weights, trials=10, seed=0):
    """Seminar greedy baseline: random start + single-flip local search."""
    rng = np.random.default_rng(seed)
    best = -1
    for _ in range(trials):
        s = rng.integers(0, 2, n)
        improved = True
        while improved:
            improved = False
            for v in range(n):
                gain = sum(w * (1 if s[a] == s[b] else -1) for (a, b), w in zip(edges, weights) if v in (a, b))
                if gain > 1e-12:
                    s[v] ^= 1
                    improved = True
        val = sum(w for (a, b), w in zip(edges, weights) if s[a] != s[b])
        best = max(best, val)
    return best


def build(n, edges, weights, name, seed=None, graph="custom", target_r=0.95):
    HC = zz_hamiltonian(n, edges, weights)
    C = cut_values(n, edges, weights)
    W = float(np.sum(weights))
    Cmax = float(C.max())
    opt = np.isclose(C, Cmax)
    psi0 = np.full(1 << n, (1 << n) ** -0.5, dtype=complex)

    def metrics(psi):
        pr = np.abs(psi) ** 2
        Cexp = float(pr @ C)
        return {"cut": Cexp, "r": Cexp / Cmax, "p_opt": float(pr[opt].sum())}

    pools = P.qubit_pools(n)
    prob = Problem(
        name=name,
        kind="qubit",
        d=1 << n,
        n=n,
        H=HC,
        psi0=psi0,
        mixer=P.sum_x(n),
        pools=pools,
        default_pool="multi_qubit",
        E0=W - 2 * Cmax,
        metrics_fn=metrics,
        target_fn=lambda m: m.get("r", 0) >= target_r,
        labels_fn=lambda b: format(b, f"0{n}b"),
        dla={"space": "full", "structure": f"maxcut-{graph}-{n}-{hash(tuple(edges)) & 0xFFFF:x}", "spin_flip": True},
        tags={"maxcut"},
        meta={
            "edges": [list(e) for e in edges],
            "weights": [float(w) for w in weights],
            "C_max": Cmax,
            "W": W,
            "seed": seed,
            "graph": graph,
            "greedy": float(greedy_cut(n, edges, weights)),
        },
    )
    return prob


@register("maxcut")
def maxcut(n=6, graph="3regular", weighted=True, seed=9000, target_r=0.95, name=None):
    edges = make_graph(n, graph, seed)
    w = edge_weights(edges, weighted, seed)
    return build(n, edges, w, name or f"maxcut{n}{'w' if weighted else ''}-{graph}-s{seed}", seed, graph, target_r)
