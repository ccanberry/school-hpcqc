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
    elif graph in ("complete", "spin_glass"):
        G = nx.complete_graph(n)
    elif graph == "connected":  # connectivity p_edge: a random spanning tree + every other pair with probability p
        return connected_graph(n, p_edge, seed)
    else:
        raise ValueError(graph)
    return sorted(tuple(sorted(e)) for e in G.edges())


def connected_graph(n: int, p: float, seed: int):
    """A connected random graph with connectivity p in [0, 1]: a uniformly shuffled random tree (node k joins a
    random earlier node), then every remaining pair gets an edge with probability p. p = 0 gives a tree, p = 1 the
    complete graph; in between the expected density is about p."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("connectivity p must be in [0, 1]")
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    E = {tuple(sorted((int(order[k]), int(order[rng.integers(k)])))) for k in range(1, n)}
    for a in range(n):
        for b in range(a + 1, n):
            if (a, b) not in E and rng.random() < p:
                E.add((a, b))
    return sorted(E)


def edge_weights(edges, weighted: bool, seed: int, low: float = 0.0, graph: str = ""):
    if graph == "spin_glass":  # Sherrington-Kirkpatrick: every pair joined, weights normal(0, 1), so about half < 0
        return np.random.default_rng(seed).normal(size=len(edges))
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


def build(n, edges, weights, name, seed=None, graph="custom", target_r=0.95, target="r", target_p=0.75):
    """target: when a run counts as solved. "r" = average cut / best cut >= target_r; "best_cut" = a cut within 1 % of
    the best one appears in at least the share target_p of the shots (metric p1). r is only an average, so the
    second target asks for the best answer itself."""
    if target not in ("r", "best_cut"):
        raise ValueError(f"target must be r or best_cut, not {target!r}")
    HC = zz_hamiltonian(n, edges, weights)
    C = cut_values(n, edges, weights)
    W = float(np.sum(weights))
    Cmax = float(C.max())
    opt, near = np.isclose(C, Cmax), C >= 0.99 * Cmax - 1e-12
    psi0 = np.full(1 << n, (1 << n) ** -0.5, dtype=complex)

    def metrics(psi):
        pr = np.abs(psi) ** 2
        Cexp = float(pr @ C)
        return {"cut": Cexp, "r": Cexp / Cmax, "p_opt": float(pr[opt].sum()), "p1": float(pr[near].sum())}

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
        default_pool="multi_qubit_z2",  # as in Zhu 2022: strings with an odd number of Y and Z never have a slope
        E0=W - 2 * Cmax,
        metrics_fn=metrics,
        target_fn=(lambda m: m.get("r", 0) >= target_r) if target == "r" else (
            lambda m: m.get("p1", 0) >= target_p - 1e-6),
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
def maxcut(n=6, graph="3regular", weighted=True, seed=9000, target_r=0.95, name=None, edges=None, pos=None, p=None,
           target="r", target_p=0.75):  # fmt: skip
    """graph: 3regular | connected (connectivity `p` in [0, 1], 1 = complete) | er (Erdős–Rényi G(n, p)) | ring |
    path | complete | spin_glass (every pair joined, weights from a normal distribution, so also negative ones).
    `target`: r (average cut) or best_cut (chance of a cut within 1 % of the best one, at least `target_p`).
    `edges` gives the graph explicitly (graph label 'custom'): [a, b] pairs, whose weights are then drawn from
    `seed` (or 1 if not weighted), or [a, b, w] triples with your own weights (every edge needs one; w > 0, with
    graph: spin_glass also w < 0).
    `pos` (optional [[x, y], ...], from the GUI problem builder) is only used to draw the graph."""
    w_given = None
    if edges is not None:
        trip = [(int(e[0]), int(e[1]), (float(e[2]) if len(e) > 2 and e[2] is not None else None)) for e in edges]
        has_w = [t[2] is not None for t in trip]
        if any(has_w) and not all(has_w):
            raise ValueError("give a weight for every edge, or for none")
        trip = sorted((min(a, b), max(a, b), x) for a, b, x in trip)
        edges = [(a, b) for a, b, _ in trip]
        if all(has_w) and trip:
            w_given = np.array([x for _, _, x in trip])
            if (w_given == 0).any() or (w_given < 0).any() and graph != "spin_glass":
                raise ValueError("edge weights must be > 0 (graph: spin_glass allows negative ones)")
            weighted = bool(len(set(w_given.tolist())) > 1) or weighted
        graph = "custom" if graph == "3regular" else graph
        if name is None:
            import hashlib

            key = str(trip if w_given is not None else edges).encode()
            tag = "s" + str(seed) if w_given is None else "own"
            name = f"maxcut{n}{'w' if weighted else ''}-g{hashlib.sha1(key).hexdigest()[:8]}-{tag}"
    else:
        edges = make_graph(n, graph, seed, 0.5 if p is None else float(p))
    if edges and max(max(e) for e in edges) >= n:
        raise ValueError(f"edge node index >= n = {n}")
    w = w_given if w_given is not None else edge_weights(edges, weighted, seed, graph=graph)
    gtag = f"{graph}{p:g}" if p is not None and graph in ("connected", "er") else graph
    prob = build(n, edges, w, name or f"maxcut{n}{'w' if weighted else ''}-{gtag}-s{seed}", seed, graph, target_r,
                 target, target_p)  # fmt: skip
    if target != "r":
        prob.meta["target"] = f"P(cut within 1 %) >= {target_p:g}"
    if p is not None:
        prob.meta["p"] = float(p)
    if pos is not None:
        prob.meta["pos"] = [[float(x), float(y)] for x, y in pos][:n]
    return prob
