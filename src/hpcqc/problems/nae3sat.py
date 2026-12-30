"""Not-all-equal 3-SAT (Wang et al. 2023, quantum dropout, Eq. 4 and Appendix B): n signs s_i = +1 or -1, and in every
clause (i, j, k) the three signs must not all be equal.

    H = sum over clauses of s_i s_j + s_i s_k + s_j s_k      (-1 for a satisfied clause, 3 for a broken one)

Puzzles are built around the solution +1 (first half), -1 (second half) and get clauses until it is the only one
(besides flipping all signs). hard = True follows the paper's recipe for misleading puzzles: some pairs with EQUAL signs
get several clauses, so every local rule wants to set them apart. `problem.clauses` holds one generator per clause.
"""

from __future__ import annotations

import itertools

import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PauliSum
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register


def clause_energy(n, clauses):
    s = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1).astype(np.int8)
    E = np.zeros(1 << n)
    for i, j, k in clauses:
        E += s[:, i] * s[:, j] + s[:, i] * s[:, k] + s[:, j] * s[:, k]
    return E


def draw(n, seed, hard, pairs=None, per_pair=None):
    """The clauses of a random puzzle with one solution (up to the flip of all signs)."""
    rng = np.random.default_rng(seed)
    sol = np.array([1] * (n // 2) + [-1] * (n - n // 2))
    pairs, per_pair = pairs or max(1, n // 4), per_pair or max(2, n // 4)
    C = []
    if hard:
        same = [(i, j) for i, j in itertools.combinations(range(n), 2) if sol[i] == sol[j]]
        for q in rng.choice(len(same), size=pairs, replace=False):
            i, j = same[q]
            for k in rng.choice(np.flatnonzero(sol != sol[i]), size=min(per_pair, n // 2), replace=False):
                C.append(tuple(sorted((i, j, int(k)))))
        C = list(dict.fromkeys(C))
    E = clause_energy(n, C)
    while (E < -len(C) + 1e-9).sum() > 2:
        idle = [i for i in range(n) if not any(i in c for c in C)]
        i = int(rng.choice(idle)) if idle else int(rng.integers(n))
        j, k = rng.choice([q for q in range(n) if q != i], size=2, replace=False)
        c = tuple(sorted((i, int(j), int(k))))
        if c in C or abs(sol[list(c)].sum()) == 3:
            continue
        C.append(c)
        E += clause_energy(n, [c])
    return C


def cooling(n, clauses, trials=1000, steps=10_000, hot=64.0, cold=0.64, seed=0):
    """Share of simulated-annealing runs that end in a solution (the paper's measure of hardness)."""
    rng, J = np.random.default_rng(seed), np.zeros((n, n))
    for a, b in (p for c in clauses for p in itertools.combinations(c, 2)):
        J[a, b] += 1
        J[b, a] += 1
    s = rng.choice([-1.0, 1.0], size=(trials, n))
    for t in range(steps):
        T, i = hot * (cold / hot) ** (t / (steps - 1)), rng.integers(n, size=trials)
        rows = np.arange(trials)
        dE = -2 * s[rows, i] * np.einsum("tj,tj->t", J[i], s)
        flip = rng.random(trials) < np.exp(-np.maximum(dE, 0) / T)
        s[rows[flip], i[flip]] *= -1
    return float(np.mean(np.isclose(0.5 * np.einsum("ti,ij,tj->t", s, J, s), -len(clauses))))


@register("nae3sat")
def nae3sat(n=8, clauses=None, seed=9000, hard=True, pairs=None, per_pair=None, target_p=0.5, name=None):
    """clauses: [[i, j, k], ...] (counted from 0); without them a puzzle is built from `seed` (see the top)."""
    label = name or (f"nae{n}{'h' if hard else 'e'}-s{seed}" if clauses is None else f"nae{n}")
    C = draw(n, seed, hard, pairs, per_pair) if clauses is None else [tuple(int(v) for v in c) for c in clauses]
    if any(len(set(c)) != 3 or min(c) < 0 or max(c) >= n for c in C):
        raise ValueError(f"a clause needs three different numbers from 0 to {n - 1}")

    def zz(c, a, b):
        return (c, 0, wire_bit(a, n) | wire_bit(b, n))

    weight = {}
    for c in C:
        for pair in itertools.combinations(c, 2):
            weight[pair] = weight.get(pair, 0.0) + 1.0
    H, E = PauliSum("HC", n, [zz(w, a, b) for (a, b), w in weight.items()]), clause_energy(n, C)
    best = E < E.min() + 1e-9

    def metrics(psi):
        p = np.abs(psi) ** 2
        g = float(p[best].sum())
        return {"r": float((E.max() - p @ E) / np.ptp(E)), "p_opt": g, "p1": g}

    prob = Problem(
        name=label,
        kind="qubit",
        d=1 << n,
        n=n,
        H=H,
        psi0=np.full(1 << n, (1 << n) ** -0.5, dtype=complex),
        mixer=P.sum_x(n),
        pools=P.qubit_pools(n),
        default_pool="multi_qubit",
        E0=float(E.min()),
        metrics_fn=metrics,
        target_fn=lambda m: m.get("p_opt", 0) >= target_p - 1e-6,
        labels_fn=lambda b: format(b, f"0{n}b"),
        dla={"space": "full", "structure": f"nae3sat-{n}-{seed}", "spin_flip": True},
        tags={"nae3sat"},
        meta={"clauses": [list(c) for c in C], "hard": bool(hard), "seed": seed},
    )
    prob.clauses = [
        PauliSum(f"clause{q}", n, [zz(1.0, a, b) for a, b in itertools.combinations(c, 2)]) for q, c in enumerate(C)
    ]
    return prob
