"""MaxSAT: break as few clauses as possible. A clause is a list of signed variable numbers counted from 1, as in a
DIMACS file: [1, -4, 7] means "x1, or not x4, or x7".

    H = sum over the clauses of prod over the literals of (1 + s Z) / 2   (1 for a broken clause, 0 for a satisfied one)

s = +1 for a plain variable, -1 for a negated one; variable v sits on wire v - 1, bit 1 = true. Clauses with three
variables give terms with one, two and three Z, so the cost has no mirror symmetry.
r = satisfied clauses on average / largest possible number; p1 = p_opt = chance of a best answer. Same target rule as
MaxCut (p1 >= target_p)."""

from __future__ import annotations

import itertools
from collections import defaultdict

import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PauliSum
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register


def broken(n, clauses):
    """Number of broken clauses for all 2^n answers (wire 0 = most significant bit)."""
    b = (np.arange(1 << n)[:, None] >> np.arange(n - 1, -1, -1)) & 1
    return sum(np.all([b[:, abs(v) - 1] == (v < 0) for v in c], axis=0) for c in clauses).astype(float)


def z_terms(n, clauses):
    """(constant, [(coefficient, 0, z mask)]) of H."""
    coeff = defaultdict(float)
    for c in clauses:
        for k in range(len(c) + 1):
            for part in itertools.combinations(c, k):
                mask, sign = 0, 1
                for v in part:
                    mask |= wire_bit(abs(v) - 1, n)
                    sign = sign if v > 0 else -sign
                coeff[mask] += sign / 2 ** len(c)
    const = coeff.pop(0, 0.0)
    return const, [(w, 0, z) for z, w in sorted(coeff.items()) if abs(w) > 1e-12]


@register("maxsat")
def maxsat(n=10, clauses=None, target_p=0.75, name=None):
    """clauses: [[1, -4, 7], ...], signed variable numbers from 1 to n (DIMACS)."""
    C = [[int(v) for v in c] for c in clauses or []]
    if not C or any(not c or len({abs(v) for v in c}) != len(c) or 0 in c or max(map(abs, c)) > n for c in C):
        raise ValueError(f"maxsat needs clauses: lists of different numbers from 1 to {n}, negative for 'not'")
    E, m = broken(n, C), len(C)
    const, terms = z_terms(n, C)
    best = E < E.min() + 0.5

    def metrics(psi):
        p = np.abs(psi) ** 2
        g = float(p[best].sum())
        return {"r": float((m - p @ E) / (m - E.min())), "p_opt": g, "p1": g}

    return Problem(
        name=name or f"maxsat{n}-m{m}",
        kind="qubit",
        d=1 << n,
        n=n,
        H=PauliSum("HC", n, terms),
        psi0=np.full(1 << n, (1 << n) ** -0.5, dtype=complex),
        mixer=P.sum_x(n),
        pools=P.qubit_pools(n),
        default_pool="multi_qubit",
        E0=float(E.min() - const),
        metrics_fn=metrics,
        target_fn=lambda q: q.get("p1", 0) >= target_p - 1e-6,
        labels_fn=lambda k: format(k, f"0{n}b"),
        dla={"space": "full", "structure": f"maxsat-{n}-{m}"},
        tags={"maxsat"},
        offset=float(const),
        meta={"clauses": C},
    )
