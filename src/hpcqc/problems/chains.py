"""Ring and path MaxCut (spec 3.3): H_C = sum w_i Z_i Z_{i+1} on a cycle or an open chain.
X-type generator sets keep the algebra polynomial (path <= n(2n-1), ring <= 2n(2n-1))."""

from __future__ import annotations

import numpy as np

from hpcqc.problems.base import register
from hpcqc.problems.maxcut import build


def chain_edges(n, ring=True):
    e = [(i, i + 1) for i in range(n - 1)]
    if ring:
        e.append((0, n - 1))
    return e


def chain_weights(m, weighted, seed):
    if not weighted:
        return np.ones(m)
    return np.random.default_rng(seed).uniform(0.1, 1.0, m)


@register("ring")
def ring(n=6, weighted=False, seed=9200, name=None, target_r=0.95):
    e = chain_edges(n, True)
    p = build(
        n, e, chain_weights(len(e), weighted, seed), name or f"ring{n}{'w' if weighted else ''}", seed, "ring", target_r
    )
    p.default_pool = "x_plus"
    p.dla["structure"] = f"ring-{n}-{'w' if weighted else 'u'}"
    p.dla["bound"] = 2 * n * (2 * n - 1)
    p.tags |= {"chain"}
    return p


@register("path")
def path(n=6, weighted=False, seed=9200, name=None, target_r=0.95):
    e = chain_edges(n, False)
    p = build(
        n, e, chain_weights(len(e), weighted, seed), name or f"path{n}{'w' if weighted else ''}", seed, "path", target_r
    )
    p.default_pool = "x_plus"
    p.dla["structure"] = f"path-{n}-{'w' if weighted else 'u'}"
    p.dla["bound"] = n * (2 * n - 1)
    p.tags |= {"chain"}
    return p
