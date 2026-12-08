"""Smaller spaces for the exact DLA (rung R4).

feasible   TSP generators are already F x F (nothing to do).
sector:R+ / sector:R-   tour-reversal sectors (spec 8.1): for M commuting with R and orbit representatives
           s_b (index < index(R s_b)): M_sym[a,b] = M[t_a, s_b] + M[t_a, R s_b], M_anti = ... - ... .
sector     molecules: the N = N_e, S_z = 0 basis states (sub-matrix).
block      the smallest invariant subspace containing psi_0 (Krylov closure over GF(p)); the algebra restricted
           to it is "the algebra the state sees". For 0/+-1 sparse generators and a basis-state start this is
           the breadth-first search over nonzero entries (pilot `block_of`).
"""
from __future__ import annotations

import numpy as np

from hpcqc.diagnostics.dla.gfp import Span, rem


def commutes_with_perm(M, perm, p) -> bool:
    # R M R^-1 == M  <=>  M[perm][:, perm] == M  for an involution perm
    return np.array_equal(M[np.ix_(perm, perm)] % p, M % p)


def r_sector_basis(R):
    reps = np.array([k for k in range(len(R)) if k < R[k]])
    return reps


def restrict_r_sector(M, R, sign, p):
    """M (F x F GF(p), commuting with R) -> sector matrix (h x h)."""
    reps = r_sector_basis(R)
    A = M[np.ix_(reps, reps)]
    B = M[np.ix_(reps, R[reps])]
    return rem(A + B, p) if sign > 0 else rem(A - B, p)


def restrict_indices(M, idx):
    return M[np.ix_(idx, idx)]


def block_bfs(start: int, mats) -> np.ndarray:
    """Basis states reachable from `start` through nonzero entries of the generators (pilot block_of)."""
    nzs = []
    for M in mats:
        M = np.asarray(M)
        nzs.append([np.flatnonzero(M[:, i]) for i in range(M.shape[0])])
    seen = {start}
    frontier = [start]
    while frontier:
        nxt = []
        for i in frontier:
            for nz in nzs:
                for j in nz[i]:
                    j = int(j)
                    if j not in seen:
                        seen.add(j)
                        nxt.append(j)
        frontier = nxt
    return np.array(sorted(seen))


def krylov_block(v0, mats, p):
    """Smallest GF(p)-subspace containing v0 and invariant under every matrix. Returns Span (fully reduced)."""
    S = Span(len(v0), p)
    S.add(np.asarray(v0, dtype=np.float64) % p)
    ptr = 0
    while ptr < S.dim:
        # the basis rows change under full reduction, but the span is what matters: apply to current rows
        b = S.B[ptr].copy()
        ptr += 1
        V = np.stack([rem(np.asarray(M) @ b if np.max(np.abs(M)) * len(b) * p < 2 ** 52 else _mv(M, b, p), p)
                      for M in mats])
        S.add_many(V)
    return S


def _mv(M, b, p):
    from hpcqc.diagnostics.dla.gfp import matmul_mod
    return matmul_mod(np.asarray(M, dtype=np.float64) % p, b[:, None], p)[:, 0]


def restrict_to_span(M, S: Span, p):
    """Matrix of M on the invariant subspace spanned by S (coordinates = values at the pivots)."""
    from hpcqc.diagnostics.dla.gfp import matmul_mod
    MB = matmul_mod(S.B, (np.asarray(M, dtype=np.float64) % p).T, p)   # rows: (M b_k)^T
    return MB[:, S.piv].T.copy()                                       # M_r[k', k] = (M b_k)[piv_k']
