"""Pauli fast paths for exact Lie closures (DLA rung R5).

1. Single Pauli strings (unit weights): the Lie algebra is spanned by Pauli strings, so the closure is a set
   closure over (x, z) bit pairs. Two strings anticommute iff |x1 & z2| + |z1 & x2| is odd; their commutator
   is proportional to the string (x1 ^ x2, z1 ^ z2).  dim = number of strings.  (pilot `vqe_lib.pauli_closure`)
2. Weighted Pauli sums ("sentences"): sparse vectors over GF(p) in the Pauli basis. Commutators are computed
   term-wise with the exact phase i^e (conventions.py), the span is kept by a Span with dynamically growing
   columns (one column per Pauli string seen so far). This is exact and stays small whenever the algebra lives
   on few Pauli strings (ring/path, free-fermion-like sets); dense matrices are better otherwise.
"""

from __future__ import annotations

import os
import time

import numpy as np

from hpcqc.core.conventions import P_DEFAULT
from hpcqc.dla.gfp import Span, sqrt_minus_one
from hpcqc.dla.sparse_span import SparseSpan


def _pc(a):
    return np.bitwise_count(np.asarray(a, dtype=np.uint64)).astype(np.int64)


def anticommute(x1, z1, x2, z2) -> bool:
    return ((int(x1) & int(z2)).bit_count() + (int(z1) & int(x2)).bit_count()) % 2 == 1


def string_closure(gens, cap: int | None = None, deadline: float | None = None):
    """Set closure of Pauli strings [(x, z), ...] under commutators. Returns (set, status)."""
    gens = list(dict.fromkeys((int(x), int(z)) for x, z in gens))
    S = set(gens)
    frontier = list(S)
    gx = np.array([g[0] for g in gens], dtype=np.uint64)
    gz = np.array([g[1] for g in gens], dtype=np.uint64)
    while frontier:
        fx = np.array([f[0] for f in frontier], dtype=np.uint64)
        fz = np.array([f[1] for f in frontier], dtype=np.uint64)
        anti = (_pc(fx[:, None] & gz[None]) + _pc(fz[:, None] & gx[None])) & 1
        a, b = np.nonzero(anti)
        nx = fx[a] ^ gx[b]
        nz = fz[a] ^ gz[b]
        new = []
        for q in set(zip(nx.tolist(), nz.tolist())):
            if q not in S:
                S.add(q)
                new.append(q)
        frontier = new
        if cap is not None and len(S) >= cap:
            return S, "cap"
        if deadline is not None and time.monotonic() > deadline:
            return S, "timeout"
    return S, "exact"


class StringClosure:
    """Incremental set closure of unit Pauli strings (exact; generator-only brackets).

    add(g): g is bracketed once with every existing string (those are already closed under the old generators),
    then the new strings are bracketed with all generators (BFS). Same set as string_closure(all generators), but a
    step costs O(new strings x generators + |S|) instead of recomputing the whole closure (H4 qubit pool, 160 ADAPT
    steps: 17 s -> see FINDINGS decision D14). A timeout keeps the frontier; resume() continues."""

    def __init__(self):
        self.S: set = set()
        self.gens: list = []
        self._sx = []
        self._sz = []
        self.frontier: list = []
        self.status = "exact"

    def _insert(self, q):
        self.S.add(q)
        self._sx.append(q[0])
        self._sz.append(q[1])

    def add(self, g, cap=None, deadline=None):
        g = (int(g[0]), int(g[1]))
        if g in self.gens:
            return len(self.S), self.status
        self.gens.append(g)
        new = []
        if g not in self.S:
            self._insert(g)
            new.append(g)
        if self._sx:
            sx = np.array(self._sx, dtype=np.uint64)
            sz = np.array(self._sz, dtype=np.uint64)
            anti = (_pc(sx & np.uint64(g[1])) + _pc(sz & np.uint64(g[0]))) & 1
            idx = np.flatnonzero(anti)
            for q in set(zip((sx[idx] ^ np.uint64(g[0])).tolist(), (sz[idx] ^ np.uint64(g[1])).tolist())):
                if q not in self.S:
                    self._insert(q)
                    new.append(q)
        self.frontier.extend(new)
        return self.resume(cap, deadline)

    def resume(self, cap=None, deadline=None):
        self.status = "exact"
        if not self.gens:
            return 0, "exact"
        gx = np.array([g[0] for g in self.gens], dtype=np.uint64)
        gz = np.array([g[1] for g in self.gens], dtype=np.uint64)
        while self.frontier:
            fr, self.frontier = self.frontier[:4096], self.frontier[4096:]
            fx = np.array([f[0] for f in fr], dtype=np.uint64)
            fz = np.array([f[1] for f in fr], dtype=np.uint64)
            anti = (_pc(fx[:, None] & gz[None]) + _pc(fz[:, None] & gx[None])) & 1
            a, b = np.nonzero(anti)
            for q in set(zip((fx[a] ^ gx[b]).tolist(), (fz[a] ^ gz[b]).tolist())):
                if q not in self.S:
                    self._insert(q)
                    self.frontier.append(q)
            if cap is not None and len(self.S) >= cap:
                self.status = "cap"
                break
            if deadline is not None and time.monotonic() > deadline:
                self.status = "timeout"
                break
        return len(self.S), self.status


class RestrictedSpan:
    """Incremental dimension of span{strings} restricted to an invariant block of basis states.

    A string X^x Z^z maps b -> b ^ x inside the block with sign (-1)^{|b & z|}; strings with different x act on
    different (b, b^x) pairs, so the dimension is the sum over x of rank_GF(p) of the sign vectors on
    D_x = {b in block : b ^ x in block} (pilot `restricted_dim`). One span per x is kept, and new strings only add
    their sign rows (exact)."""

    def __init__(self, block, p: int = P_DEFAULT):
        self.blk = np.array(sorted(int(b) for b in block), dtype=np.int64)
        self.p = p
        self.groups: dict = {}
        self.total = 0

    def add(self, strings) -> int:
        by_x: dict[int, list[int]] = {}
        for x, z in strings:
            by_x.setdefault(int(x), []).append(int(z))
        for x, zs in by_x.items():
            if x not in self.groups:
                D = self.blk[np.isin(self.blk ^ x, self.blk)]
                self.groups[x] = None if D.size == 0 else (D.astype(np.uint64), Span(len(D), self.p))
            g = self.groups[x]
            if g is None:
                continue
            D, sp_ = g
            if sp_.dim == len(D):
                continue
            Z = np.array(zs, dtype=np.uint64)
            before = sp_.dim
            for a in range(0, len(Z), 256):
                V = ((1 - 2 * (_pc(D[None, :] & Z[a : a + 256, None]) % 2)) % self.p).astype(np.float64)
                sp_.add_many(V)
                if sp_.dim == len(D):
                    break
            self.total += sp_.dim - before
        return self.total


def restricted_dim(strings, block, p: int = P_DEFAULT) -> int:
    """Dimension of span{strings} restricted to an invariant set of basis states (see RestrictedSpan)."""
    return RestrictedSpan(block, p).add(strings)


# ---------------------------------------------------------------- weighted sentences over GF(p)


class Sentence:
    """Sparse Pauli sum sum_k c_k P(x_k, z_k) over GF(p) (coefficients int64 in [0, p))."""

    __slots__ = ("x", "z", "c")

    def __init__(self, x, z, c):
        self.x = np.asarray(x, dtype=np.uint64)
        self.z = np.asarray(z, dtype=np.uint64)
        self.c = np.asarray(c, dtype=np.int64)

    @staticmethod
    def from_terms(terms, p: int = P_DEFAULT):
        """terms: list of (int coeff, x, z) with Hermitian strings P(x,z)."""
        agg: dict[tuple[int, int], int] = {}
        for c, x, z in terms:
            k = (int(x), int(z))
            agg[k] = (agg.get(k, 0) + int(c)) % p
        agg = {k: v for k, v in agg.items() if v}
        if not agg:
            return Sentence([], [], [])
        ks = list(agg)
        return Sentence([k[0] for k in ks], [k[1] for k in ks], [agg[k] for k in ks])

    def __len__(self):
        return len(self.c)


def commutator(A: Sentence, B: Sentence, p: int, iota: int, nbits: int) -> Sentence:
    """[A, B] over GF(p) using P1 P2 = i^e P3, [P1,P2] = 2 P1 P2 when they anticommute."""
    if len(A) == 0 or len(B) == 0:
        return Sentence([], [], [])
    anti = (_pc(A.x[:, None] & B.z[None]) + _pc(A.z[:, None] & B.x[None])) & 1
    a, b = np.nonzero(anti)
    if a.size == 0:
        return Sentence([], [], [])
    x1, z1, x2, z2 = A.x[a], A.z[a], B.x[b], B.z[b]
    x3, z3 = x1 ^ x2, z1 ^ z2
    e = (_pc(x1 & z1) + _pc(x2 & z2) - _pc(x3 & z3) + 2 * _pc(z1 & x2)) % 4
    ph = np.array([1, iota, p - 1, p - iota], dtype=np.int64)[e]
    c = (A.c[a] * B.c[b]) % p
    c = (c * ph) % p
    c = (2 * c) % p
    key = (x3.astype(np.uint64) << np.uint64(nbits)) | z3
    uk, inv = np.unique(key, return_inverse=True)
    acc = np.zeros(len(uk), dtype=np.int64)
    np.add.at(acc, inv, c)
    acc %= p
    keep = acc != 0
    uk = uk[keep]
    mask = (np.uint64(1) << np.uint64(nbits)) - np.uint64(1)
    return Sentence(uk >> np.uint64(nbits), uk & mask, acc[keep])


ROWS_PER_REDUCTION = int(os.environ.get("HPCQC_DLA_BATCH", "512"))
STRING_BOUND = os.environ.get("HPCQC_DLA_STRING_BOUND", "1") != "0"  # string-closure upper bound (P2 rung R6/RS)
DENSE_SWITCH_FILL = float(os.environ.get("HPCQC_DLA_DENSE_FILL", "0.02"))  # switch when nnz/row > 2% of columns


class SentenceClosure:
    """Incremental exact closure of weighted Pauli sums over GF(p).

    Representation (both exact):
      * sparse (default): fully reduced echelon rows as {Pauli key: coefficient} (sparse_span.SparseSpan). Lie
        closures of Pauli sentences stay very sparse in the string basis (heis8 / exchange, dim 3136: 4.5 nonzeros
        per row over 8064 strings), so elimination touches only the few entries that change.
      * dense (fallback): float64 rows over the bounding string set, reduced with exact BLAS GEMMs in batches of
        about ROWS_PER_REDUCTION rows (gfp.Span). Used once the sparse rows fill in beyond DENSE_SWITCH_FILL of the
        columns (then dense GEMMs are faster than dictionary updates).
    String-closure upper bound: every generator lies in the span of its Pauli strings, so the DLA is contained in the
    Lie closure of all those strings (computed exactly as a set of strings in milliseconds). Its size `upper` stops
    the closure with status `saturated` when reached, and a timeout reports dim in [lower, upper].
    """

    def __init__(self, nbits: int, p: int = P_DEFAULT, max_dim=None, dim_cap=None, progress=None, sparse=None):
        from hpcqc.dla.gfp import SPARSE_DEFAULT

        sparse = SPARSE_DEFAULT if sparse is None else sparse
        self.n, self.p, self.iota = nbits, p, sqrt_minus_one(p)
        self.mode = "sparse" if sparse else "dense"
        self.sp = SparseSpan(p)
        self.cols: dict[int, int] = {}
        self.span = Span(64, p)
        self.elems: list[Sentence] = []
        self.gens: list[Sentence] = []
        self.ptr = 0
        self.backlog = []
        self.max_dim, self.dim_cap = max_dim, dim_cap
        self.progress = progress
        self.status = "exact"
        self.upper = None
        self._strings = set()

    @property
    def dim(self):
        return self.sp.dim if self.mode == "sparse" else self.span.dim

    def _key(self, s: Sentence):
        return (s.x << np.uint64(self.n)) | s.z

    def _dict(self, s: Sentence):
        return dict(zip(self._key(s).tolist(), s.c.tolist()))

    def _ensure_cols(self, keys):
        for k in keys:
            if k not in self.cols:
                self.cols[k] = len(self.cols)
        if len(self.cols) > self.span.N:
            old = self.span
            sp_ = Span(max(len(self.cols), 2 * old.N), self.p, capacity=max(64, old._B.shape[0]))
            sp_._B[: old.k, : old.N] = old.B
            sp_._piv[: old.k] = old.piv
            sp_.k = old.k
            self.span = sp_

    def _vecs(self, sents):
        keys = [self._key(s).tolist() for s in sents]
        self._ensure_cols(k for ks in keys for k in ks)
        V = np.zeros((len(sents), self.span.N))
        for i, (s, ks) in enumerate(zip(sents, keys)):
            if len(s):
                V[i, [self.cols[k] for k in ks]] = s.c
        return V

    def _to_dense(self):
        """Switch representation: re-add the sparse basis rows to a dense span (same row space)."""
        rows = list(self.sp.rows.values())
        self._ensure_cols(k for r in rows for k in r)
        V = np.zeros((len(rows), self.span.N))
        for i, r in enumerate(rows):
            V[i, [self.cols[k] for k in r]] = list(r.values())
        for a in range(0, len(rows), ROWS_PER_REDUCTION):
            self.span.add_many(V[a : a + ROWS_PER_REDUCTION])
        self.mode = "dense"
        self.sp = SparseSpan(self.p)

    def _push(self, sents):
        sents = [s for s in sents if len(s)]
        if not sents:
            return
        if self.mode == "sparse":
            idx = self.sp.add_many([self._dict(s) for s in sents], limit=self.dim_cap)
            if self.sp.fill() > DENSE_SWITCH_FILL * max(len(self.cols), 1) and self.sp.dim > 256:
                self._to_dense()
        else:
            V = self._vecs(sents)  # may replace self.span (column growth): evaluate first
            idx = self.span.add_many(V, limit=self.dim_cap)
        self.elems.extend(sents[i] for i in idx)
        if self.progress is not None:
            if callable(self.progress):
                self.progress(self.dim)
            else:
                self.progress.value = self.dim

    def _saturated(self):
        return (self.max_dim is not None and self.dim >= self.max_dim) or (
            self.upper is not None and self.dim >= self.upper
        )

    def _stop(self, deadline):
        if self._saturated():
            self.status = "saturated"
            return True
        if self.dim_cap is not None and self.dim >= self.dim_cap:
            self.status = "cap"
            return True
        if deadline is not None and time.monotonic() > deadline:
            self.status = "timeout"
            return True
        return False

    def _update_upper(self, s: Sentence):
        if not STRING_BOUND:
            return
        new = {(int(x), int(z)) for x, z in zip(s.x.tolist(), s.z.tolist())} - self._strings
        if not new:
            return
        self._strings |= new
        S, _ = string_closure(sorted(self._strings))
        self.upper = len(S)
        self._ensure_cols((x << self.n) | z for x, z in sorted(S))  # column space of the bounding algebra

    def add_generator(self, s: Sentence, deadline=None) -> int:
        self._update_upper(s)
        self.gens.append(s)
        self._push([s])
        self.backlog.append([len(self.gens) - 1, 0, self.ptr])
        return self.resume(deadline)

    def resume(self, deadline=None) -> int:
        self.status = "exact"
        if self._stop(deadline):
            return self.dim
        while self.backlog:
            gi, a, stop = self.backlog[0]
            G = self.gens[gi]
            while a < stop:
                b = min(stop, a + ROWS_PER_REDUCTION)
                self._push([commutator(self.elems[j], G, self.p, self.iota, self.n) for j in range(a, b)])
                a = b
                self.backlog[0][1] = a
                if self._stop(deadline):
                    return self.dim
            self.backlog.pop(0)
        per = max(1, ROWS_PER_REDUCTION // max(1, len(self.gens)))
        while self.ptr < len(self.elems):
            stop = min(len(self.elems), self.ptr + per)
            self._push(
                [
                    commutator(self.elems[j], G, self.p, self.iota, self.n)
                    for j in range(self.ptr, stop)
                    for G in self.gens
                ]
            )
            self.ptr = stop  # elements before ptr are bracketed with every generator
            if self._stop(deadline):
                return self.dim
        if self._saturated():
            self.status = "saturated"
        return self.dim

    def contains(self, s: Sentence) -> bool:
        if self.mode == "sparse":
            return self.sp.contains(self._dict(s))
        ks = self._key(s).tolist()
        if any(k not in self.cols for k in ks):
            return False
        return self.span.contains(self._vecs([s])[0])


def pauli_dense(x: int, z: int, n: int, p: int | None = None, iota: int | None = None):
    """Dense matrix of P(x,z) = i^{|x&z|} X^x Z^z; complex, or GF(p) float if p given."""
    d = 1 << n
    b = np.arange(d, dtype=np.uint64)
    sign = 1 - 2 * (_pc(b & np.uint64(z)) % 2)
    ny = (int(x) & int(z)).bit_count() % 4
    rows = (b ^ np.uint64(x)).astype(np.int64)
    if p is None:
        M = np.zeros((d, d), dtype=complex)
        M[rows, b.astype(np.int64)] = (1j) ** ny * sign
        return M
    iota = sqrt_minus_one(p) if iota is None else iota
    ph = [1, iota, p - 1, p - iota][ny]
    M = np.zeros((d, d))
    M[rows, b.astype(np.int64)] = (ph * (sign % p)) % p
    return M


def sentence_dense(s: Sentence, n: int, p: int) -> np.ndarray:
    M = np.zeros((1 << n, 1 << n))
    for x, z, c in zip(s.x.tolist(), s.z.tolist(), s.c.tolist()):
        M = (M + c * pauli_dense(x, z, n, p)) % p
    return M
