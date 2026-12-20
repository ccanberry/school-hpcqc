"""Exact Lie-closure dimension over GF(p)  (DLA ladder rungs R1-R3, R6 hooks).

Why this exists
    dim_R Lie{i H_k} (the dynamical Lie algebra of the ansatz) equals dim_C of the complex Lie algebra generated
    by the Hermitian H_k. For *generic* real weights this equals the dimension obtained after replacing the
    weights by random integers and computing over the finite field GF(p), p = 1 (mod 4) so that sqrt(-1) = iota
    exists. Floating-point closure is ill-conditioned for generic weights (pilot: 575 instead of 145).

Port of the pilot `experiments/pilot/lie_mod.py` with three changes:
    * R1': rows are stored as float64 holding exact integers in [0, p). Products are split as
      c = c_hi * 4096 + c_lo so every BLAS partial sum stays below 2^52 (exact in IEEE double). This turns the
      reduction into BLAS-3 GEMMs instead of numpy int64 loops (same exact result, much faster).
    * R2: elements are bracketed with the *generators only* (right-nested commutators suffice).
    * R3: `LieClosure.add_generator` is incremental: elements already closed under the old generators are only
      bracketed with the new generator, then the BFS continues against all generators. Exact.
Never compute a Lie-algebra dimension in floating point *rounding* arithmetic (spec rule 10); everything here is
exact integer arithmetic carried in float64 containers.
"""

from __future__ import annotations

import os
import time

import numpy as np
import scipy.sparse as sp

from hpcqc.core.conventions import IOTA_DEFAULT, P_DEFAULT

_SPLIT = 4096.0
_CHUNK = 65536  # 4095 * 4096 * 2^24 * 65536 < 2^53
SPARSE_DEFAULT = os.environ.get("HPCQC_DLA_SPARSE", "1") != "0"  # HPCQC_DLA_SPARSE=0 forces the dense path (A/B runs)
SPARSE_MIN_D = int(os.environ.get("HPCQC_DLA_SPARSE_MIN_D", "64"))  # matrix closures: sparse only for d >= 64
DENSE_SWITCH_FILL = 0.02  # sparse -> dense when nonzeros per basis row exceed 2% of the columns
PANEL = 64  # rows echelonised in cache before one GEMM update (Span.add_many)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    k = 2
    while k * k <= n:
        if n % k == 0:
            return False
        k += 1
    return True


def sqrt_minus_one(p: int) -> int:
    if p == P_DEFAULT:
        return IOTA_DEFAULT
    for a in range(2, 10_000):
        x = pow(a, (p - 1) // 4, p)
        if (x * x) % p == p - 1:
            return x
    raise RuntimeError(f"no sqrt(-1) mod {p}")


def check_prime(p: int):
    if p >= 2**24:
        raise ValueError("p must be < 2^24 for the exact float64 kernels")
    if not (is_prime(p) and p % 4 == 1):
        raise ValueError(f"{p} is not a prime = 1 mod 4")


def rem(a, p):
    """Exact mod for float64 arrays holding integers (fmod is exact in IEEE)."""
    r = np.fmod(a, p)
    r[r < 0] += p
    return r


def matmul_mod(C: np.ndarray, B: np.ndarray, p: int) -> np.ndarray:
    """(C @ B) mod p exactly; C, B float64 with integer entries in [0, p)."""
    m, k = C.shape
    out = np.zeros((m, B.shape[1]))
    if k == 0:
        return out
    hi = np.floor(C / _SPLIT)
    lo = C - hi * _SPLIT
    for a in range(0, k, _CHUNK):
        b = min(k, a + _CHUNK)
        t = rem(hi[:, a:b] @ B[a:b], p) * _SPLIT + rem(lo[:, a:b] @ B[a:b], p)
        out = rem(out + t, p)
    return out


def to_gfp(M, p: int = P_DEFAULT, iota: int | None = None) -> np.ndarray:
    """Map a matrix with Gaussian-integer entries (a + b i) to GF(p) as float64 in [0, p)."""
    iota = sqrt_minus_one(p) if iota is None else iota
    M = np.asarray(M)
    if np.iscomplexobj(M):
        re, im = np.rint(M.real), np.rint(M.imag)
        if not (np.allclose(re, M.real) and np.allclose(im, M.imag)):
            raise ValueError("to_gfp: entries are not Gaussian integers (use integer/generic weights)")
        out = (re.astype(np.int64) % p) + (im.astype(np.int64) % p) * iota % p
        return (out % p).astype(np.float64)
    r = np.rint(M)
    if not np.allclose(r, M):
        raise ValueError("to_gfp: entries are not integers (use integer/generic weights)")
    return (r.astype(np.int64) % p).astype(np.float64)


class Span:
    """Row space over GF(p) in fully reduced echelon form (rows float64, exact integers in [0, p))."""

    def __init__(self, N: int, p: int = P_DEFAULT, capacity: int = 64):
        self.p, self.N = p, N
        self._B = np.zeros((capacity, N))
        self._piv = np.zeros(capacity, dtype=np.int64)
        self.k = 0

    @property
    def dim(self) -> int:
        return self.k

    @property
    def B(self):
        return self._B[: self.k]

    @property
    def piv(self):
        return self._piv[: self.k]

    def nbytes(self) -> int:
        return self._B.nbytes

    def _grow(self):
        cap = self._B.shape[0] * 2
        B = np.zeros((cap, self.N))
        B[: self.k] = self._B[: self.k]
        piv = np.zeros(cap, dtype=np.int64)
        piv[: self.k] = self._piv[: self.k]
        self._B, self._piv = B, piv

    def reduce(self, V: np.ndarray) -> np.ndarray:
        """Reduce rows of V (m x N, entries in [0,p)) against the basis."""
        V = np.atleast_2d(np.asarray(V, dtype=np.float64))
        if self.k == 0:
            return V.copy()
        C = V[:, self.piv]
        return rem(V - matmul_mod(C, self.B, self.p), self.p)

    def contains(self, v) -> bool:
        return not np.any(self.reduce(v))

    def add_many(self, V: np.ndarray, limit: int | None = None) -> list[int]:
        """Add the rows of V; returns indices of rows that were independent (in order).

        Blocked elimination (exact): V is reduced against the basis with one GEMM; then panels of PANEL rows are
        echelonised among themselves in cache, and each finished panel R updates (one GEMM each) the existing
        basis, B <- B - B[:, piv_R] R, and the remaining rows of V, V' <- V' - V'[:, piv_R] R. The basis stays in
        fully reduced echelon form (every pivot column is a unit vector), which `reduce` relies on."""
        p = self.p
        V = self.reduce(V)
        added = []
        m = V.shape[0]
        i = 0
        while i < m:
            j = min(m, i + PANEL)
            R = np.zeros((0, self.N))
            rp: list[int] = []
            for t in range(i, j):
                r = V[t]
                if rp:
                    c = r[rp]
                    if np.any(c):
                        r = rem(r - matmul_mod(c[None, :], R, p)[0], p)
                nz = np.flatnonzero(r)
                if nz.size == 0:
                    continue
                c0 = int(nz[0])
                r = rem(r * pow(int(r[c0]), p - 2, p), p)
                if rp:
                    col = R[:, c0]
                    if np.any(col):
                        R = rem(R - np.outer(col, r), p)
                R = np.vstack([R, r])
                rp.append(c0)
                added.append(t)
                if limit is not None and self.k + len(rp) >= limit:
                    break
            if rp:
                piv = np.array(rp, dtype=np.int64)
                if self.k:  # only rows with a nonzero entry in a new pivot column
                    rows = np.flatnonzero(np.any(self._B[: self.k][:, piv], axis=1))
                    if rows.size:
                        self._B[rows] = rem(self._B[rows] - matmul_mod(self._B[rows][:, piv], R, p), p)
                while self.k + len(rp) > self._B.shape[0]:
                    self._grow()
                self._B[self.k : self.k + len(rp)] = R
                self._piv[self.k : self.k + len(rp)] = piv
                self.k += len(rp)
                if limit is not None and self.k >= limit:
                    break
                if j < m:
                    rows = j + np.flatnonzero(np.any(V[j:][:, piv], axis=1))
                    if rows.size:
                        V[rows] = rem(V[rows] - matmul_mod(V[rows][:, piv], R, p), p)
            i = j
        return added

    def add(self, v) -> bool:
        return bool(self.add_many(np.atleast_2d(v)))


class _Gen:
    """A generator prepared for fast exact brackets."""

    def __init__(self, g, p: int):
        self.p = p
        if sp.issparse(g):  # large sectors (H8: 4900 states): no dense copy of the generator
            self._init_sparse(g.tocsr().astype(np.int64))
            return
        g = np.asarray(g, dtype=np.float64) % p
        self._dense = g
        cent = np.where(g > p // 2, g - p, g)
        colsum = np.abs(cent).sum(axis=0).max() if g.size else 0
        rowsum = np.abs(cent).sum(axis=1).max() if g.size else 0
        self.diag = None
        if not np.any(cent - np.diag(np.diag(cent))):
            self.diag = np.diag(g).copy()
        self.sparse = None
        if max(colsum, rowsum) * p < 2**52:
            self.sparse = sp.csr_matrix(cent)
        # exact integer forms for sparse elements (products < 2^62 by the row/column-sum bound)
        self.diag_int = None if self.diag is None else self.diag.astype(np.int64)
        self.sp_int = sp.csr_matrix(cent.astype(np.int64)) if max(colsum, rowsum) * p < 2**62 else None

    def _init_sparse(self, g):
        p = self.p
        g = sp.csr_matrix((g.data % p, g.indices, g.indptr), shape=g.shape)
        g.sum_duplicates()
        g.eliminate_zeros()
        self._dense, self._csr = None, g
        cent = g.copy()
        cent.data = np.where(g.data > p // 2, g.data - p, g.data)
        a = abs(cent)
        bound = max(a.sum(axis=0).max(), a.sum(axis=1).max()) if g.nnz else 0
        C = g.tocoo()
        self.diag = g.diagonal().astype(np.float64) if np.all(C.row == C.col) else None
        self.diag_int = None if self.diag is None else self.diag.astype(np.int64)
        self.sparse = cent.astype(np.float64) if bound * p < 2**52 else None
        self.sp_int = cent if bound * p < 2**62 else None

    @property
    def dense(self):
        return self._csr.toarray().astype(np.float64) if self._dense is None else self._dense

    def csr(self):
        """The generator as CSR int64 with entries in [0, p)."""
        return self._csr if self._dense is None else sp.csr_matrix(self._dense.astype(np.int64))

    def bracket_sparse(self, M):
        """[M, g] mod p for M a scipy CSR int64 matrix with entries in [0, p); returns CSR int64."""
        p = self.p
        if self.diag_int is not None:
            C = M.tocoo()
            v = C.data * ((self.diag_int[C.col] - self.diag_int[C.row]) % p) % p
            out = sp.csr_matrix((v, (C.row, C.col)), shape=M.shape)
        elif self.sp_int is not None:
            out = (M @ self.sp_int - self.sp_int @ M).tocsr()
            out.data %= p
        else:
            out = sp.csr_matrix(self.bracket(M.toarray().astype(np.float64)).astype(np.int64))
        out.eliminate_zeros()
        return out

    def bracket(self, M: np.ndarray) -> np.ndarray:
        """[M, g] mod p."""
        p = self.p
        if self.diag is not None:
            # (M g - g M)_{ab} = M_ab (g_b - g_a)
            dg = rem(self.diag[None, :] - self.diag[:, None], p)
            return rem(M * dg, p)
        if self.sparse is not None:
            Mg = np.asarray(M @ self.sparse)
            gM = np.asarray(self.sparse @ M)
            return rem(Mg - gM, p)
        return rem(matmul_mod(M, self.dense, p) - matmul_mod(self.dense, M, p), p)


class ClosureStop(Exception):
    pass


class LieClosure:
    """Incremental exact Lie closure of d x d generators over GF(p).

    add_generator(g) closes the algebra under the enlarged generator set and returns the dimension.
    Stops early with status 'saturated' when dim reaches max_dim (R6), 'cap' at dim_cap / mem cap,
    'timeout' when deadline passes (the closure can be resumed by calling resume()).
    """

    def __init__(
        self,
        d: int,
        p: int = P_DEFAULT,
        max_dim: int | None = None,
        dim_cap: int | None = None,
        mem_cap_gb: float | None = None,
        batch: int = 256,
        progress=None,
        sparse: bool | None = None,
    ):
        self.d, self.p = d, p
        # sparse (default): elements as CSR int64, basis as SparseSpan over keys a*d+b; dense fallback once rows
        # fill beyond DENSE_SWITCH_FILL of d^2 (TSP-6 city pool: 72 nonzeros per row of 14400)
        sparse = (SPARSE_DEFAULT and d >= SPARSE_MIN_D) if sparse is None else sparse
        self.mode = "sparse" if sparse else "dense"
        from hpcqc.dla.sparse_span import SparseSpan

        self.sp = SparseSpan(p)
        self.span = Span(d * d, p) if not sparse else None
        self.mats: list[np.ndarray] = []
        self.gens: list[_Gen] = []
        self.ptr = 0  # elements < ptr are closed under all gens except pending ones
        self.pending: list[int] = []  # generator indices still to bracket with elements < ptr_at_add
        self.max_dim = max_dim if max_dim is not None else d * d
        self.dim_cap = dim_cap
        self.mem_cap = None if mem_cap_gb is None else mem_cap_gb * 2**30
        self.batch = batch
        self.progress = progress  # callable(dim) or multiprocessing.Value
        self.status = "exact"
        self._backlog: list[tuple[int, int]] = []  # (gen index, number of old elements still to bracket from)

    @property
    def dim(self) -> int:
        return self.sp.dim if self.mode == "sparse" else self.span.dim

    def _key_dict(self, M):
        C = M.tocoo()
        return dict(zip((C.row.astype(np.int64) * self.d + C.col).tolist(), C.data.tolist()))

    def _to_dense(self):
        self.span = Span(self.d * self.d, self.p)
        mats = [M.toarray().astype(np.float64) for M in self.mats]
        for a in range(0, len(mats), 512):
            self.span.add_many(np.stack([m.ravel() for m in mats[a : a + 512]]))
        self.mats = mats
        self.mode = "dense"
        from hpcqc.dla.sparse_span import SparseSpan

        self.sp = SparseSpan(self.p)

    def _dense_fits(self):
        """A dense basis (rows + matrices, with room to double) must fit the memory cap; else stay sparse."""
        return self.mem_cap is None or 4 * self.sp.dim * self.d * self.d * 8 < self.mem_cap

    def _bracket(self, G, M):
        return G.bracket_sparse(M) if self.mode == "sparse" else G.bracket(M)

    def _report(self):
        if self.progress is not None:
            if callable(self.progress):
                self.progress(self.dim)
            else:
                self.progress.value = self.dim

    def _push(self, mats: list):
        if not mats:
            return
        if self.mode == "sparse":
            mats = [m for m in mats if m.nnz]
            idx = self.sp.add_many([self._key_dict(m) for m in mats], limit=self.dim_cap)
            for i in idx:
                self.mats.append(mats[i])
            if self.sp.dim > 256 and self.sp.fill() > DENSE_SWITCH_FILL * self.d * self.d and self._dense_fits():
                self._to_dense()
            self._report()
            return
        V = np.stack([m.ravel() for m in mats])
        idx = self.span.add_many(V, limit=self.dim_cap)
        for i in idx:
            self.mats.append(mats[i])
        self._report()

    def _check(self, deadline):
        if self.dim >= self.max_dim:
            self.status = "saturated"
            raise ClosureStop
        if self.dim_cap is not None and self.dim >= self.dim_cap:
            self.status = "cap"
            raise ClosureStop
        used = (
            (self.span.nbytes() + self.dim * self.d * self.d * 8)
            if self.mode == "dense"
            else self.sp.nnz * 120 + sum(m.nnz for m in self.mats) * 16
        )
        if self.mem_cap is not None and used > self.mem_cap:
            self.status = "cap"
            raise ClosureStop
        if deadline is not None and time.monotonic() > deadline:
            self.status = "timeout"
            raise ClosureStop

    def add_generator(self, g, deadline: float | None = None) -> int:
        G = _Gen(g, self.p)
        self.gens.append(G)
        gi = len(self.gens) - 1
        self._push([G.csr().copy() if self.mode == "sparse" else G.dense.copy()])
        # old elements [0, ptr) were closed under old generators: bracket them with the new one
        self._backlog.append((gi, 0, self.ptr))
        return self.resume(deadline)

    def resume(self, deadline: float | None = None) -> int:
        self.status = "exact"
        try:
            self._check(deadline)
            while self._backlog:
                gi, start, stop = self._backlog[0]
                G = self.gens[gi]
                for a in range(start, stop, self.batch):
                    b = min(stop, a + self.batch)
                    self._push([self._bracket(G, self.mats[j]) for j in range(a, b)])
                    self._backlog[0] = (gi, b, stop)
                    self._check(deadline)
                self._backlog.pop(0)
            while self.ptr < len(self.mats):
                a, b = self.ptr, min(len(self.mats), self.ptr + max(1, self.batch // max(1, len(self.gens))))
                out = []
                for j in range(a, b):
                    M = self.mats[j]
                    out.extend(self._bracket(G, M) for G in self.gens)
                self._push(out)
                self.ptr = b
                self._check(deadline)
        except ClosureStop:
            pass
        if self.status == "exact" and self.dim >= self.max_dim:
            self.status = "saturated"
        return self.dim

    @property
    def complete(self) -> bool:
        return (
            self.status in ("exact", "saturated")
            and not self._backlog
            and self.ptr >= len(self.mats)
            or self.status == "saturated"
        )

    def contains(self, g) -> bool:
        G = _Gen(g, self.p)
        if self.mode == "sparse":
            return self.sp.contains(self._key_dict(G.csr()))
        return self.span.contains(G.dense.ravel())

    def one_bracket_delta(self, g) -> int:
        """Rank increase of span U {g} U [g, basis] (cheap lower bound on the dimension the candidate adds)."""
        G = _Gen(g, self.p)
        if self.mode == "sparse":
            import copy

            tmp = copy.deepcopy(self.sp)
            d0 = tmp.dim
            tmp.add_many(
                [self._key_dict(G.csr())]
                + [self._key_dict(G.bracket_sparse(M)) for M in self.mats]
            )
            return tmp.dim - d0
        V = [G.dense.ravel()] + [G.bracket(M).ravel() for M in self.mats]
        R = self.span.reduce(np.stack(V))
        tmp = Span(self.d * self.d, self.p)
        tmp.add_many(R)
        return tmp.dim


def closure_dim(gens, p: int = P_DEFAULT, max_dim=None, dim_cap=None, time_cap_s=None, mem_cap_gb=None):
    """One-shot closure. gens: list of d x d integer (GF(p)) matrices. Returns (dim, status)."""
    gens = list(gens)
    d = np.asarray(gens[0]).shape[0]
    C = LieClosure(d, p, max_dim=max_dim, dim_cap=dim_cap, mem_cap_gb=mem_cap_gb)
    deadline = None if time_cap_s is None else time.monotonic() + time_cap_s
    for g in gens:
        C.add_generator(g, deadline)
        if C.status in ("timeout", "cap", "saturated"):
            if C.status == "saturated":
                return C.dim, "saturated"
            return C.dim, C.status
    return C.dim, C.status
