"""Generators: Hermitian operators G with exact exp(-i theta G) on statevectors and exact GF(p) forms.

Kinds
    PauliSum        sum_k c_k P(x_k, z_k) (qubit problems; pools, mixers, cost Hamiltonians, molecules)
    Diagonal        diag(h) (cost layers; TSP feasible H_C = diag(L))
    PermInvolution  A psi = psi[perm] on a support (feasible-subspace swaps S_uv, T_ij, G_uv,ij)
    Antisym         G = iA with A real antisymmetric (fermionic excitations; exp via A^3 = -A when it holds)
    SparseHermitian generic sparse Hermitian (H_M, sums), exp via cached eigendecomposition or expm_multiply

Every generator provides: matvec, expm(theta, psi) = exp(-i theta G) psi, dense(), gfp(p, draw) for the exact
DLA (generic integer weights for draw s when `generic=True`), and `sentence(p, draw)` for Pauli sums.
"""

from __future__ import annotations

import os
from fractions import Fraction

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import connected_components

from hpcqc.core.conventions import DTYPE, P_DEFAULT, wire_bit
from hpcqc.sim.device import host, on_gpu, once, xp_of


def _gpu():
    from hpcqc.sim import gpu

    return gpu


PRECOMPUTE_MAX = 1 << 23  # max K*d entries of cached per-term index/sign arrays of one operator (~200 MB)
# total host memory for those caches over all operators (a pool of ~1000 Pauli strings at 16 qubits needs 1.6 GB
# uncached-per-operator; the wall study ran out of host RAM at 18 qubits before this budget existed)
PRECOMPUTE_BUDGET = int(os.environ.get("HPCQC_PRECOMPUTE_MB", "1024")) << 20
_PRE_USED = [0]
_BASIS = {}


def _basis(d):
    """One shared arange(d) per dimension (was one copy per operator: 8 d bytes each)."""
    b = _BASIS.get(d)
    if b is None:
        b = _BASIS[d] = np.arange(d, dtype=np.uint64)
    return b


def _pc(a):
    return np.bitwise_count(a).astype(np.int64)


def frac_mod(c: float, p: int) -> int:
    """Map a real coefficient that is a small rational (1, -1, 1/2, ...) to GF(p)."""
    f = Fraction(c).limit_denominator(64)
    if abs(float(f) - c) > 1e-12:
        raise ValueError(f"coefficient {c} is not a small rational; mark the generator generic=True")
    return (f.numerator % p) * pow(f.denominator, p - 2, p) % p


def value_generic_int(c: float, draw: int, p: int) -> int:
    """Generic GF(p) weight that depends only on the value |c| (rounded to 1e-10) and the draw; sign(c) kept."""
    key = int(round(abs(float(c)) * 1e10))
    w = int(np.random.default_rng([draw, key, 7919]).integers(1, p))
    return w if c > 0 else (p - w) % p


def generic_ints(n_terms: int, draw: int, p: int, salt: int = 0) -> np.ndarray:
    """Generic integer weights for draw s (spec 8.1): default_rng(s).integers(1, p)."""
    rng = np.random.default_rng([draw, salt]) if salt else np.random.default_rng(draw)
    return rng.integers(1, p, size=n_terms)


class Generator:
    kind = "abstract"

    def __init__(self, name: str, d: int, n: int | None = None, support=(), generic: bool = False, meta=None):
        self.name, self.d, self.n = name, d, n
        self.support = tuple(support)
        self.generic = generic
        self.meta = dict(meta or {})
        self.gfp_fn = None  # optional override: f(p, draw) -> GF(p) dense matrix
        self.sentence_fn = None  # optional override for Pauli sums: f(p, draw) -> Sentence

    # --- simulation
    def matvec(self, psi):
        raise NotImplementedError

    def expm(self, theta: float, psi):
        raise NotImplementedError

    def dense(self) -> np.ndarray:
        I = np.eye(self.d, dtype=DTYPE)
        return np.stack([self.matvec(I[:, k]) for k in range(self.d)], axis=1)

    def expval(self, psi) -> float:
        return float(xp_of(psi).vdot(psi, self.matvec(psi)).real)

    @property
    def involutory(self) -> bool:
        return False

    def op_norm(self) -> float:
        """Spectral norm ||G|| (or an upper bound), for scale-free gradient shares |g| / (2 dH ||G||) <= 1.
        Generic fallback: largest |eigenvalue| by Lanczos on matvec (dense for d <= 64); cached."""
        if getattr(self, "_op_norm", None) is None:
            if self.involutory:
                self._op_norm = 1.0
            elif self.d <= 64:
                self._op_norm = float(np.max(np.abs(np.linalg.eigvalsh(self.dense()))))
            else:
                from scipy.sparse.linalg import LinearOperator, eigsh

                A = LinearOperator((self.d, self.d), matvec=lambda v: self.matvec(np.asarray(v, dtype=DTYPE).ravel()),
                                   dtype=DTYPE)  # fmt: skip
                self._op_norm = float(abs(eigsh(A, k=1, which="LM", return_eigenvectors=False, tol=1e-6)[0]))
        return self._op_norm

    # --- exact algebra
    def gfp(self, p: int = P_DEFAULT, draw: int = 0) -> np.ndarray:
        if self.gfp_fn is not None:
            return self.gfp_fn(p, draw)
        from hpcqc.dla.gfp import to_gfp

        if self.generic:
            raise ValueError(f"{self.name}: generic generator needs a gfp_fn")
        return to_gfp(self.dense(), p)

    def gfp_sub(self, idx, p: int = P_DEFAULT, draw: int = 0):
        """The rows and columns `idx` of gfp(p, draw) as a sparse int64 matrix. Overridden where it can be built
        without the d x d table (32 GB at 16 qubits)."""
        return sp.csr_matrix(self.gfp(p, draw)[np.ix_(idx, idx)].astype(np.int64))

    def sentence(self, p: int = P_DEFAULT, draw: int = 0):
        return None

    def __repr__(self):
        return f"<{self.kind} {self.name}>"


FAST_FROM = 13  # qubits; below, mixer and cost layer keep the old path, so that finished runs repeat to the last digit


class SingleX:
    """sum_q c_q X_q (the mixer) on many qubits at once: four neighbouring qubits per small matrix. The state is a
    table with the four qubits as rows; after each step it is turned, so that the next four are the rows, and after the
    last step the order is the old one. Same result up to rounding (tests/unit/test_fast_mixer.py)."""

    def __init__(self, coeffs):
        self.groups = [coeffs[q : q + 4] for q in range(0, len(coeffs), 4)]

    def expm(self, theta, psi):
        for cs in self.groups:
            M = np.ones((1, 1), dtype=DTYPE)
            for c in cs:
                a = theta * c
                M = np.kron(M, np.array([[np.cos(a), -1j * np.sin(a)], [-1j * np.sin(a), np.cos(a)]]))
            psi = (psi.reshape(len(M), -1).T @ M.T).reshape(-1)
        return psi

    def matvec(self, psi):
        out = np.zeros(len(psi), dtype=DTYPE)
        for cs in self.groups:
            k = 1 << len(cs)
            M = np.zeros((k, k), dtype=DTYPE)
            for j, c in enumerate(cs):
                M[np.arange(k), np.arange(k) ^ (k >> (j + 1))] += c
            T = psi.reshape(k, -1).T
            out, psi = (out.reshape(k, -1).T + T @ M.T).reshape(-1), T.reshape(-1)
        return out


TABLE_FROM = 200  # strings: from here on a sum on the CPU is applied as one sparse table (PauliSum.table)


class PauliSum(Generator):
    """sum_k c_k P(x_k, z_k), P Hermitian (Y on a wire = both bits set)."""

    kind = "pauli"

    def __init__(self, name, n, terms, generic=False, meta=None, weight_ids=None, by_value=False):
        terms = [(float(c), int(x), int(z)) for c, x, z in terms if abs(c) > 0]
        sup = sorted({q for _, x, z in terms for q in range(n) if (x | z) & wire_bit(q, n)})
        super().__init__(name, 1 << n, n, sup, generic, meta)
        self.terms = terms
        self.weight_ids = weight_ids  # optional: generic weight index per term (shared weights)
        # by_value (generic only): the generic weight is a function of the coefficient value, sign kept: equal |c|
        # share one weight in this AND every other by_value generator (keeps H = H1 + H2 and spin-symmetric equal
        # coefficients exact in the DLA; molecules, where coefficients are integrals, not independent numbers)
        self.by_value = by_value
        self.c = np.array([t[0] for t in terms])
        self.x = np.array([t[1] for t in terms], dtype=np.uint64)
        self.z = np.array([t[2] for t in terms], dtype=np.uint64)
        b = _basis(self.d)
        self._b = b
        self._diag_only = bool(np.all(self.x == 0))
        if self._diag_only:
            self.diag = np.zeros(self.d)
            for c, z in zip(self.c, self.z):  # O(d) memory (no K x d sign matrix)
                self.diag += c * (1 - 2 * (_pc(b & z) & 1))
        else:
            self.diag = None
        # commuting terms -> exact product formula
        self._commuting = True
        if len(terms) > 1 and not self._diag_only:
            anti = (_pc(self.x[:, None] & self.z[None]) + _pc(self.z[:, None] & self.x[None])) & 1
            self._commuting = not np.any(anti)
        # per-term index/sign arrays are cached lazily, on the first CPU application, while K*d stays small and the
        # global budget allows (memory O(K d)); otherwise they are recomputed per application (two vectorised bit
        # operations). GPU runs never build them.
        self._pre = None
        self._pre_tried = False
        self._sparse = None
        self._eig = None
        self._table = None
        self._single_x = None
        if n >= FAST_FROM and len(terms) > 1 and all(z == 0 and x and not x & (x - 1) for _, x, z in terms):
            coeffs = [0.0] * n
            for c, x, _ in terms:
                coeffs[n - x.bit_length()] += c  # wire 0 = most significant bit
            self._single_x = SingleX(coeffs)

    @staticmethod
    def from_string(name, n, spec: str, coeff: float = 1.0, **kw):
        """spec like 'X0 Z1' or 'Y1Z2' (wire numbers after letters)."""
        x, z = pauli_masks(spec, n)
        return PauliSum(name, n, [(coeff, x, z)], **kw)

    def _term_idx_sgn(self, k):
        x, z = self.x[k], self.z[k]
        j = self._b ^ x
        sgn = ((1j) ** ((int(x) & int(z)).bit_count() % 4)) * (1 - 2 * (_pc(j & z) & 1))
        return j.astype(np.int64), sgn

    def _term(self, k):
        if self._pre is None and not self._pre_tried:
            self._pre_tried = True
            nbytes = len(self.terms) * self.d * 24  # int64 index + complex128 sign
            if len(self.terms) * self.d <= PRECOMPUTE_MAX and _PRE_USED[0] + nbytes <= PRECOMPUTE_BUDGET:
                self._pre = [self._term_idx_sgn(i) for i in range(len(self.terms))]
                _PRE_USED[0] += nbytes
        return self._pre[k] if self._pre is not None else self._term_idx_sgn(k)

    def term_apply(self, k, psi):
        idx, sgn = self._term(k)
        return sgn * psi[idx]

    def matvec(self, psi):
        if on_gpu(psi):
            return _gpu().matvec(self, psi)
        if self._diag_only:
            return self.diag * psi
        if self._single_x is not None and psi.ndim == 1:
            return self._single_x.matvec(psi)
        if len(self.terms) >= 32 and psi.ndim == 1:
            # a large Hamiltonian on a host vector (energies and dH in the metrics and the selection): H8 has 2 912
            # terms, 1 s on the CPU under WSL, 4 s on Windows, 0.02 s on the GPU with both transfers
            dev = once(psi)
            if dev is not None:
                return host(_gpu().matvec(self, dev))
            if len(self.terms) >= TABLE_FROM and self.d >= 1024:
                M = self.table()
                if np.iscomplexobj(M.data):
                    return M @ psi
                out = np.empty(self.d, dtype=DTYPE)
                out.real, out.imag = M @ np.real(psi), M @ np.imag(psi)
                return out
        out = np.zeros_like(psi, dtype=DTYPE)
        for k in range(len(self.terms)):
            out += self.c[k] * self.term_apply(k, psi)
        return out

    @property
    def involutory(self):
        return len(self.terms) == 1 and abs(abs(self.c[0]) - 1) < 1e-14

    def op_norm(self):
        """sum |c_k|: exact for one string and for sums like sum X (commuting strings, common eigenvector);
        otherwise an upper bound, which still keeps |g| / (2 dH ||G||) <= 1."""
        return float(np.sum(np.abs(self.c))) if len(self.terms) else 0.0

    def _phase(self, theta):
        if self.n < FAST_FROM:
            return np.exp(-1j * theta * self.diag)
        a, out = theta * self.diag, np.empty(self.d, dtype=DTYPE)  # the same, without the slow complex exponential
        out.real, out.imag = np.cos(a), -np.sin(a)
        return out

    def expm(self, theta, psi):
        if on_gpu(psi):
            return _gpu().expm(self, theta, psi)
        if self._diag_only:
            return self._phase(theta) * psi
        if self._single_x is not None and psi.ndim == 1:
            return self._single_x.expm(theta, psi)
        if self._commuting:
            out = psi
            for k in range(len(self.terms)):
                a = theta * self.c[k]
                out = np.cos(a) * out - 1j * np.sin(a) * self.term_apply(k, out)
            return out
        return self._expm_general(theta, psi)

    def table(self):
        """The whole sum as one sparse matrix without its zeros, built once. For the Hamiltonians of molecules: H4 in
        the 3-21G basis has 2,912 strings on 16 qubits, but strings
        that flip the same qubits cancel on most answers (electrons cannot appear or vanish). Same numbers up to
        rounding, one application 0.03 s instead of 1 s."""
        if self._table is None:
            groups, b = {}, self._b.astype(np.int64)
            for k in range(len(self.terms)):
                groups.setdefault(int(self.x[k]), []).append(k)
            rows, cols, vals = [], [], []
            for x, ks in groups.items():
                j, v = b ^ x, np.zeros(self.d, dtype=DTYPE)
                for k in ks:
                    z = int(self.z[k])
                    v += self.c[k] * (1j) ** ((x & z).bit_count() % 4) * (1 - 2 * (_pc(j & z) & 1).astype(np.int64))
                keep = np.flatnonzero(np.abs(v) > 1e-14 * sum(abs(self.c[k]) for k in ks))
                rows.append(keep)
                cols.append(j[keep])
                vals.append(v[keep])
            v = np.concatenate(vals)
            v = v if np.abs(v.imag).max(initial=0.0) else v.real
            self._table = sp.csr_matrix((v, (np.concatenate(rows), np.concatenate(cols))), shape=(self.d, self.d))
        return self._table

    def sparse(self):
        if self._sparse is None:
            rows, cols, vals = [], [], []
            for k in range(len(self.terms)):
                idx, sgn = self._term(k)
                rows.append(idx)
                cols.append(self._b.astype(np.int64))
                vals.append(self.c[k] * sgn)
            # psi_out[b] = sum sgn[b] psi[idx[b]]  => M[b, idx[b]] = sgn[b]
            self._sparse = sp.csr_matrix(
                (np.concatenate(vals), (np.concatenate(cols), np.concatenate(rows))), shape=(self.d, self.d)
            )
        return self._sparse

    def _expm_general(self, theta, psi):
        if self.d <= 4096:
            if self._eig is None:
                self._eig = np.linalg.eigh(self.sparse().toarray())
            w, V = self._eig
            return V @ (np.exp(-1j * theta * w) * (V.conj().T @ psi))
        return spla.expm_multiply(-1j * theta * self.sparse(), psi)

    def dense(self):
        return self.sparse().toarray()

    def gfp(self, p=P_DEFAULT, draw=0):
        if self.gfp_fn is not None:
            return self.gfp_fn(p, draw)
        from hpcqc.dla.pauli import sentence_dense

        return sentence_dense(self.sentence(p, draw), self.n, p)

    def gfp_sub(self, idx, p=P_DEFAULT, draw=0):
        if self.gfp_fn is not None:
            return super().gfp_sub(idx, p, draw)
        from hpcqc.dla.gfp import sqrt_minus_one

        idx = np.asarray(idx, dtype=np.int64)
        m, b, s = len(idx), idx.astype(np.uint64), self.sentence(p, draw)
        pos = np.full(self.d, -1, dtype=np.int64)
        pos[idx] = np.arange(m)
        iota = sqrt_minus_one(p)
        M = sp.csr_matrix((m, m), dtype=np.int64)
        for x, z, c in zip(s.x.tolist(), s.z.tolist(), s.c.tolist()):
            row = pos[(b ^ np.uint64(x)).astype(np.int64)]  # P|b> = i^{#Y} (-1)^{|b & z|} |b ^ x>
            keep = np.flatnonzero(row >= 0)
            v = c * pow(iota, (x & z).bit_count() % 4, p) % p
            sgn = 1 - 2 * (_pc(b[keep] & np.uint64(z)).astype(np.int64) & 1)
            M = M + sp.csr_matrix((v * sgn % p, (row[keep], keep)), shape=(m, m))
        M.data %= p
        M.eliminate_zeros()
        return M

    def int_coeffs(self, p, draw):
        if self.generic:
            if self.by_value:
                return [value_generic_int(c, draw, p) for c in self.c]
            if self.weight_ids is not None:
                w = generic_ints(max(self.weight_ids) + 1, draw, p)
                return [int(w[i]) for i in self.weight_ids]
            return [int(v) for v in generic_ints(len(self.terms), draw, p)]
        return [frac_mod(c, p) for c in self.c]

    def sentence(self, p=P_DEFAULT, draw=0):
        from hpcqc.dla.pauli import Sentence

        if self.sentence_fn is not None:
            return self.sentence_fn(p, draw)
        cs = self.int_coeffs(p, draw)
        return Sentence.from_terms([(c, x, z) for c, (_, x, z) in zip(cs, self.terms)], p)

    def strings(self):
        return [(int(x), int(z)) for x, z in zip(self.x, self.z)]


class Diagonal(Generator):
    kind = "diag"

    def __init__(self, name, h, n=None, generic=False, meta=None):
        h = np.asarray(h, dtype=float)
        super().__init__(name, len(h), n, tuple(range(n)) if n else (), generic, meta)
        self.diag = h

    def op_norm(self):
        return float(np.max(np.abs(self.diag))) if len(self.diag) else 0.0

    def matvec(self, psi):
        if on_gpu(psi):
            return _gpu().matvec(self, psi)
        return self.diag * psi

    def expm(self, theta, psi):
        if on_gpu(psi):
            return _gpu().expm(self, theta, psi)
        return np.exp(-1j * theta * self.diag) * psi

    def dense(self):
        return np.diag(self.diag).astype(DTYPE)

    def gfp(self, p=P_DEFAULT, draw=0):
        if self.gfp_fn is not None:
            return self.gfp_fn(p, draw)
        if self.generic:
            raise ValueError(f"{self.name}: generic diagonal needs gfp_fn")
        from hpcqc.dla.gfp import to_gfp

        return np.diag(to_gfp(self.diag, p))


class PermInvolution(Generator):
    """A psi = psi[perm] restricted to `mask` (0 elsewhere). perm[perm] == arange on the mask."""

    kind = "perm"

    def __init__(self, name, perm, mask=None, meta=None, support=()):
        perm = np.asarray(perm, dtype=np.int64)
        super().__init__(name, len(perm), None, support, False, meta)
        self.perm = perm
        self.mask = None if mask is None or np.all(mask) else np.asarray(mask, dtype=bool)
        sel = np.arange(len(perm)) if self.mask is None else np.flatnonzero(self.mask)
        assert np.all(perm[perm[sel]] == sel), "not an involution"

    def matvec(self, psi):
        if on_gpu(psi):
            return _gpu().matvec(self, psi)
        out = psi[self.perm]
        if self.mask is not None:
            out = np.where(self.mask, out, 0)
        return out

    @property
    def involutory(self):
        return self.mask is None

    def op_norm(self):
        return 1.0  # eigenvalues +-1 on the mask, 0 elsewhere

    def expm(self, theta, psi):
        if on_gpu(psi):
            return _gpu().expm(self, theta, psi)
        c, s = np.cos(theta), np.sin(theta)
        if self.mask is None:
            return c * psi - 1j * s * psi[self.perm]
        return np.where(self.mask, c * psi - 1j * s * psi[self.perm], psi)

    def dense(self):
        M = np.zeros((self.d, self.d), dtype=DTYPE)
        cols = np.arange(self.d) if self.mask is None else np.flatnonzero(self.mask)
        M[self.perm[cols], cols] = 1  # (A psi)[t] = psi[perm[t]]  => M[t, perm[t]] = 1; symmetric
        return M

    def gfp(self, p=P_DEFAULT, draw=0):
        return self.dense().real.astype(np.float64)


class Antisym(Generator):
    """G = iA, A real antisymmetric sparse; exp(-i theta G) = exp(theta A)."""

    kind = "antisym"

    def __init__(self, name, A, n=None, meta=None, support=()):
        A = sp.csr_matrix(A, dtype=float)
        super().__init__(name, A.shape[0], n, support, False, meta)
        self.A = A
        self._A2 = self._flags = None
        self._levels = 0  # not computed yet

    # A^2 and the two structure flags are computed on first use: the CEO pool of H8 has 2 464 operators and only the
    # selected ones are ever exponentiated (storing every A^2 took 1.8 GB; H8 runs started at 8 GB of RAM).
    @property
    def A2(self):
        if self._A2 is None:
            self._A2 = self.A @ self.A
        return self._A2

    def _structure(self):
        if self._flags is None:
            A = self.A
            A2 = A @ A if self._A2 is None else self._A2
            cubic = bool(abs(A2 @ A + A).max() < 1e-12) if A.nnz else True
            sq = bool(abs(A2 + sp.eye(A.shape[0])).max() < 1e-12) if A.nnz else False
            self._flags = (cubic, sq)
        return self._flags

    @property
    def _cubic(self):  # A^3 = -A
        return self._structure()[0]

    @property
    def _sq(self):  # A^2 = -I
        return self._structure()[1]

    def matvec(self, psi):
        if on_gpu(psi):
            return _gpu().matvec(self, psi)
        return 1j * (self.A @ psi)

    @property
    def involutory(self):
        return self._sq  # (iA)^2 = -A^2 = I

    def op_norm(self):
        if self._cubic:  # A^3 = -A: eigenvalues of iA in {0, +-1}
            return 1.0 if self.A.nnz else 0.0
        return Generator.op_norm(self)

    def expm(self, theta, psi):
        if on_gpu(psi):
            return _gpu().expm(self, theta, psi)
        if self._cubic:
            return psi + np.sin(theta) * (self.A @ psi) + (1 - np.cos(theta)) * (self.A2 @ psi)
        L = self.levels()
        if L is None:
            return spla.expm_multiply(theta * self.A, psi)
        # exact: exp(theta A) = C(A^2) + A S(A^2), where C and S are the polynomials through cos(theta l) and sin(theta
        # l) / l at y = -l^2 for every level l (Newton's form)
        y = -(L**2)
        c = np.cos(theta * L)
        t = np.array([theta if x == 0 else np.sin(theta * x) / x for x in L])
        for k in range(1, len(L)):  # divided differences
            c[k:] = (c[k:] - c[k - 1 : -1]) / (y[k:] - y[:-k])
            t[k:] = (t[k:] - t[k - 1 : -1]) / (y[k:] - y[:-k])
        v, C, S = psi, c[0] * psi, t[0] * psi
        for k in range(1, len(L)):
            v = self.A @ (self.A @ v) - y[k - 1] * v
            C, S = C + c[k] * v, S + t[k] * v
        return C + self.A @ S

    def levels(self):
        """The different values l of the eigenvalues +- i l of A, from its small blocks. Sums of a few excitations
        (spin pairs, spin singlets) have only a handful.
        None: large blocks or many levels, then the general routine is used."""
        if isinstance(self._levels, int):
            self._levels = None
            on = np.flatnonzero(np.diff(self.A.indptr))
            M = self.A[on][:, on].tocoo()
            count, label = connected_components(M, directed=False)
            size = np.bincount(label, minlength=count)
            if size.max(initial=0) <= 64:
                first = np.concatenate([[0], np.cumsum(size)[:-1]])
                place = np.empty(len(on), dtype=np.int64)
                place[np.argsort(label, kind="stable")] = np.arange(len(on))
                place -= first[label]  # position of a row inside its block
                found = [np.zeros(1)]
                for k in np.unique(size):
                    which = np.flatnonzero(size == k)
                    number = np.full(count, -1)
                    number[which] = np.arange(len(which))
                    use = number[label[M.row]] >= 0
                    B = np.zeros((len(which), k, k))
                    B[number[label[M.row[use]]], place[M.row[use]], place[M.col[use]]] = M.data[use]
                    found.append(np.abs(np.linalg.eigvalsh(1j * np.unique(B, axis=0))).ravel())
                L = np.sort(np.concatenate(found))
                L = np.array(
                    [g.mean() for g in np.split(L, np.flatnonzero(np.diff(L) > 1e-8) + 1)]
                )  # equal up to rounding: one level
                L[0] = 0.0
                if len(L) <= 12:
                    self._levels = L
        return self._levels

    def dense(self):
        return 1j * self.A.toarray()

    def gfp(self, p=P_DEFAULT, draw=0):
        from hpcqc.dla.gfp import sqrt_minus_one, to_gfp

        return (to_gfp(self.A.toarray(), p) * sqrt_minus_one(p)) % p

    def gfp_sub(self, idx, p=P_DEFAULT, draw=0):
        from hpcqc.dla.gfp import sqrt_minus_one, to_gfp

        M = self.A[idx][:, idx].tocsr()
        v = to_gfp(M.data, p).astype(np.int64) * sqrt_minus_one(p) % p
        M = sp.csr_matrix((v, M.indices, M.indptr), shape=M.shape)
        M.eliminate_zeros()
        return M


class SparseHermitian(Generator):
    kind = "sparse"

    def __init__(self, name, H, n=None, meta=None, generic=False, support=()):
        H = sp.csr_matrix(H)
        super().__init__(name, H.shape[0], n, support, generic, meta)
        self.H = H
        self._eig = None

    def matvec(self, psi):
        if on_gpu(psi):
            return _gpu().matvec(self, psi)
        return self.H @ psi

    def expm(self, theta, psi):
        if on_gpu(psi):
            return _gpu().expm(self, theta, psi)
        if self.d <= 4096:
            if self._eig is None:
                self._eig = np.linalg.eigh(self.H.toarray())
            w, V = self._eig
            return V @ (np.exp(-1j * theta * w) * (V.conj().T @ psi))
        return spla.expm_multiply(-1j * theta * self.H, psi)

    def dense(self):
        return self.H.toarray().astype(DTYPE)


class LazySparseHermitian(SparseHermitian):
    """A SparseHermitian whose matrix is built on first use. The TSP swap mixer H_M has C(n-1, 2) entries per tour
    (163 M at 11 cities, about 2 GB), and only fixed-mixer methods (QAOA, FALQON, dropout, PECT) apply it; growth
    from a pool never does."""

    def __init__(self, name, d, build, n=None, meta=None, generic=False, support=()):
        Generator.__init__(self, name, d, n, support, generic, meta)
        self._build, self._H, self._eig = build, None, None

    @property
    def H(self):
        if self._H is None:
            self._H = sp.csr_matrix(self._build())
            self._build = None
        return self._H


# ---------------------------------------------------------------- helpers


def pauli_masks(spec: str, n: int):
    """'X0 Y1 Z2' or 'X0Y1Z2' -> (x, z) masks."""
    import re

    x = z = 0
    for op, w in re.findall(r"([IXYZ])(\d+)", spec.replace(" ", "")):
        b = wire_bit(int(w), n)
        if op in "XY":
            x |= b
        if op in "YZ":
            z |= b
    return x, z


def pauli_name(x: int, z: int, n: int) -> str:
    s = ""
    for q in range(n):
        b = wire_bit(q, n)
        o = {(0, 0): "", (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}[(bool(x & b), bool(z & b))]
        if o:
            s += f"{o}{q}"
    return s or "I"


def from_pennylane(name, H, n, generic=False):
    """qml operator / Hamiltonian -> PauliSum (wire order range(n))."""
    import pennylane as qml

    ps = qml.pauli.pauli_sentence(H)
    terms = []
    for pw, c in ps.items():
        x = z = 0
        for w, o in pw.items():
            b = wire_bit(int(w), n)
            if o in "XY":
                x |= b
            if o in "YZ":
                z |= b
        cc = complex(c)
        assert abs(cc.imag) < 1e-12, "non-Hermitian coefficient"
        terms.append((cc.real, x, z))
    return PauliSum(name, n, terms, generic=generic)


def to_pennylane(g: PauliSum):
    import pennylane as qml

    ops, cs = [], []
    for c, x, z in g.terms:
        word = {}
        for q in range(g.n):
            b = wire_bit(q, g.n)
            o = {(0, 0): None, (1, 0): "X", (1, 1): "Y", (0, 1): "Z"}[(bool(x & b), bool(z & b))]
            if o:
                word[q] = o
        cs.append(c)
        ops.append(qml.pauli.PauliWord(word).operation() if word else qml.Identity(0))
    return qml.Hamiltonian(cs, ops)
