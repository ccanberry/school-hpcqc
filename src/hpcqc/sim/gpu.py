"""CuPy implementations of Generator / FixedGate actions (called when the state is a CuPy array).

Pauli sums use one fused kernel: (P psi)[b] = c i^{#Y} (-1)^{popcount((b^x) & z)} psi[b^x], summed over terms, so
no per-term index or sign arrays are stored on the device (memory O(d) instead of O(K d)).
Exponentials:
    diagonal / Pauli-diagonal   exp(-i theta h) * psi
    commuting Pauli terms       product of cos(a) - i sin(a) P_k  (exact)
    permutation involution      cos - i sin psi[perm]             (exact)
    antisymmetric with A^3=-A   psi + sin A psi + (1 - cos) A^2 psi
    otherwise                   truncated Taylor series in steps of norm*|theta| <= 1 (tolerance 1e-15 relative)
Device copies of the operator data are cached on the generator (`_gpu` dict).
"""

from __future__ import annotations

import math

import numpy as np

from hpcqc.sim.device import cupy

_K = {}


def _kernels():
    if not _K:
        cp = cupy()
        _K["sum"] = cp.ElementwiseKernel(
            "raw T psi, raw uint64 x, raw uint64 z, raw T cf, int32 K",
            "T out",
            """
            unsigned long long b = (unsigned long long) i;
            T acc = T(0, 0);
            for (int k = 0; k < K; k++) {
                unsigned long long j = b ^ x[k];
                T v = cf[k] * psi[j];
                acc += (__popcll(j & z[k]) & 1) ? -v : v;
            }
            out = acc;
            """,
            "hpcqc_pauli_sum",
        )
        _K["rot"] = cp.ElementwiseKernel(
            "raw T psi, uint64 x, uint64 z, T cf, float64 ca, float64 sa",
            "T out",
            """
            unsigned long long b = (unsigned long long) i;
            unsigned long long j = b ^ x;
            T v = cf * psi[j];
            if (__popcll(j & z) & 1) v = -v;
            out = ca * psi[b] - T(0, sa) * v;
            """,
            "hpcqc_pauli_rot",
        )
    return _K


def _cache(g, key, fn):
    c = g.__dict__.setdefault("_gpu", {})
    if key not in c:
        c[key] = fn()
    return c[key]


# ---------------------------------------------------------------- Pauli sums


def _pauli_data(g):
    cp = cupy()

    def mk():
        ph = np.array([1j ** (int(x & z).bit_count() % 4) for x, z in zip(g.x, g.z)])
        return (
            cp.asarray(g.x.astype(np.uint64)),
            cp.asarray(g.z.astype(np.uint64)),
            cp.asarray((g.c * ph).astype(complex)),
        )

    return _cache(g, "pauli", mk)


def pauli_matvec(g, psi):
    cp = cupy()
    if g._diag_only:
        return _cache(g, "diag", lambda: cp.asarray(g.diag)) * psi
    x, z, cf = _pauli_data(g)
    return _kernels()["sum"](psi, x, z, cf, np.int32(len(g.terms)), size=psi.size)


def pauli_expm(g, theta, psi):
    cp = cupy()
    if g._diag_only:
        return cp.exp(-1j * theta * _cache(g, "diag", lambda: cp.asarray(g.diag))) * psi
    if g._commuting:
        ph = [1j ** (int(x & z).bit_count() % 4) for x, z in zip(g.x, g.z)]
        rot = _kernels()["rot"]
        out = psi
        for k in range(len(g.terms)):
            a = theta * g.c[k]
            out = rot(
                out, np.uint64(g.x[k]), np.uint64(g.z[k]), np.complex128(ph[k]), math.cos(a), math.sin(a), size=out.size
            )
        return out
    return taylor_expm(lambda v: pauli_matvec(g, v), theta, psi, float(np.abs(g.c).sum()))


# ---------------------------------------------------------------- other generators


def _sparse(g, attr):
    import cupyx.scipy.sparse as cs

    return _cache(g, attr, lambda: cs.csr_matrix(getattr(g, attr).astype(complex)))


def _norm1(g, M):
    return _cache(g, "norm", lambda: float(abs(M).sum(axis=0).max()) if M.nnz else 0.0)


def matvec(g, psi):
    cp = cupy()
    k = g.kind
    if k == "pauli":
        return pauli_matvec(g, psi)
    if k == "diag":
        return _cache(g, "diag", lambda: cp.asarray(g.diag)) * psi
    if k == "perm":
        perm = _cache(g, "perm", lambda: cp.asarray(g.perm))
        out = psi[perm]
        if g.mask is not None:
            out = cp.where(_cache(g, "mask", lambda: cp.asarray(g.mask)), out, 0)
        return out
    if k == "antisym":
        return 1j * (_sparse(g, "A") @ psi)
    if k == "sparse":
        return _sparse(g, "H") @ psi
    raise NotImplementedError(f"no GPU matvec for generator kind {k}")


def expm(g, theta, psi):
    cp = cupy()
    k = g.kind
    if k == "pauli":
        return pauli_expm(g, theta, psi)
    if k == "diag":
        return cp.exp(-1j * theta * _cache(g, "diag", lambda: cp.asarray(g.diag))) * psi
    if k == "perm":
        perm = _cache(g, "perm", lambda: cp.asarray(g.perm))
        new = math.cos(theta) * psi - 1j * math.sin(theta) * psi[perm]
        if g.mask is None:
            return new
        return cp.where(_cache(g, "mask", lambda: cp.asarray(g.mask)), new, psi)
    if k == "antisym":
        A = _sparse(g, "A")
        if g._cubic:
            return psi + math.sin(theta) * (A @ psi) + (1 - math.cos(theta)) * (_sparse(g, "A2") @ psi)
        return taylor_expm(lambda v: 1j * (A @ v), theta, psi, _norm1(g, g.A))
    if k == "sparse":
        H = _sparse(g, "H")
        return taylor_expm(lambda v: H @ v, theta, psi, _norm1(g, g.H))
    raise NotImplementedError(f"no GPU expm for generator kind {k}")


def taylor_expm(mv, theta, psi, norm, tol=1e-15):
    """exp(-i theta G) psi for Hermitian G with ||G|| <= norm, by s steps of a truncated Taylor series."""
    cp = cupy()
    if norm == 0 or theta == 0:
        return psi
    s = max(1, int(math.ceil(abs(theta) * norm)))
    h = theta / s
    out = psi
    for _ in range(s):
        term, acc = out, out
        for j in range(1, 60):
            term = (-1j * h / j) * mv(term)
            acc = acc + term
            if float(cp.abs(term).max()) <= tol * float(cp.abs(acc).max()):
                break
        out = acc
    return out


# ---------------------------------------------------------------- fixed Clifford gates


def fixed_apply(gate, psi, adjoint=False):
    cp = cupy()
    if hasattr(gate, "perm"):
        perm = _cache(gate, "perm", lambda: cp.asarray(gate.perm))
        if adjoint:
            out = cp.empty_like(psi)
            out[perm] = psi
            return out
        return psi[perm]
    if hasattr(gate, "sign"):
        sg = _cache(gate, "sign", lambda: cp.asarray(gate.sign.astype(complex)))
        return (cp.conj(sg) if adjoint else sg) * psi
    q = gate.wires[0]
    v = psi.reshape((1 << q, 2, -1))
    out = cp.empty_like(v)
    a, b = v[:, 0, :], v[:, 1, :]
    out[:, 0, :] = (a + b) / math.sqrt(2)
    out[:, 1, :] = (a - b) / math.sqrt(2)
    return out.reshape(-1)
