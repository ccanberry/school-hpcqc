"""Gate-level simulation with random gate errors (opt-in; the standard simulation of the harness stays exact and
noiseless).

Noise model (depolarising errors plus readout errors):
    p2       chance that a CNOT or CZ is followed by an error: one of the 15 two-qubit Pauli errors, equally likely
    p1       the same for h, x, rx, ry: one of X, Y, Z. rz, s, sdg and z are free (a change of phase reference)
    readout  chance that a measured qubit is read wrongly (applied to the final distribution, not sampled)
Not modelled: errors while qubits wait, limited connections (routing), calibration drift, errors of the start state.

Method: many runs of the same circuit with sampled errors (quantum trajectories). The run without any error has the
known weight q0 and is simulated once; only runs with at least one error are sampled, so the mean has no bias and less
scatter: result = q0 * clean + (1 - q0) * mean over the sampled runs.
Two engines with the same interface: `run_dense` (all 2^n amplitudes) and `run_sparse` (only basis states that occur:
tour circuits on registers of 17 to 60 qubits). Wire q is bit n-1-q of the index, as everywhere in the harness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

FREE = {"rz", "s", "sdg", "z"}
PHASE = {"z": np.pi, "s": np.pi / 2, "sdg": -np.pi / 2}
R2 = 2**-0.5


@dataclass(frozen=True)
class Noise:
    p2: float = 1e-3
    p1: float = 1e-4
    readout: float = 1e-2

    def __post_init__(self):
        for k in ("p2", "p1", "readout"):
            v = getattr(self, k)
            if not 0 <= v <= 1:
                raise ValueError(f"noise {k} must be between 0 and 1, got {v}")


def rates(gates, noise):
    """error chance of every gate"""
    return np.array([noise.p2 if g[0] in ("cx", "cz") else 0.0 if g[0] in FREE else noise.p1 for g in gates], float)


def sample_errors(gates, noise, B, rng):
    """(q0, {gate number: [(run, wire, 'X'|'Y'|'Z'), ...]}) for B runs with at least one error each"""
    p = rates(gates, noise)
    stay = np.concatenate([[1.0], np.cumprod(1 - p)])
    q0, first = float(stay[-1]), stay[:-1] * p
    errs: dict[int, list] = {}
    if q0 >= 1 or B < 1:
        return q0, errs
    cum = np.cumsum(first)
    for b in range(B):
        k0 = min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), len(p) - 1)
        for k in [k0, *(k0 + 1 + np.flatnonzero(rng.random(len(p) - k0 - 1) < p[k0 + 1 :])).tolist()]:
            w = gates[k][1]
            e = int(rng.integers(1, 4 ** len(w)))
            for q in w:
                if e % 4:
                    errs.setdefault(k, []).append((b, q, "XYZ"[e % 4 - 1]))
                e //= 4
    return q0, errs


def _rot(name, a):
    """2 x 2 matrix of a gate that mixes |0> and |1>"""
    if name == "h":
        return R2, R2, R2, -R2
    c, s = math.cos(a / 2), math.sin(a / 2)
    return (c, -1j * s, -1j * s, c) if name == "rx" else (c, -s, s, c)


def run_dense(gates, n, psi0, errs=None, B=1):
    """-> final states, array (B, 2^n)"""
    v = np.repeat(np.asarray(psi0, complex).reshape(1, -1), B, 0)
    errs = errs or {}

    def half(q, arr=None):
        x = (v if arr is None else arr).reshape(-1, 2, 1 << (n - 1 - q))
        return x[:, 0], x[:, 1]

    for k, (name, w, a) in enumerate(gates):
        if name in ("cx", "cz"):
            c, t = w
            lo, hi = min(c, t), max(c, t)
            x = v.reshape(-1, 2, 1 << (hi - lo - 1), 2, 1 << (n - 1 - hi))
            if name == "cz":
                x[:, 1, :, 1] *= -1
            else:
                i, j = (x[:, 1, :, 0], x[:, 1, :, 1]) if c < t else (x[:, 0, :, 1], x[:, 1, :, 1])
                tmp = i.copy()
                i[...] = j
                j[...] = tmp
        elif name == "rz" or name in PHASE:
            half(w[0])[1][...] *= np.exp(1j * (a if name == "rz" else PHASE[name]))  # up to a global phase
        elif name == "x":
            i, j = half(w[0])
            tmp = i.copy()
            i[...] = j
            j[...] = tmp
        else:
            m = _rot(name, a)
            i, j = half(w[0])
            y0, y1 = m[0] * i + m[1] * j, m[2] * i + m[3] * j
            i[...], j[...] = y0, y1
        for b, q, P in errs.get(k, ()):
            i, j = half(q, v[b])
            if P != "Z":
                tmp = i.copy()
                i[...] = j
                j[...] = tmp
            if P != "X":  # Y = X and Z up to a phase
                j *= -1
    return v


class TooManyStates(ValueError):
    """errors have spread the state over more basis states than allowed (memory guard of run_sparse)"""


def run_sparse(gates, n, idx0, amp0, errs=None, B=1, tol=1e-12, max_states=None):
    """Only the basis states that occur. -> (run number, index, amplitude) arrays; n <= 62 - log2(B)"""
    if n + max(1, math.ceil(math.log2(max(B, 2)))) > 62:
        raise ValueError("too many qubits for 64-bit indices")
    errs = errs or {}
    idx0 = np.asarray(idx0, np.int64)
    idx = (np.arange(B, dtype=np.int64)[:, None] << n | idx0[None]).ravel()
    amp = np.tile(np.asarray(amp0, complex), B)
    for k, (name, w, a) in enumerate(gates):
        s = n - 1 - w[0]
        if name == "cx":
            idx ^= (idx >> s & 1) << (n - 1 - w[1])
        elif name == "cz":
            amp = np.where((idx >> s & idx >> (n - 1 - w[1]) & 1) == 1, -amp, amp)
        elif name == "rz" or name in PHASE:
            amp = np.where(idx >> s & 1, amp * np.exp(1j * (a if name == "rz" else PHASE[name])), amp)
        elif name == "x":
            idx ^= np.int64(1) << s
        else:
            m, one = _rot(name, a), (idx >> s & 1) == 1
            lo = idx & ~(np.int64(1) << s)  # pair of |0> and |1> of this qubit
            u, inv = np.unique(lo, return_inverse=True)
            x = np.zeros((2, len(u)), complex)
            x[one.astype(int), inv] = amp
            y = np.concatenate([m[0] * x[0] + m[1] * x[1], m[2] * x[0] + m[3] * x[1]])
            idx = np.concatenate([u, u | np.int64(1) << s])
            keep = np.abs(y) > tol
            idx, amp = idx[keep], y[keep]
            if max_states and len(idx) > max_states:
                raise TooManyStates(f"more than {max_states} basis states at once")
        for b, q, P in errs.get(k, ()):
            me, bit = np.flatnonzero(idx >> n == b), n - 1 - q
            if P != "X":
                amp[me] = np.where(idx[me] >> bit & 1, -amp[me], amp[me])
            if P != "Z":
                idx[me] ^= np.int64(1) << bit
    return idx >> n, idx & ((np.int64(1) << n) - 1), amp


def flip_readout(prob, r):
    """distribution over all 2^n results after every bit is read wrongly with chance r"""
    p = np.asarray(prob, float).copy()
    if r <= 0:
        return p
    h = 1
    while h < len(p):
        x = p.reshape(-1, 2, h)
        a, b = x[:, 0].copy(), x[:, 1].copy()
        x[:, 0], x[:, 1] = (1 - r) * a + r * b, (1 - r) * b + r * a
        h *= 2
    return p


def read_as(idx, w, targets, n, r):
    """chance that results with indices idx (weights w) are read as each of `targets` (sparse form of flip_readout)"""
    idx, w, targets = np.asarray(idx, np.int64), np.asarray(w, float), np.asarray(targets, np.int64)
    if r <= 0:
        o = np.argsort(idx)
        u, st = np.unique(idx[o], return_index=True)
        s = np.add.reduceat(w[o], st) if len(u) else w
        k = np.minimum(np.searchsorted(u, targets), len(u) - 1)
        return np.where(u[k] == targets, s[k], 0.0)
    table = r ** np.arange(n + 1) * (1 - r) ** (n - np.arange(n + 1))
    out = np.zeros(len(targets))
    for a in range(0, len(idx), 4096):
        out += w[a : a + 4096] @ table[np.bitwise_count(idx[a : a + 4096, None] ^ targets[None])]
    return out
