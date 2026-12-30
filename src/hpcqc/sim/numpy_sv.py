"""Exact statevector engine on CPU (numpy) or GPU (CuPy). Works for qubit statevectors and the TSP feasible subspace
alike, because all operators are Generator objects (sim/feasible.py only adds feasible-specific helpers).

Device (sim/device.py): every function moves the start state to the selected device (cpu | gpu | auto by size),
runs there, and returns numpy arrays / floats. Generators dispatch on the array type.

Formulas (conventions.py):
    gate        exp(-i * s * theta * G)
    adjoint     dE/dtheta_l = 2 s Im <lambda_l| G psi_l>,  lambda_l = U_{>l}^dag H psi_L  (one forward, one backward)
    candidates  g_j = 2 Im <H psi | G_j psi>   (one H application, one generator application per candidate)
"""

from __future__ import annotations

import numpy as np

from hpcqc.core import progress
from hpcqc.core.ir import FixedGate, Op
from hpcqc.sim import device as D


def apply_op(op: Op, params, psi, adjoint=False):
    g = op.gen
    if isinstance(g, FixedGate):
        return g.apply_adj(psi) if adjoint else g.apply(psi)
    t = op.theta(params)
    return g.expm(-t if adjoint else t, psi)


def _run(ops, params, psi0):
    psi = D.put(psi0)
    for op in ops:
        psi = apply_op(op, params, psi)
    return psi


def run(ops, params, psi0):
    return D.host(_run(ops, params, psi0))


def states(ops, params, psi0):
    """All intermediate states (psi_0 ... psi_L), on the device of the run (internal use)."""
    out = [D.put(psi0)]
    for op in ops:
        out.append(apply_op(op, params, out[-1]))
    return out


def expval(H, psi) -> float:
    return float(D.xp_of(psi).vdot(psi, H.matvec(psi)).real)


def energy(ops, params, psi0, H) -> float:
    return expval(H, _run(ops, params, psi0))


def _stack_host(xp, vals):
    return D.host(xp.stack(vals)) if xp is not np else np.array(vals, dtype=float)


def energy_grad(ops, params, psi0, H, n_params=None):
    """Energy and gradient by the adjoint method."""
    n_params = len(params) if n_params is None else n_params
    psi = _run(ops, params, psi0)
    xp = D.xp_of(psi)
    lam = H.matvec(psi)
    E = float(xp.vdot(psi, lam).real)
    slots, vals = [], []
    phi = psi
    for op in reversed(ops):
        if op.param is not None and not isinstance(op.gen, FixedGate):
            slots.append(op.param)
            vals.append(2 * op.scale * xp.vdot(lam, op.gen.matvec(phi)).imag)
        phi = apply_op(op, params, phi, adjoint=True)
        lam = apply_op(op, params, lam, adjoint=True)
    grad = np.zeros(n_params)
    if vals:
        np.add.at(grad, slots, _stack_host(xp, vals))
    return E, grad


def cand_grads(psi, H, gens, Hpsi=None):
    """g_j = 2 Im <psi|H G_j|psi> for every candidate generator appended at theta = 0."""
    if not gens:
        return np.zeros(0)
    psi = D.put(psi)
    xp = D.xp_of(psi)
    phi = H.matvec(psi) if Hpsi is None else D.put(Hpsi)
    out, n = [], len(gens)
    for j, g in enumerate(gens):
        out.append(2 * xp.vdot(phi, g.matvec(psi)).imag)
        if j % 32 == 31:
            progress.tick(done=j + 1, total=n)  # live GUI progress (no-op without a live run)
    return _stack_host(xp, out)


def step(gen, theta, psi):
    """exp(-i theta G) applied to one state (the trial state with a new cost layer)."""
    return gen.expm(theta, psi)


def feedback_step(Hp, drivers, betas, dt, psi, H):
    """One FALQON-type layer prod_j exp(-i beta_j dt H_j) exp(-i dt H_p) on psi, then the next feedback signals
    A_j = 2 Im <psi|H_p H_j|psi>. Returns (psi, E = <H>, A) on the host."""
    psi = Hp.expm(dt, D.put(psi))
    for j, G in enumerate(drivers):
        psi = G.expm(betas[j] * dt, psi)
    xp = D.xp_of(psi)
    E = float(xp.vdot(psi, H.matvec(psi)).real)
    Hp_psi = Hp.matvec(psi)
    A = _stack_host(xp, [2 * xp.vdot(Hp_psi, G.matvec(psi)).imag for G in drivers]) if drivers else np.zeros(0)
    return D.host(psi), E, A


def deriv_states(ops, params, psi0, n_params=None):
    """|d_a psi> for each parameter (sum over ops sharing a parameter). O(L^2) applications; small circuits."""
    n_params = len(params) if n_params is None else n_params
    sts = states(ops, params, psi0)
    xp = D.xp_of(sts[-1])
    Dm = xp.zeros((n_params, len(sts[-1])), dtype=complex)
    for l, op in enumerate(ops):
        if op.param is None or isinstance(op.gen, FixedGate):
            continue
        v = -1j * op.scale * op.gen.matvec(sts[l + 1])
        for op2 in ops[l + 1 :]:
            v = apply_op(op2, params, v)
        Dm[op.param] += v
    return Dm, sts[-1]


def fubini_study(ops, params, psi0, n_params=None):
    """G_ab = Re<d_a psi|d_b psi> - <d_a psi|psi><psi|d_b psi>  (spec 8.2). Returns host arrays."""
    Dm, psi = deriv_states(ops, params, psi0, n_params)
    xp = D.xp_of(psi)
    ov = Dm.conj() @ psi
    G = xp.real(Dm.conj() @ Dm.T) - xp.real(xp.outer(ov, ov.conj()))
    return D.host(G), D.host(psi)


def metric_rank(ops, params, psi0, rtol=1e-8, n_params=None):
    if not len(params):
        return 0
    G, _ = fubini_study(ops, params, psi0, n_params)
    w = np.linalg.eigvalsh(G)
    if w.max() <= 0:
        return 0
    return int(np.sum(w > rtol * w.max()))


class TangentCache:
    """Forward-mode tangent vectors d_a psi, reused across steps when a circuit only grows at the end.

    Forward accumulation: for each op in order, psi <- U psi, every stored tangent t_a <- U t_a, and if the op carries
    parameter a, t_a += -i s G psi (derivative of exp(-i s theta G) at its position). When the old ops and the angles
    they use are unchanged (feedback methods; any step that only appends), only the new ops are applied: O(new ops x
    parameters) per step instead of O(L^2) for a recomputation."""

    def __init__(self):
        self.key, self.vals, self.psi, self.T = [], None, None, {}

    @staticmethod
    def _k(op):
        return (id(op.gen), op.param, op.scale)


def metric_rank_cached(cache: TangentCache, ops, params, psi0, n_params, rtol=1e-8):
    keys = [TangentCache._k(op) for op in ops]
    k = len(cache.key)
    used = sorted({op.param for op in ops[:k] if op.param is not None})
    if not (
        k
        and keys[:k] == cache.key
        and cache.vals is not None
        and np.array_equal(np.asarray([params[a] for a in used]), cache.vals)
    ):
        cache.key, cache.psi, cache.T, k = [], D.put(psi0), {}, 0
    psi, T = cache.psi, cache.T
    for op in ops[k:]:
        psi = apply_op(op, params, psi)
        for a in T:
            T[a] = apply_op(op, params, T[a])
        if op.param is not None and not isinstance(op.gen, FixedGate):
            v = -1j * op.scale * op.gen.matvec(psi)
            T[op.param] = T[op.param] + v if op.param in T else v
    cache.key, cache.psi, cache.T = keys, psi, T
    cache.vals = np.asarray([params[a] for a in sorted({op.param for op in ops if op.param is not None})])
    if not T:
        return 0
    xp = D.xp_of(psi)
    Dm = xp.zeros((n_params, len(psi)), dtype=complex)
    for a, v in T.items():
        Dm[a] = v
    ov = Dm.conj() @ psi
    G = D.host(xp.real(Dm.conj() @ Dm.T) - xp.real(xp.outer(ov, ov.conj())))
    w = np.linalg.eigvalsh(G)
    if w.max() <= 0:
        return 0
    return int(np.sum(w > rtol * w.max()))


def pool_metric(psi, gens, full=True):
    """Geo-ADAPT pool metric F_jk = Re<psi|G_j G_k|psi> - <G_j><G_k> (spec 7) on the trial state psi."""
    psi = D.put(psi)
    xp = D.xp_of(psi)
    # the diagonal in blocks of at most 256 MB: with 18 qubits the vectors of all operators together need 3 GB
    k = len(gens) if full else max(1, (1 << 24) // psi.size)
    out = []
    for i in range(0, len(gens), k):
        V = xp.stack([g.matvec(psi) for g in gens[i : i + k]])  # rows G_j psi
        ex = xp.real(V.conj() @ psi)  # <G_j>   (= <psi|G_j psi>)
        if full:
            return D.host(xp.real(V.conj() @ V.T) - xp.outer(ex, ex))
        out.append(D.host(xp.real(xp.einsum("ij,ij->i", V.conj(), V)) - ex**2))
    return np.concatenate(out) if out else np.zeros(0)
