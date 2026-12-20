"""Feasible-subspace simulator (spec 4.2). The numpy engine works unchanged on length-F vectors because the
TSP generators are Diagonal (H_C), PermInvolution (S_uv, T_ij, G_uv,ij: exp = cos - i sin psi[perm]) and
SparseHermitian (H_M, eigendecomposition up to 6 cities, expm_multiply beyond). This module adds the qubit
embedding used by test T2."""

from __future__ import annotations

import numpy as np

from hpcqc.sim.numpy_sv import cand_grads, energy, energy_grad, run  # noqa: F401


def embed_state(psi_f, emb, n_qubits):
    out = np.zeros(1 << n_qubits, dtype=complex)
    out[emb] = psi_f
    return out


def qubit_perm(gen_f, emb, n_qubits, S=None):
    """Lift a feasible permutation involution to the qubit space (identity outside the feasible states).
    Only used for validation (T2); the real qubit swap is a product of SWAP gates."""
    from hpcqc.core.generators import PermInvolution

    d = 1 << n_qubits
    perm = np.arange(d)
    mask = np.zeros(d, dtype=bool)
    sel = np.arange(len(emb)) if gen_f.mask is None else np.flatnonzero(gen_f.mask)
    perm[emb[sel]] = emb[gen_f.perm[sel]]
    mask[emb[sel]] = True
    return PermInvolution(gen_f.name + "_q", perm, mask)
