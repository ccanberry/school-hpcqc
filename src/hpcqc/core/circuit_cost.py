"""Circuit cost of a built ansatz (spec 8.4, simplified): CNOT count per step.

Rule (uncompiled upper bound, the same for every method so the comparison is fair):
- every generator is written as a sum of Pauli strings P (weight w = number of non-identity wires);
- exp(-i theta P) costs 2 (w - 1) CNOTs (the standard CNOT-ladder "Pauli gadget"); w <= 1 costs 0;
- a sum of strings is charged string by string (one first-order Trotter step; commuting strings are not merged);
- fixed CNOT / CZ gates count 1; single-qubit gates 0.
Pauli strings come from the generator itself: PauliSum terms; a Diagonal via its Walsh-Hadamard transform (the Z
strings of H_C); Antisym / SparseHermitian / PermInvolution on qubits via the transform of each off-diagonal band
i -> i ^ x.
Feasible-subspace TSP generators (permutations on tours) have no qubit circuit here: the count is None.
Compiled circuits (shared ladders, QEB/CEO efficient circuits, routing) are cheaper; use this as a relative measure.
"""

from __future__ import annotations

import numpy as np

_CACHE: dict = {}


def _wht(v):
    """Walsh-Hadamard transform (unnormalised) of a length-2^n vector."""
    a = np.array(v, dtype=float).copy()
    h = 1
    n = len(a)
    while h < n:
        a = a.reshape(-1, 2 * h)
        x, y = a[:, :h].copy(), a[:, h:].copy()
        a[:, :h], a[:, h:] = x + y, x - y
        a = a.reshape(n)
        h *= 2
    return a


def _popcount(x):
    return bin(int(x)).count("1")


def _gadget(weights):
    return int(sum(2 * (w - 1) for w in weights if w >= 2))


def generator_cnots(g, tol=1e-10):
    """CNOTs of exp(-i theta g) by the rule above, or None if g has no qubit form."""
    key = id(g)
    if key in _CACHE:
        return _CACHE[key][1]
    kind = getattr(g, "kind", None) or getattr(g, "name", "")
    val = None
    if kind in ("cx", "cnot", "cz"):
        val = 1
    elif kind in ("x", "h", "s", "rz", "rx", "ry", "z", "y"):
        val = 0
    elif kind == "pauli":
        val = _gadget(_popcount(x | z) for _, x, z in g.terms)
    elif kind == "diag" and g.n:
        c = _wht(g.diag) / g.d
        idx = np.nonzero(np.abs(c) > tol)[0]
        val = _gadget(_popcount(i) for i in idx if i)
    elif kind in ("antisym", "sparse", "perm") and g.n:
        if kind == "perm":  # an exchange of basis states (Hamming Weight Operators, one-hot swaps)
            rows = np.arange(g.d) if g.mask is None else np.flatnonzero(g.mask)
            cols, vals = g.perm[rows], np.ones(len(rows))
        else:
            M = (g.A if kind == "antisym" else g.H).tocoo()
            rows, cols, vals = M.row, M.col, M.data
        xs = np.unique(rows ^ cols)
        weights = []
        for x in xs:
            sel = (rows ^ cols) == x
            band = np.zeros(g.d)  # entries M[i, i ^ x]
            np.add.at(band, rows[sel], vals[sel])
            c = _wht(band)  # its Z strings (up to signs from the X part)
            for zmask in np.nonzero(np.abs(c) > tol * max(1.0, np.abs(c).max()))[0]:
                weights.append(_popcount(int(x) | int(zmask)))
        val = _gadget(weights)
    _CACHE[key] = (g, val)  # keep g alive so id() stays unique
    return val


def circuit_cnots(ops):
    """Total CNOTs of a list of engine ops (each op: .gen or (gen, ...) tuple). None if any op has no qubit form."""
    tot = 0
    for op in ops:
        g = getattr(op, "gen", None) or (op[0] if isinstance(op, (tuple, list)) else op)
        c = generator_cnots(g)
        if c is None:
            return None
        tot += c
    return tot
