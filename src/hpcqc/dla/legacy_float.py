"""FROZEN copy of the seminar float Lie closure (core/adapt_vqe.py @ v0-seminar), for benchmark D1 only.

Do NOT use this in the harness. It (1) brackets all pairs of basis elements, (2) is recomputed from scratch
every step, (3) works in floating point with a 1e-10 cut (wrong dimensions for generic weights), and (4) on
timeout returns the partial count as if it were the dimension. `hpcqc report d1` compares it with the exact
tracker. The only change: `legacy_dla_dim` also returns whether the timeout was hit, so D1 can flag it.
"""

import time

import pennylane as qml


def _pauli_commutator(a: dict, b: dict) -> dict:
    """Compute [a, b] = ab - ba for two PauliWord -> coeff dicts."""
    res = {}
    for pw1, c1 in a.items():
        for pw2, c2 in b.items():
            # Two PauliWords commute iff they anticommute on an even number of qubits
            shared = set(pw1.keys()) & set(pw2.keys())
            anti = sum(1 for w in shared if pw1[w] != pw2[w])
            if anti % 2 == 0:
                continue
            # Multiply pw1 * pw2
            prod_pw, phase = pw1._mul_with_phase(pw2) if hasattr(pw1, "_mul_with_phase") else _mul_pauli_words(pw1, pw2)
            val = 2.0 * c1 * c2 * phase
            if abs(val) > 1e-12:
                res[prod_pw] = res.get(prod_pw, 0.0) + val
    return {k: v for k, v in res.items() if abs(v) > 1e-12}


def _mul_pauli_words(pw1, pw2):
    """Multiply two PennyLane PauliWords and return (PauliWord, phase)."""
    out = dict(pw1)
    phase = 1.0 + 0.0j
    _mul_table = {
        ("X", "Y"): ("Z", 1j),
        ("Y", "Z"): ("X", 1j),
        ("Z", "X"): ("Y", 1j),
        ("Y", "X"): ("Z", -1j),
        ("Z", "Y"): ("X", -1j),
        ("X", "Z"): ("Y", -1j),
    }
    for w, p2 in pw2.items():
        p1 = out.get(w)
        if p1 is None:
            out[w] = p2
        elif p1 == p2:
            del out[w]
        else:
            p_new, ph = _mul_table[(p1, p2)]
            out[w] = p_new
            phase *= ph
    return qml.pauli.PauliWord(out), phase


def _compute_dla_dim(ops, timeout_s: float = 60.0, verbose: bool = True):
    """Fast sparse-RREF Lie closure to compute dim(DLA) without dense SVD."""
    if not ops:
        return 0
    if verbose:
        print(f"  [dim(DLA)] Computing Lie closure for {len(ops)} operators...", flush=True)
    t_start = time.perf_counter()
    try:
        # Incremental sparse RREF: pivot PauliWord -> normalized dict[PauliWord, complex]
        rref_basis = {}
        # Keep original sparse elements for commutators to avoid RREF fill-in
        closure_ops = []

        def _pw_key(pw):
            return tuple(sorted(pw.items()))

        def try_add(vec: dict) -> bool:
            orig = {k: c for k, c in vec.items() if abs(c) > 1e-10}
            if not orig:
                return False
            v = dict(orig)
            while v:
                pivot = min(v, key=_pw_key)
                if pivot in rref_basis:
                    scale = v[pivot]
                    for pk, pc in rref_basis[pivot].items():
                        nv = v.get(pk, 0.0) - scale * pc
                        if abs(nv) <= 1e-10:
                            v.pop(pk, None)
                        else:
                            v[pk] = nv
                else:
                    inv = 1.0 / v[pivot]
                    rref_basis[pivot] = {pk: pc * inv for pk, pc in v.items()}
                    closure_ops.append(orig)
                    return True
            return False

        for op in ops:
            ps = qml.pauli.pauli_sentence(op)
            try_add(dict(ps))

        idx = 0
        while idx < len(closure_ops):
            if time.perf_counter() - t_start > timeout_s:
                if verbose:
                    print(f"  [dim(DLA)] Timeout ({timeout_s}s) reached at dim={len(closure_ops)}", flush=True)
                return len(closure_ops)
            cur = closure_ops[idx]
            for j in range(idx + 1):
                comm = _pauli_commutator(cur, closure_ops[j])
                if comm:
                    try_add(comm)
            idx += 1

        return len(closure_ops)
    except Exception:
        return None


def legacy_dla_dim(ops, timeout_s: float = 60.0):
    """Returns (reported_dim, timed_out, seconds) using the frozen algorithm on PennyLane operators."""
    t0 = time.perf_counter()
    d = _compute_dla_dim(ops, timeout_s=timeout_s, verbose=False)
    secs = time.perf_counter() - t0
    return d, secs >= timeout_s, secs
