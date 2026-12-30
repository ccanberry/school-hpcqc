"""PennyLane computes circuits that hpcqc has written down. Nothing from hpcqc is imported.
python pennylane_side.py OUT.json CIRCUIT.json [CIRCUIT.json ...]     (written and called by `hpcqc replay`)"""

import itertools
import json
import os
import sys
import time

import numpy as np
import pennylane as qml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problems import bits_of, costs  # noqa: E402

ONE = {"h": qml.Hadamard, "x": qml.PauliX, "s": qml.S, "z": qml.PauliZ, "cx": qml.CNOT, "cz": qml.CZ}
ROT = {"rx": qml.RX, "ry": qml.RY, "rz": qml.RZ}
PAULI = {"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}


def apply(g):
    if g[0] in ROT:
        return ROT[g[0]](g[2], wires=g[1])
    if g[0] == "sdg":
        return qml.adjoint(qml.S)(wires=g[1])
    return ONE[g[0]](wires=g[1])


def pauli_matrix(terms, n):
    """sparse matrix of a sum of Pauli strings (PennyLane's default work buffer of 1 GB makes this 100 times slower)"""
    A = qml.dot([c for c, _, _ in terms], [qml.prod(*(PAULI[a](w) for a, w in zip(s, ws))) if ws else qml.Identity(0)
                                           for _, s, ws in terms])  # fmt: skip
    return qml.pauli.pauli_sentence(A).to_mat(wire_order=range(n), format="csr", buffer_size=1 << 24)


def swaps(pairs, n):
    return qml.prod(*(qml.SWAP(wires=p) for p in pairs))


def evolve(v, gates, n):
    """state after the gates; sums that are no circuit of a few gates are applied as an exact exponential"""

    def run(ops, v):
        dev = qml.device("default.qubit" if n <= 14 else "lightning.qubit", wires=n)
        tape = qml.tape.QuantumScript([qml.StatePrep(v, wires=range(n)), *ops], [qml.state()])
        return np.asarray(qml.execute([tape], dev, diff_method=None)[0])

    ops = []
    for g in gates:
        if g[0] in ONE or g[0] in ROT or g[0] == "sdg":
            ops.append(apply(g))
            continue
        v, ops = (run(ops, v) if ops else v), []
        if g[0] == "pauli_sum":
            A = pauli_matrix(g[3], n)
        else:
            A = sum(swaps(p, n).sparse_matrix(wire_order=range(n)) for p in g[3])
        from scipy.sparse.linalg import expm_multiply

        v = expm_multiply(-1j * g[2] * A, v)
    return run(ops, v) if ops else v


def noisy(d, v0, n):
    """the same gate list with the same errors, as an exact density matrix (default.mixed)"""
    P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]

    def kraus(p, k):
        out = []
        for s in itertools.product(range(4), repeat=k):
            m = P[s[0]] if k == 1 else np.kron(P[s[0]], P[s[1]])
            out.append(np.sqrt(p / (4**k - 1) if any(s) else 1 - p) * m)
        return out

    z, ops = d["noise"], [qml.StatePrep(v0, wires=range(n))]
    K1, K2 = kraus(z["p1"], 1), kraus(z["p2"], 2)
    for g in d["gates"]:
        ops.append(apply(g))
        if g[0] in ("cx", "cz"):
            ops.append(qml.QubitChannel(K2, wires=g[1]))
        elif g[0] in ("h", "x", "rx", "ry"):
            ops.append(qml.QubitChannel(K1, wires=g[1]))
    tape = qml.tape.QuantumScript(ops, [qml.probs(wires=range(n))])
    p = np.asarray(qml.execute([tape], qml.device("default.mixed", wires=n), diff_method=None)[0]).reshape([2] * n)
    for q in range(n):  # wrong readings
        p = (1 - z["readout"]) * p + z["readout"] * np.flip(p, q)
    return p.ravel()


def energy(v, d, n):
    P = d["problem"]
    if P["type"] == "pauli":
        A = pauli_matrix(P["terms"], n)
        return float(np.vdot(v, A @ v).real) + P["const"], None
    p = np.abs(v) ** 2
    i = np.flatnonzero(p > 1e-14)
    E, best = costs(P, bits_of(i, n))
    return float(p[i] @ E), float(p[i][best].sum())


def slopes(v, d, n):
    s = d.get("slopes")
    if not s:
        return None
    P, v = d["problem"], evolve(v, s["trial"], n)
    out = []
    if s["ops"] and "terms" in s["ops"][0]:
        if P["type"] == "pauli":
            Hv = pauli_matrix(P["terms"], n) @ v
        else:
            Hv = costs(P, bits_of(np.arange(1 << n), n))[0] * v
        for o in s["ops"]:
            out.append(2 * np.vdot(Hv, pauli_matrix(o["terms"], n) @ v).imag)
    else:
        for o in s["ops"]:
            out.append(energy(evolve(v, o["plus"], n), d, n)[0] - energy(evolve(v, o["minus"], n), d, n)[0])
    return [float(x) for x in out]


def one(f):
    t, d = time.time(), json.load(open(f))
    n, z = d["n"], np.load(f[: -len(".json")] + ".npz")
    v0, same = np.zeros(1 << n, complex), None
    v0[z["start_index"]] = z["start"]
    v = evolve(v0, d["gates"], n)
    E, best = energy(v, d, n)
    if "final" in z:
        ours = np.zeros(1 << n, complex)
        ours[z["final_index"]] = z["final"]
        same = float(abs(np.vdot(ours, v)) ** 2)
    out = {"id": d["id"], "E": E, "p_best": best, "same_state": same, "slopes": slopes(v, d, n)}
    if d.get("noise") and n <= 9 and all(g[0] in ONE or g[0] in ROT or g[0] == "sdg" for g in d["gates"]):
        p = noisy(d, v0, n)
        c, b = costs(d["problem"], bits_of(np.arange(1 << n), n))
        out["noise"] = {"E": float(p @ c), "p_best": float(p[b].sum())}
    return {**out, "seconds": round(time.time() - t, 2)}


if __name__ == "__main__":
    out = []
    for f in sys.argv[2:]:
        try:
            out.append(one(f))
        except Exception as e:  # noqa: BLE001 - one broken circuit must not lose the others
            out.append({"id": json.load(open(f))["id"], "error": f"{type(e).__name__}: {e}"})
        json.dump({"program": f"PennyLane {qml.__version__}", "runs": out}, open(sys.argv[1], "w"))
