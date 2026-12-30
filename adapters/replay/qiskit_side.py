"""Qiskit computes circuits that hpcqc has written down. Nothing from hpcqc is imported.
python qiskit_side.py OUT.json CIRCUIT.json [CIRCUIT.json ...]        (written and called by `hpcqc replay`)"""

import gc
import json
import os
import sys
import time

import numpy as np
import qiskit
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector
from scipy.linalg import expm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from problems import bits_of, costs  # noqa: E402

GATES = {"h", "x", "s", "sdg", "z", "rx", "ry", "rz", "cx", "cz"}


def flip(v, n):
    """Qiskit counts wires from the other end of the index: turn the order of the bits around (its own inverse)."""
    return v.reshape([2] * n).transpose(range(n - 1, -1, -1)).ravel()


def pauli_sum(terms, n):
    return SparsePauliOp.from_sparse_list([(s, w, c) for c, s, w in terms], num_qubits=n)


def swapped(i, pairs):
    """the basis states i after a product of swaps"""
    for a, b in pairs:
        d = (i >> a ^ i >> b) & 1
        i = i ^ (d << a | d << b)
    return i


def swap_sum(v, angle, products, n, small=5000):
    """exp(-i angle S) v for a sum S of products of swaps, exact. S only moves basis states around, so nothing
    changes outside the states that the swaps can reach from those in v. If these are few, their small matrix is
    enough: 120 tours with 6 cities, instead of a matrix with 670 million entries. small: the most states for this way
    (0: always the full matrix)."""
    here = np.flatnonzero(np.abs(v) > 1e-12)
    if small and len(here) <= small and np.linalg.norm(v) ** 2 - np.linalg.norm(v[here]) ** 2 < 1e-12:
        while len(here) <= small:
            more = np.unique(np.concatenate([here, *(swapped(here, p) for p in products)]))
            if len(more) == len(here):
                S = np.zeros((len(here), len(here)))
                for p in products:
                    np.add.at(S, (np.searchsorted(here, swapped(here, p)), np.arange(len(here))), 1)
                v = v.copy()
                v[here] = expm(-1j * angle * S) @ v[here]
                return v
            here = more
    i, S = np.arange(1 << n), 0
    for p in products:
        S = S + coo_matrix((np.ones(1 << n), (swapped(i, p), i))).tocsr()
    return expm_multiply(-1j * angle * S, v)


def evolve(v, gates, n):
    """state after the gates; sums that are no circuit of a few gates are applied as an exact exponential"""
    qc = QuantumCircuit(n)

    def flush(v):
        nonlocal qc
        if qc.size():
            if n <= 14:
                v = Statevector(v).evolve(qc).data
            else:
                from qiskit_aer import AerSimulator

                full = QuantumCircuit(n)
                full.set_statevector(v)
                full.compose(qc, inplace=True)
                full.save_statevector()
                v = np.asarray(AerSimulator(method="statevector").run(full, shots=1).result().get_statevector())
                del full  # the circuit holds the state (1 GB with 26 qubits) and references itself, so Python keeps it
                gc.collect()  # until its next cleaning: a circuit with six layers had filled the memory with 17 GB
            qc = QuantumCircuit(n)
        return v

    for g in gates:
        if g[0] in GATES:
            getattr(qc, g[0])(*([g[2]] if g[2] is not None else []), *g[1])
            continue
        v = flush(v)
        if g[0] == "pauli_sum":
            v = expm_multiply(-1j * g[2] * pauli_sum(g[3], n).to_matrix(sparse=True), v)
        else:  # a sum of products of swaps
            v = swap_sum(v, g[2], g[3], n)
    return flush(v)


def noisy(d, v0, n):
    """the same gate list with the same errors, as an exact density matrix (Qiskit Aer)"""
    from qiskit.quantum_info import DensityMatrix
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, depolarizing_error

    qc = QuantumCircuit(n)
    qc.set_density_matrix(DensityMatrix(Statevector(v0)))
    for g, w, a in d["gates"]:
        getattr(qc, g)(*([a] if a is not None else []), *w)
    qc.save_probabilities()
    z, nm = d["noise"], NoiseModel()
    # our p = chance of a wrong Pauli; depolarizing_error(q, k) mixes with the fully random state: q = p 4^k / (4^k - 1)
    nm.add_all_qubit_quantum_error(depolarizing_error(z["p2"] * 16 / 15, 2), ["cx", "cz"])
    nm.add_all_qubit_quantum_error(depolarizing_error(z["p1"] * 4 / 3, 1), ["h", "x", "rx", "ry"])
    r = AerSimulator(method="density_matrix", noise_model=nm).run(qc, shots=1).result()
    p = np.asarray(r.data()["probabilities"]).reshape([2] * n)
    for q in range(n):  # wrong readings
        p = (1 - z["readout"]) * p + z["readout"] * np.flip(p, q)
    return p.ravel()


def energy(v, d, n):
    """(energy, chance of a best answer) of a state"""
    P = d["problem"]
    if P["type"] == "pauli":
        return Statevector(v).expectation_value(pauli_sum(P["terms"], n)).real + P["const"], None
    p = np.abs(v) ** 2
    i = np.flatnonzero(p > 1e-14)
    E, best = costs(P, bits_of(i, n)[:, ::-1])  # wire q is bit q here
    return float(p[i] @ E), float(p[i][best].sum())


def slopes(v, d, n):
    s = d.get("slopes")
    if not s:
        return None
    P, v = d["problem"], evolve(v, s["trial"], n)
    out = []
    if s["ops"] and "terms" in s["ops"][0]:  # slope = 2 Im <v| H A |v>
        if P["type"] == "pauli":
            Hv = pauli_sum(P["terms"], n).to_matrix(sparse=True) @ v
        else:
            Hv = costs(P, bits_of(np.arange(1 << n), n)[:, ::-1])[0] * v
        for o in s["ops"]:
            out.append(2 * np.vdot(Hv, pauli_sum(o["terms"], n).to_matrix(sparse=True) @ v).imag)
    else:  # operators whose square is 1: the difference of two energies, as a real machine would measure it
        for o in s["ops"]:
            out.append(energy(evolve(v, o["plus"], n), d, n)[0] - energy(evolve(v, o["minus"], n), d, n)[0])
    return [float(x) for x in out]


def one(f):
    t, d = time.time(), json.load(open(f))
    n, z = d["n"], np.load(f[: -len(".json")] + ".npz")
    v0, ours = np.zeros(1 << n, complex), None
    v0[z["start_index"]] = z["start"]
    v = evolve(flip(v0, n), d["gates"], n)
    E, best = energy(v, d, n)
    if "final" in z:
        ours = np.zeros(1 << n, complex)
        ours[z["final_index"]] = z["final"]
        ours = float(abs(np.vdot(flip(ours, n), v)) ** 2)
    out = {"id": d["id"], "E": E, "p_best": best, "same_state": ours, "slopes": slopes(v, d, n)}
    if d.get("noise") and n <= 10 and all(g[0] in GATES for g in d["gates"]):
        p = noisy(d, flip(v0, n), n)
        c, b = costs(d["problem"], bits_of(np.arange(1 << n), n)[:, ::-1])
        out["noise"] = {"E": float(p @ c), "p_best": float(p[b].sum())}
    return {**out, "seconds": round(time.time() - t, 2)}


if __name__ == "__main__":
    out = []
    for f in sys.argv[2:]:
        try:
            out.append(one(f))
        except Exception as e:  # noqa: BLE001 - one broken circuit must not lose the others
            out.append({"id": json.load(open(f))["id"], "error": f"{type(e).__name__}: {e}"})
        json.dump({"program": f"Qiskit {qiskit.__version__}", "runs": out}, open(sys.argv[1], "w"))
