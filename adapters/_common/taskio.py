"""Shared by every adapter (runs inside the adapter's own venv; numpy only).

task.json (written by hpcqc.methods.search.adapter_base):
    n_qubits, terms [[coeff, "X0 Z1 ..."], ...] (wire q = qubit q), offset, start (basis index | "plus"),
    gate_set, budget_evals, seed, E0, device (cpu | gpu | auto; auto = GPU when the adapter's framework sees one)
Basis-index convention: wire q is bit (n-1-q) of the index (wire 0 = most significant bit).
out.json (read back by hpcqc): qasm (OpenQASM 2 in the basis rx ry rz cx cz swap h x s sdg z, WITHOUT the
start-state preparation: hpcqc applies it to the problem's own start state), energy, history, evaluations,
wall_s, notes.
"""
import json
import time


def load(path):
    with open(path) as f:
        return json.load(f)


def wants_gpu(task):
    return task.get("device", "auto") != "cpu"


def torch_device(task):
    import torch
    if task.get("device") == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("device: gpu requested but torch sees no CUDA device")
    return torch.device("cuda" if wants_gpu(task) and torch.cuda.is_available() else "cpu")


def start_bits(task):
    """Wires to flip for a basis-state start, or None for |+>^n."""
    s = task["start"]
    if s == "plus":
        return None
    n = task["n_qubits"]
    return [q for q in range(n) if (int(s) >> (n - 1 - q)) & 1]


def terms_sparse(task):
    """[(paulistring like 'XZ', [wires], coeff)] for qiskit-style sparse lists."""
    out = []
    for c, word in task["terms"]:
        ops, wires = "", []
        for tok in word.split():
            ops += tok[0]
            wires.append(int(tok[1:]))
        out.append((ops, wires, float(c)))
    return out


def save(path, qasm, energy, history, evaluations, t0, notes="", device=None):
    with open(path, "w") as f:
        json.dump({"qasm": qasm, "energy": float(energy), "history": [float(x) for x in history],
                   "evaluations": int(evaluations), "wall_s": round(time.time() - t0, 2), "notes": notes,
                   "device": device}, f)
