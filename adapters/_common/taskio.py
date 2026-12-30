"""Shared by every adapter (runs inside the adapter's own venv; numpy only).

task.json (written by hpcqc.methods.search.adapter_base):
    n_qubits, terms [[coeff, "X0 Z1 ..."], ...] (wire q = qubit q), offset, start (basis index | "plus"),
    gate_set, budget_evals, seed, E0, device (cpu | gpu | auto; auto = GPU when the adapter's framework sees one)
Basis-index convention: wire q is bit (n-1-q) of the index (wire 0 = most significant bit).
units (optional): the search in measured values, 1 per energy and 2 per slope, as hpcqc counts every other method. `slopes: measured` in the task
(DQAS, QuantumNAS) means that budget_evals is meant in these units; `free` is the count of the authors' programs, energy and all slopes together = 1.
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
    if not (wants_gpu(task) and torch.cuda.is_available()):
        return torch.device("cpu")
    if task.get("device") == "gpu":
        return torch.device("cuda")
    # auto: fall back to the CPU when the GPU is visible but cannot open a context (seen under WSL with ~10 other
    # CUDA processes: CUDA_ERROR_OUT_OF_MEMORY from cuDevicePrimaryCtxRetain)
    try:
        torch.zeros(1, device="cuda")
        return torch.device("cuda")
    except RuntimeError as e:
        print(f"[taskio] device auto: CUDA unusable ({type(e).__name__}); using the CPU", flush=True)
        return torch.device("cpu")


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


def save(path, qasm, energy, history, evaluations, t0, notes="", device=None, units=None):
    with open(path, "w") as f:
        json.dump({"qasm": qasm, "energy": float(energy), "history": [float(x) for x in history],
                   "evaluations": int(evaluations), "wall_s": round(time.time() - t0, 2), "notes": notes,
                   "device": device, "units": None if units is None else int(units)}, f)
