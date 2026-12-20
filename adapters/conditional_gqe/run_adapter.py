"""Conditional-GQE / GQCO (Minami et al. 2025, arXiv:2501.16986): inference with the authors' pretrained model.

Official code: github.com/shunyaist/generative-quantum-combinatorial-optimization (commit a9508c3f), imported
unchanged; pretrained checkpoint `model.ckpt` from Zenodo record 15858977 (placed in <repo>/model/).
Steps (as in the authors' notebook/Demo.ipynb):
  1. The task Hamiltonian must be diagonal Ising: sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j. It is written as the upper-
     triangular coefficient matrix adj (adj_ii = h_i, adj_ij = J_ij; GQCO's index i = qiskit qubit i = hpcqc wire i,
     see gqco/quantum.py pauli_to_matrix) and normalised by max|adj|, as the model was trained.
  2. The encoder reads the graph of adj; the decoder samples token sequences (gates from the GQCO pool: RX/RY/RZ and
     RZZ at +-pi/3, +-pi/4, +-pi/5, H, CX) at temperature 2.0, in batches of 100 circuits.
  3. Each circuit's energy is computed by GQCO's own `compute_energy` (exact statevector, qiskit); the lowest-energy
     circuit is kept. evaluations = number of sampled circuits = budget_evals (rounded up to a batch).
GQCO circuits start from |0...0>; the exported QASM first undoes the problem's start preparation U0 (U0^2 = 1), so
on the problem's start state it prepares exactly the GQCO state.
"""
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "_common"))
import taskio  # noqa: E402

REPO = os.environ.get("GQCO_REPO", os.path.expanduser("~/.venvs/hpcqc-adapters/vendor/gqco"))


def main(task_path, out_path):
    t0 = time.time()
    task = taskio.load(task_path)
    which = task.get("checkpoint") or "general"
    fname = {"general": "model.ckpt", "finetuned": "model_finetuned.ckpt"}[which]
    ckpt = os.path.join(REPO, "model", fname)
    if not os.path.exists(ckpt):
        raise SystemExit(f"pretrained GQCO model missing: download {fname} from https://zenodo.org/records/15858977 "
                         f"(browser) and place it at {ckpt}")
    n = task["n_qubits"]
    import numpy as np
    import torch
    sys.path.insert(0, REPO)
    os.environ.setdefault("WANDB_MODE", "disabled")
    from gqco.train import MyModel
    from gqco.utils import fix_seed, arange_token
    from gqco.data import data_from_adj
    from gqco.model import TransformerWithMoE
    from qiskit import qasm2, transpile

    adj = np.zeros((n, n))
    for ops, wires, c in taskio.terms_sparse(task):
        if set(ops) - {"Z"} or len(wires) > 2:
            raise SystemExit(f"GQCO needs a diagonal Ising Hamiltonian (Z and ZZ terms); got {ops} on {wires}")
        i, j = (wires[0], wires[0]) if len(wires) == 1 else sorted(wires)
        adj[i, j] += c
    scale = float(np.max(np.abs(adj)))
    with open(os.path.join(REPO, "model", "taskobjects.pkl"), "rb") as f:
        obj = pickle.load(f)
    gqco, args = obj["task"], obj["args"]
    if n > args.num_qubit:
        raise SystemExit(f"GQCO model supports up to {args.num_qubit} qubits; task has {n}")
    dev = taskio.torch_device(task)
    model = MyModel.load_from_checkpoint(ckpt, model=TransformerWithMoE(args), task=gqco, args=args,
                                         map_location=dev).to(dev)
    model.eval()
    fix_seed(int(task["seed"]))
    A = torch.tensor(adj / scale, dtype=torch.float32, device=dev)
    batch = int(task.get("batch") or 100)
    budget = int(task["budget_evals"])
    best = (np.inf, None)
    hist, evals = [], 0
    while evals < budget:
        _, _, record = data_from_adj(A, batch, dev)
        with torch.no_grad(), torch.autocast(dev.type, enabled=dev.type == "cuda"):
            out_tokens, _, _, _ = model.forward(record, temperature=float(task.get("temperature") or 2.0))
        for t in out_tokens.detach().tolist():
            tok = arange_token(t, args)
            e = gqco.compute_energy(list(tok), A.cpu(), -1)
            evals += 1
            if e < best[0]:
                best = (e, list(tok))
        hist.append(best[0] * scale)
    while best[1] and best[1][-1] == 0:
        best[1].pop()
    qc = gqco.get_circuit(best[1], size=n).qc
    body = transpile(qc.decompose(), basis_gates=["rx", "ry", "rz", "cx"], optimization_level=1)
    bits = taskio.start_bits(task)
    prep = [f"h q[{q}];" for q in range(n)] if bits is None else [f"x q[{q}];" for q in bits]
    lines = qasm2.dumps(body).splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith("qreg"))
    qasm = "\n".join(lines[:k + 1] + prep + lines[k + 1:]) + "\n"
    taskio.save(out_path, qasm, best[0] * scale, hist, evals, t0, device=str(dev),
                notes=f"GQCO pretrained model {fname}; {evals} sampled circuits at temperature {task.get('temperature') or 2.0}; best token sequence "
                      f"{best[1]}; energy rescaled by max|adj| = {scale:.6g} (offset not included)")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
