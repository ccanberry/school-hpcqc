"""GQE (Nakaji et al. 2024, arXiv:2401.09253) through NVIDIA CUDA-Q Solvers `cudaq_solvers.gqe` (0.6.0, cu12).

The official implementation trains a GPT-2-style transformer that emits sequences of `ngates` operator indices;
the loss is the paper's exponential (logit-matching) loss with an inverse temperature that grows each epoch.
Operator pool (as in the paper: Pauli rotations with a discrete angle set):
    exp(-i t P) for P in {X_i, Y_i} U {B_i C_j : B, C in {X, Y, Z}, i < j} and t in ANGLES (both signs).
Cost oracle: exact statevector energy <psi|H|psi> computed here with numpy (the algorithm only needs energies;
CUDA-Q kernels would give the same numbers). Start state as given by the task.
Budget: max_iters = budget_evals // num_samples (every epoch evaluates num_samples circuits).
The process ends with os._exit(0) after writing out.json: CUDA-Q's MPI plugin segfaults at interpreter shutdown on
this machine (MPICH wheel), after all work is done.
"""
import itertools
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "_common"))
import taskio  # noqa: E402

ANGLES = [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]


def build_pool(n):
    words = [((o,), (q,)) for q in range(n) for o in "XY"]
    words += [((a, b), (i, j)) for i, j in itertools.combinations(range(n), 2) for a in "XYZ" for b in "XYZ"]
    return [(w, s * t) for w in words for t in ANGLES for s in (1, -1)]


def main(task_path, out_path):
    t0 = time.time()
    task = taskio.load(task_path)
    # the GPU stays visible: CUDA-Q's default target probes it at import (hiding it breaks the import);
    # the transformer then trains on the GPU through Lightning Fabric (accelerator "auto").
    import numpy as np
    import torch
    import cudaq_solvers as solvers
    from cudaq_solvers.gqe_algorithm import cuda_utils
    if task.get("device", "gpu") == "cpu":
        torch.cuda.is_available = lambda: False        # transformer on CPU; CUDA-Q itself still sees the GPU
    elif torch.cuda.is_available() and not cuda_utils.pytorch_cuda_execution_available():
        # CUDA-Q requires the exact arch (e.g. sm_89) in torch's arch list; sm_86 kernels run on sm_89 (same major
        # version). Verify with a real kernel, then accept.
        (torch.ones(8, device="cuda") @ torch.ones(8, device="cuda")).item()
        cuda_utils._pytorch_cuda_support_cache = (True, "")
    n = task["n_qubits"]
    d = 2 ** n
    seed = int(task["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    idx = np.arange(d)

    def bit(q):
        return 1 << (n - 1 - q)                         # wire q = bit n-1-q (hpcqc convention)

    def masks(ops, wires):
        x = z = 0
        for o, q in zip(ops, wires):
            if o in "XY":
                x |= bit(q)
            if o in "YZ":
                z |= bit(q)
        ny = sum(1 for o in ops if o == "Y")
        return x, z, ny

    def apply_pauli(x, z, ny, psi):
        sign = 1 - 2 * (np.array([bin(v).count("1") for v in (idx & z)]) % 2)
        # P|b> = i^ny (-1)^{|b & z|} |b ^ x>  ->  (P psi)[b ^ x] = i^ny (-1)^{|b&z|} psi[b]
        out = np.empty_like(psi)
        out[idx ^ x] = (1j ** ny) * sign * psi
        return out

    cache = {}

    def pauli(ops, wires):
        key = (ops, wires)
        if key not in cache:
            cache[key] = masks(ops, wires)
        return cache[key]

    Hterms = [(c, pauli(tuple(ops), tuple(w))) for ops, w, c in taskio.terms_sparse(task)]
    psi0 = np.zeros(d, dtype=complex)
    bits = taskio.start_bits(task)
    if bits is None:
        psi0[:] = 1 / np.sqrt(d)
    else:
        psi0[sum(bit(q) for q in bits)] = 1.0
    calls = {"n": 0}

    def energy_of(seq):
        psi = psi0.copy()
        for (ops, wires), t in seq:
            Pp = apply_pauli(*pauli(ops, wires), psi)
            psi = np.cos(t) * psi - 1j * np.sin(t) * Pp
        e = 0.0
        for c, m in Hterms:
            e += c * np.vdot(psi, apply_pauli(*m, psi)).real
        return float(e)

    def cost(seq, **_kw):                              # gqe passes qpu_id=... (multi-QPU dispatch)
        calls["n"] += 1
        return energy_of(seq)

    pool = build_pool(n)
    ns = int(task.get("num_samples") or 5)
    iters = max(1, int(task["budget_evals"]) // ns)
    offset = float(sum(abs(c) for c, _ in Hterms))     # E + offset >= 0 (paper Sec. 3: offset for stability)
    E, ids = solvers.gqe(cost, pool, max_iters=iters, ngates=int(task.get("ngates") or 20), num_samples=ns,
                         seed=seed, energy_offset=offset, small=True, verbose=False)
    seq = [pool[j] for j in ids]
    E_check = energy_of(seq)
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{n}];"]
    for (ops, wires), t in seq:                        # exp(-i t P): basis change, CNOT ladder, rz(2t), undo
        pre, post = [], []
        for o, q in zip(ops, wires):
            if o == "X":
                pre.append(f"h q[{q}];")
                post.append(f"h q[{q}];")
            elif o == "Y":
                pre.append(f"rx({np.pi / 2!r}) q[{q}];")
                post.append(f"rx({-np.pi / 2!r}) q[{q}];")
        ladder = [f"cx q[{wires[k]}],q[{wires[k + 1]}];" for k in range(len(wires) - 1)]
        lines += pre + ladder + [f"rz({2 * t!r}) q[{wires[-1]}];"] + ladder[::-1] + post
    taskio.save(out_path, "\n".join(lines) + "\n", E_check, [], calls["n"], t0,
                device="cuda" if torch.cuda.is_available() else "cpu",
                notes=f"gqe reported min energy {E:.8f}; pool {len(pool)}, iters {iters}, "
                      f"num_samples {ns}, sequence {[(''.join(o) + ''.join(map(str, w)), t) for (o, w), t in seq]}")
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
