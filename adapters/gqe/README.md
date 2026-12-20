# GQE adapter

- Method: generative quantum eigensolver (Nakaji et al. 2024, arXiv:2401.09253).
- Code: NVIDIA CUDA-Q Solvers `cudaq_solvers.gqe`. The package is `cudaq-solvers-cu12[gqe]==0.6.0` (CUDA-Q 0.14);
  the plain `cudaq-solvers` on PyPI is an empty stub.
- Setup: `./setup.sh`. The venv goes to `~/.venvs/hpcqc-adapters/gqe`.
- What runs:
  - the official transformer (GPT-2 type, `small=True`) emits `ngates = 20` operator indices per circuit, with
    `num_samples = 5` circuits per epoch;
  - the loss is the paper's exponential loss with a growing inverse temperature (defaults: β0 = 5, +0.05 per
    epoch, lr 5e-7);
  - `max_iters = budget_evals // num_samples`.
- Pool: exp(−i t P) for P ∈ {X_i, Y_i} ∪ {B_i C_j}, with t ∈ ±{0.0125, 0.025, 0.05, 0.1, 0.2, 0.4}.
- Cost oracle: the exact statevector energy, computed in numpy inside the adapter. Energy offset = Σ|c|, so that
  E + offset ≥ 0 (paper Sec. 3).
- Output: each Pauli rotation as basis change, CNOT ladder, rz(2t) and the undo, in rx/rz/h/cx. It acts on the
  task's start state.

## Machine-specific workarounds (WSL2, RTX 4070 Laptop, driver 597)

1. **MPI.** CUDA-Q needs an MPI library. The Open MPI 5 wheel segfaults at import; the MPICH wheel works.
2. **Segfault at shutdown.** With MPICH, the interpreter still segfaults at shutdown, after all the work is done.
   The adapter therefore ends with `os._exit(0)` once `out.json` is written.
3. **GPU arch check.** The torch wheel pulled in (2.15 + cu132) lists sm_86 and sm_90 but not sm_89, and CUDA-Q's
   check wants an exact arch match. sm_86 kernels run on sm_89 (same major version). The adapter runs a real CUDA
   matmul and then accepts the GPU.
4. **CPU option.** `device: cpu` in the task keeps the transformer on the CPU. Hiding the GPU with
   `CUDA_VISIBLE_DEVICES` is not an option, because it breaks CUDA-Q's import.
