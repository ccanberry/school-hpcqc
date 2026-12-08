# Conditional-GQE (GQCO) adapter

- Method: generative quantum combinatorial optimisation with a conditional generative quantum eigensolver.
  Minami et al. 2025, arXiv:2501.16986. An encoder–decoder transformer reads the problem graph and generates
  circuits for that instance.
- Code: github.com/shunyaist/generative-quantum-combinatorial-optimization at commit
  `a9508c3f38d72ee8de50bc1f64bdee639e160adc` (MIT licence). It is imported unchanged: `gqco.train.MyModel`,
  `gqco.model.TransformerWithMoE`, `gqco.data.data_from_adj`, `gqco.utils.arange_token`, and
  `GQCO.compute_energy` / `get_circuit` from `model/taskobjects.pkl`.
- Pretrained model: `model.ckpt` from Zenodo record 15858977 (https://zenodo.org/records/15858977).
  - Download it in a browser and place it at `~/.venvs/hpcqc-adapters/vendor/gqco/model/model.ckpt`.
  - Zenodo refused automated downloads from this machine (HTTP 403, "unusual traffic"), so `setup.sh` cannot
    fetch it.
  - Until the file is there, the adapter stops with a message that says where to put it.
- Setup: `./setup.sh`. It creates its own venv, `~/.venvs/hpcqc-adapters/gqco_cond`, with the authors' pins:
  torch 2.1.0 (cu118), qiskit 1.2.0, cuda-quantum 0.8.0, lightning 2.3.3, torch_geometric 2.5.3,
  transformers 4.42.1. It adds `setuptools<70`, because lightning and torch 2.1 import `pkg_resources`. The
  notebook-only packages are left out.
- Applies to: diagonal Ising problems only, H = Σ_i h_i Z_i + Σ_{i<j} J_ij Z_i Z_j (tags `maxcut`, `onehot`),
  with n ≤ the model's `num_qubit` (10 for the published model).
- Procedure (as in the authors' `notebook/Demo.ipynb`):
  1. adj is upper triangular with adj_ii = h_i and adj_ij = J_ij, normalised by max|adj|. GQCO's index i is
     qiskit qubit i, which is hpcqc wire i (`pauli_to_matrix` builds the Kronecker product with character i as
     qubit i).
  2. Circuits are sampled at temperature 2.0 in batches of 100 until `budget_evals` circuits have been sampled.
  3. Each circuit's energy comes from GQCO's own exact statevector evaluation, and the lowest-energy circuit is
     kept.
  4. The kept circuit is exported, transpiled to rx/ry/rz/cx and preceded by the inverse of the problem's start
     preparation, so on the problem's start state it prepares exactly the GQCO state from |0…0⟩.
- Evaluations: the number of sampled circuits. Training cost is zero here (pretrained model).
- Device: `device: gpu|auto` runs the transformer on CUDA (with autocast, as in the notebook), and `cpu` on the
  CPU. The energy evaluation is qiskit on the CPU.
- Checkpoints: `checkpoint: general` (default) loads `model.ckpt`; `checkpoint: finetuned` loads
  `model_finetuned.ckpt` (the authors: "intended specifically for sparse graphs consisting of 10 nodes"). Both come
  from the same Zenodo record and go into the same folder.
- Status (2026-12-08): end-to-end runs on maxcut6 with both checkpoints reach the exact optimum with 2000 samples in
  about 90 s on the GPU (reports/FINDINGS.md, Section 5).
