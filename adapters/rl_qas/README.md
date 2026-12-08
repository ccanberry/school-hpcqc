# RL-QAS adapter

- Method: DQN architecture search for VQE (Ostaszewski, Trenkwalder, Masarczyk, Scerri, Dunjko 2021,
  arXiv:2103.16089).
- Code: github.com/mostaszewski314/RL_for_optimization_of_VQE_circuit_architectures at commit
  `75346f2f4ab4961337a2a729fdf8a8d723bfe2df` (2021-06-07, MIT licence). The environment, agents, curricula and
  `main.one_episode` / `main.agent_test` are imported unchanged.
- Setup: `./setup.sh`. The clone goes to `~/.venvs/hpcqc-adapters/vendor/rl_qas`. The shared venv
  `~/.venvs/hpcqc-adapters/rlqas` holds torch 2.15 (CUDA build; the DQN runs on the GPU for `device: gpu|auto`), qulacs, `scipy<1.16` (Fortran COBYLA, as the code expects) and
  cma.
- Driver: `adapters/_common/rl_driver.py`.
  - The task Hamiltonian is written as the `mol_data/*.npz` file the environment loads.
  - The unused Hamiltonian-generation imports (`qiskit.aqua`, `mlflow`) are stubbed.
  - Episodes run until `budget_evals` energy evaluations are used.
  - The output is the lowest-energy circuit seen in any episode.
- Configuration: the paper's `global_COBYLA/h_s_0.cfg`, with these changes:
  - num_layers = 10n;
  - accept_err = 1.6e-3;
  - replay batch 128 instead of 1000 (`task["batch_size"]` restores it).
  The curriculum target is the exact ground energy, as in the paper.
- Start state: the search runs on U0 H U0 from |0…0⟩. The returned circuit U0 V U0 acts on the problem's start
  state. Checked on H₂ from HF: the adapter's and hpcqc's energies agree, and RL-QAS reached FCI (error 1.3e-7).
