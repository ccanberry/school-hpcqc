# TensorRL-QAS adapter

- Method: tensor-network warm start + RL architecture search (Kundu, Sarkar, Ostaszewski, Patel, Dunjko et al.,
  NeurIPS 2025, arXiv:2505.09371).
- Code: github.com/Aqasch/TensorRL-QAS at commit `af7173aa0c0e524244786848e84bd32115ebeebd`. Imported unchanged:
  `dmrg-to-qc/dmrg_to_qc.main` (warm start), `TensorRL_fixed_noiseless.one_episode` / `agent_test`,
  `environments/environment_qulacs_TN_notin_agent.CircuitEnv`, the agents.
- Setup: `./setup.sh`. It runs `../rl_qas/setup.sh` first and installs into the same venv
  (`~/.venvs/hpcqc-adapters/rlqas`): `qiskit==2.0.0` (the authors' pin), quimb, more-itertools, `jax[cuda13]`
  and `scipy<1.16` again (quimb pulls a newer SciPy whose COBYLA the environments cannot call).
- Pipeline (driver `adapters/_common/rl_driver.py`):
  1. Warm start, called programmatically instead of the interactive prompt: quimb DMRG on the task
     Hamiltonian's MPO (bond dimension 2, 2 sweeps), then MPS → brickwork circuit (1 layer) by Stiefel-Adam
     (lr 3e-3, 2000 iterations). These are the repository defaults. Its classical cost is not counted in
     `evaluations`.
  2. TensorRL "fixed" search: the agent appends gates after the warm-start circuit, whose state is the RL start
     state. Configuration `TensorRL_fixed/heisenberg_5q_TNbond2.cfg`, with num_qubits = n,
     num_layers = depth(warm start) + 10n, replay batch 128 (paper: 1000; `task["batch_size"]` restores it), and
     the exact ground energy as the curriculum target.
- Budget: every call of `VQE_qulacs_TN_notin_RL.get_exp_val` counts one evaluation; the run stops inside the
  episode at which `budget_evals` is reached and keeps the best circuit seen.
- Device: the DQN (torch) and the warm-start optimisation (JAX) use the GPU for `device: gpu|auto`; qulacs
  simulates on the CPU. `device: cpu` hides the GPU from both.
- Upstream gap handled in the adapter: `agent_test` logs `env.current_bond_distance`, which this environment never
  sets; the adapter sets it to the geometry label (it only names stats entries and checkpoints).
- Output: warm-start gates followed by the best RL gates. Checked on H₂ (HF start, 2000 evaluations): adapter
  E = −1.040185, hpcqc re-evaluation of a second run −1.040187, exact −1.040218 (error 3e-5 Ha).
