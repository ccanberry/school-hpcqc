# CRLQAS adapter

- Method: curriculum RL for quantum architecture search (Patel, Koch, Kundu, … 2024, arXiv:2402.03500).
- Code: the authors' repository, published only as an anonymised link (https://anonymous.4open.science/r/CRLQAS/).
  - The browsable mirror is disconnected, but the zip endpoint still serves a snapshot.
  - Snapshot sha256: `727e64fc942933377fa836ff8de8c278791b011fbdfe1fe772213fae5d72cad2` (downloaded 2026-12-07).
  - Only `qulacs_noiseless/` is used; the noisy JAX version is not.
- Setup: `./setup.sh` (snapshot into `~/.venvs/hpcqc-adapters/vendor/crlqas`; shared RL venv as for rl_qas).
- Driver: `adapters/_common/rl_driver.py` (same as rl_qas).
- Configuration: `configuration_files/finalize/lbmt_cobyla_LiH4q3p4_rand_halt.cfg`. This is the noiseless
  setting: moving-threshold curriculum, random halting, n-step DQN, binary state encoding, illegal-action masking,
  COBYLA after each action. Changes:
  - num_layers = 10n;
  - replay batch 128 instead of 1000;
  - no shots, no noise.
  The curriculum target is the exact ground energy. The paper's `fake_min_energy` lower bound can be given as
  `task["lower_bound"]`.
- Workarounds for the snapshot (in memory only; the vendor files are unchanged):
  1. `main.py` has two redacted lines (`wandb_project = `, `wandb_entity = `) and does not compile. Empty
     assignments are completed as `= None` when the module loads.
  2. `main.agent_test` logs `env.opt_ang_save`, which the environment never sets (an upstream bug; it only feeds
     the statistics file). The adapter sets it to 0.
  3. SciPy ≥ 1.16 replaced the Fortran COBYLA, and the new one fails on the code's calls (authors pinned scipy
     1.10.1). The shared venv uses `scipy<1.16`.
- Energy evaluations: counted at `VQE.get_exp_val`, i.e. every expectation the code computes, including the
  noiseless duplicate that `get_energy` computes next to the "noisy" one.
