# QuantumNAS adapter

- Method: QuantumNAS (Wang et al. 2022, arXiv:2107.10845).
- Code: torchquantum, mit-han-lab, MIT licence, at the pinned commit `8dc3255c51477dd4c28892049571df032c77e2ff`
  (2026-07-05). The library parts used are `algorithm/quantumnas/super_layers.py` and `super_utils.ArchSampler`.
  The evolutionary searcher is ported from `old_examples/QuantumNAS/quantumnas.ipynb`.
- Why not PyPI: torchquantum 0.1.8 on PyPI pins `qiskit<1.0`, which breaks with current qiskit-ibm-runtime. The
  pinned `main` uses Qiskit 2.x.
- Setup: `./setup.sh`. The clone goes to `~/.venvs/hpcqc-adapters/vendor/torchquantum` (outside the NTFS mount;
  the plan said `vendor/` here) and the venv to `~/.venvs/hpcqc-adapters/quantumnas`.
- What runs (noiseless VQE version of the pipeline):
  1. SuperCircuit training (`u3cu3_s0`, 4 blocks): one sampled subcircuit per Adam step.
  2. Evolutionary search over genes with inherited weights: parents 4, mutation 8, crossover 8, mutation
     probability 0.5.
  3. Fine-tuning of the best subcircuit.
  4. Magnitude pruning of the active angles, 0.1 → 0.5 with a cubic schedule, as in the official config.
- Budget split of `budget_evals` (forward passes): 40 / 20 / 25 / 15 %.
- Not used: the noise-adaptive parts (noise models, qubit mapping), because this study is noiseless.
- Output: the circuit through `tq2qiskit` (angles below 1e-4 removed), transpiled to rx, ry, rz and cx. It acts on
  the task's start state.
