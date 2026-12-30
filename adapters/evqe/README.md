# EVQE adapter

- Method: EVQE, evolutionary variational quantum eigensolver (Rattew et al. 2019, arXiv:1910.09694).
- Code: QUEASARS by DLR (`queasars==0.3.3` on PyPI, Qiskit 2.x). This is the maintained public implementation.
- Setup: `./setup.sh`. It creates the venv in `~/.venvs/hpcqc-adapters/evqe` and links it here as `.venv`.
- **Bug in QUEASARS 0.3.3, repaired here:** the angles are read in alphabetical order, so `layer10` comes before `layer2` and every circuit with more than
  ten layers gets wrong angles. The adapter pads the names with zeros.
- Configuration (`run_adapter.py`): from the paper where it gives a value, otherwise the examples of QUEASARS 0.3.3:
  - exact statevector estimator;
  - population 8 and COBYLA with 55 evaluations (Figure 7 of the paper); tournament of two for the parents (QUEASARS example);
  - speciation distance 1; penalties per layer and per controlled rotation 1e-2 and 1.25e-3 for problems with only Z terms (MaxCut), 5e-5 and 1e-5 for
    molecules (Figures 5 and 3 of the paper);
  - chances 0.39 (parameter search), 0.79 (new layer), 0.02 (remove layers), QUEASARS example.
  - Budget: `max_circuit_evaluations = budget_evals` from the task.
- Start state: passed to EVQE as `initial_state_circuit`. The returned QASM is the evolved ansatz only, and
  hpcqc applies it to the problem's own start state.
- Output: the ansatz transpiled to rx, ry, rz and cx. The training evaluations are reported as `offline_cost`.
