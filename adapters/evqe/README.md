# EVQE adapter

- Method: EVQE, evolutionary variational quantum eigensolver (Rattew et al. 2019, arXiv:1910.09694).
- Code: QUEASARS by DLR (`queasars==0.3.3` on PyPI, Qiskit 2.x). This is the maintained public implementation.
- Setup: `./setup.sh`. It creates the venv in `~/.venvs/hpcqc-adapters/evqe` and links it here as `.venv`.
- Configuration (`run_adapter.py`):
  - exact statevector estimator;
  - population 10, SPSA (33 iterations, fixed learning rate and perturbation 0.05; the automatic calibration
    gives NaN on flat starts such as |0000> for TFIM) for the parameter search;
  - speciation distance 1, layer penalty 0.1, controlled-rotation penalty 0.1;
  - mutation probabilities 0.24 / 0.2 / 0.05 (QUEASARS example values).
  - Budget: `max_circuit_evaluations = budget_evals` from the task.
- Start state: passed to EVQE as `initial_state_circuit`. The returned QASM is the evolved ansatz only, and
  hpcqc applies it to the problem's own start state.
- Output: the ansatz transpiled to rx, ry, rz and cx. The training evaluations are reported as `offline_cost`.
