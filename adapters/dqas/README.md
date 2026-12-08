# DQAS adapter

- Method: differentiable quantum architecture search (Zhang et al. 2022, arXiv:2010.08561).
- Code: `tensorcircuit.applications.dqas.DQAS_search` from tensorcircuit-ng 1.11.0, the maintained fork of the
  authors' library, with the TensorFlow backend (DQAS_search is written for TF).
- Setup: `./setup.sh` (venv in `~/.venvs/hpcqc-adapters/dqas`, linked here as `.venv`).
- Search space:
  - p = 3n placeholders;
  - pool = rx, ry and rz on each qubit, plus CNOT on a line;
  - one shared angle per (placeholder, primitive);
  - batch 16; epochs = budget_evals // 16.
- After the search: the most probable structure is fine-tuned with 200 Adam steps and returned as QASM. The ansatz
  acts on the task's start state.
- `evaluations` counts kernel calls. Each call is one energy plus one backprop gradient.
- `tensorcircuit.applications` is marked experimental upstream. Record the version with each result.
