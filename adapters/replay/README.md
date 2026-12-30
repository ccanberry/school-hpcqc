# Replay: our circuits in Qiskit and PennyLane

`hpcqc replay RUN.json | FOLDER` computes the finished circuit of a run again in another simulator and compares energy, chance of the best
answer, every slope of the operator pool and, for runs with noise, the same numbers with gate errors.

- `qiskit_side.py`, `pennylane_side.py`: build the circuit from the list of gates. They import nothing from hpcqc.
- `problems.py`: the cost of every answer, worked out from the raw data (edges and weights, coordinates of the cities), also without hpcqc.
- Setup: `./setup.sh` puts Qiskit 2.6.3 and Aer into `~/.venvs/hpcqc-adapters/replay`. PennyLane is part of the normal environment.
  If EVQE is installed, its environment is used and nothing has to be installed.

```bash
hpcqc replay results/my_experiment --with qiskit,pennylane      # table on the screen and results/my_experiment/replay_*.csv
```

Two operators have no short exact circuit (the swap mixer of the tours and the ring-XY mixer). Both sides apply them as an exact exponential.
Up to 26 qubits (6 cities): about 6 minutes and 8 GB for a circuit with 720 CNOTs and 10 slopes.
