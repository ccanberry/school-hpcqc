# Example: how many operators does a molecule need?

**Question.** ADAPT-VQE builds its circuit piece by piece. How many pieces does it need for H₂ and for four hydrogen atoms in a row (H₄)?

**Expectation.** H₂ has only two electrons, so one operator is enough. H₄ needs several.

**Run it.** Press **run** next to `h2_and_h4` above, or in a terminal: `hpcqc run experiments/01_molecule/configs/h2_and_h4.yaml`. It takes less than a minute.

**What to look at.** Open **results** and add both runs to the graphs. The energy falls with every operator. A run has reached *chemical accuracy* when its error is below 0.0016 Hartree.

**Second opinion.** `hpcqc replay experiments/01_molecule/results/h2_and_h4 --with qiskit` computes both circuits again in Qiskit (setup: `adapters/replay/setup.sh`).
