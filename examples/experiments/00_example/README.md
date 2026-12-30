# Example: does growing pay off on a small graph?

**Question.** QAOA repeats a fixed circuit. ADAPT-QAOA chooses each next piece by itself. Which one finds the best cut of a graph with 6 nodes?

**Expectation.** ADAPT-QAOA comes closest to the best cut. It pays with more measurements, because it tests every possible piece before it adds one.

**Run it.** Press **run** next to `first_look` above, or in a terminal: `hpcqc run experiments/00_example/configs/first_look.yaml`. It takes less than a minute.

**Result.** Write here what you see: `hpcqc compare experiments/00_example/results/first_look`.

Copy this folder to start an experiment of your own.
