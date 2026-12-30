# Example: which method is good at what?

**Question.** Five methods get the same three graphs with 8 nodes and the same budget. Who finds the best cut, and at what price?

**Expectation.** Choosing the operator with the largest slope beats choosing by chance. The method that needs the fewest measured values does not have the smallest circuit.

**Run it.** Press **run** next to `small_benchmark` above, or in a terminal: `hpcqc run experiments/02_benchmark/configs/small_benchmark.yaml`. The 15 runs take a few seconds.

**Result** (median of the three graphs)

| Method | Solved | Measured values | CNOTs |
|---|---|---|---|
| `tetris_adapt` | 3 of 3 | 1,380 | 64 |
| `adapt_qaoa` | 3 of 3 | 5,025 | 182 |
| `qaoa_layerwise` | 3 of 3 | 7,757 | 192 |
| `falqon` | 3 of 3 | 236 | 2,832 |
| `random_adapt` | 0 of 3 | 25,891 | 490 |

**Careful.** This example shows how a comparison is made. We picked three small graphs on which these methods work, so it does not say which method is better.

**Step by step with pictures:** `docs/GUI_INTRODUCTION.md`.
