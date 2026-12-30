# The code: a tour in eight stops

This page is for readers of the code. All paths start in `src/hpcqc/`. The program has about 25,000 lines of Python, and 3,600 lines of JavaScript for the browser pages. New here? Start with [GUI_INTRODUCTION.md](GUI_INTRODUCTION.md).

## 1. The way of one run

| 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|
| YAML file | read and check | **grow the circuit** | simulate | write the result |
| methods, problems, settings | `experiments/config.py`, `runner.py` | `core/policy.py` | `sim/numpy_sv.py` | `experiments/logger.py`, one JSON file |

The browser pages (`gui/`) and the terminal (`cli.py`) both start at number 1. So they run the same code.

## 2. The folders

| Folder | What is inside |
|---|---|
| **`core/`** | the growing loop (`policy.py`), the optimizers (`optim.py`), the budget (`budget.py`), the operators |
| **`sim/`** | our simulator, its GPU version, noise, and the switch to PennyLane |
| **`methods/`** | all methods: `static/` (fixed circuits), `grow/` (ADAPT and relatives), `feedback/` (FALQON), `search/` (learned) |
| **`problems/`** | graphs, tours, molecules, spin chains |
| **`dla/`** | the size of the Lie algebra, dim(DLA) |
| **`experiments/`** | reads the YAML, starts the runs, writes the results, checks them in Qiskit |
| **`analysis/`**, **`gui/`** | tables and figures; the browser pages |

Next to `src/`: `tests/`, `docs/` (manual), `examples/`, and `adapters/` (bridges to the learned methods, which are separate programs).

## 3. The heart: one loop for all methods

`core/policy.py`, function `grow`. Shortened:

```python
s = policy.init_state(ctx)                          # start state
while s.step < max_steps:
    if policy.done(s, ctx) or ctx.budget.exhausted():
        break
    cands  = policy.propose(s, ctx)                 # which operators are possible?
    scores = policy.score(s, cands, ctx)            # how good is each one?
    chosen = policy.select(s, cands, scores, ctx)   # which one do we take?
    s = policy.accept(s, chosen, ctx)               # add it, train the angles
    s = policy.post_accept(s, ctx)                  # remove something again?
```

**Every method only answers these questions in its own way.** So all methods have the same simulator, the same budget and the same result file. That makes the comparison fair.

| Method | Its answer |
|---|---|
| ADAPT-VQE, ADAPT-QAOA | *score:* the slope. *select:* the largest one |
| TETRIS-ADAPT | *select:* several operators that do not touch the same qubits |
| Pruned-ADAPT | *post_accept:* remove operators with a very small angle |
| FALQON | *accept:* the slope sets the next angle, no training |

## 4. The simulator

`sim/numpy_sv.py`, 214 lines. The state of n qubits is a list of 2ⁿ complex numbers. Every gate changes this list:

```python
for op in ops:
    psi = apply_op(op, params, psi)              # one gate after the other
E = vdot(psi, H.matvec(psi)).real                # the energy, exact
```

| Function | What it does |
|---|---|
| `apply_op` | applies one gate exp(−iθG) directly, without a large matrix |
| `energy_grad` | the energy and all slopes: once forward, once back (adjoint method) |
| `cand_grads` | the slope of every operator that might be added |

## 5. Where is which method?

| Method | File in `methods/` |
|---|---|
| list of all methods, each with its paper | `catalog.py` |
| settings, and where each default comes from | `hyper.py` |
| ADAPT-VQE, ADAPT-QAOA, qubit-ADAPT, Dynamic-ADAPT | `grow/adapt.py` |
| Geo-ADAPT, TETRIS-ADAPT, Pruned-ADAPT | `grow/rules/` |
| VAns, PECT, HA-ADAPT, AHWO-QAOA | one file each in `grow/` |
| FALQON and relatives, NoVa-ADAPT | `feedback/` |
| QAOA and the hardware-efficient circuit | `static/qaoa.py` |

## 6. How do I add a method?

One Python file is enough. This one is ADAPT-QAOA that prefers short operators:

```python
class ShortOperators(AdaptPolicy):
    def score(self, s, cands, ctx):
        slopes = super().score(s, cands, ctx)
        size = np.array([len(c.gens[0].support) for c in cands])
        return slopes / size
```

A few more lines give it a name and say on which problems it runs. The full, working example is [`method_template.py`](../src/hpcqc/gui/static/method_template.py). Then import your file:

- in the browser: *New experiment*, step 1, **+ Import a method**;
- in a terminal: `uv run hpcqc import-method my_method.py`.

The file is checked and kept in `plugins/methods/`. To remove the method, delete the file there.

## 7. How do we know that the code is right?

| Check | Try it |
|---|---|
| Automatic tests, about 950 | `uv sync --extra dev`, then `uv run pytest tests/unit` |
| The same circuit in Qiskit and PennyLane | `uv run hpcqc replay RESULT_FOLDER --with qiskit,pennylane` (setup once: `adapters/replay/setup.sh`) |
| PennyLane in place of our simulator for the whole run | *New experiment*, step 4, **Simulator** |
| Every method on its small example | `uv run hpcqc demo --all` |

## 8. Read on

| Page | Content |
|---|---|
| [architecture.md](architecture.md) | layers, the way of a run, tests |
| [methods.md](methods.md) | the families, how a method is built |
| [configs.md](configs.md) | every line of a configuration file |
| [SIMULATION_MODEL.md](SIMULATION_MODEL.md) | what exactly is simulated |
