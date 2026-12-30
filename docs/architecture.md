# Architecture

## Layers

```
cli.py                       argument parsing only; every command calls one function below
  gui/                       `hpcqc gui`: JSON API over the modules below + the page (static/); no logic of its own
  experiments/               config → runs → JSON: config, runner, logger, trace, teach, monitor,
                             demo, estimate, probes, dla_study, report
  analysis/                  JSON → tables, figures, CSV: results, compare, figures, plot, export, style
    methods/                 one Policy per method + the catalogue (registry, catalog, explain)
      static/ grow/ (rules/) feedback/ search/
    diagnostics/             gradient variance, Lie-algebra variance
    problems/                Hamiltonians, presets, pools, exact references, metrics
      core/                  conventions, Generator, circuit IR, Policy + grow loop, optimisers, budget, CNOT count
      sim/                   statevector engines (numpy / CuPy, feasible subspace, PennyLane)
      dla/                   exact Lie-algebra closure over GF(p) (no hpcqc imports beyond core)
paths.py                     every filesystem location (configs/, results/, reports/, cache)
```

Imports point only downward. `tests/unit/test_architecture.py` parses every module and fails on an upward
import, so the layering cannot erode silently. `dla/` is self-contained: it needs only `core` conventions and
can be used, or benchmarked, without the rest.

## One run, end to end

1. **`experiments/config.py`.** `load_config` merges the YAML with the defaults and the `--set` overrides, then
   validates them. `expand` turns the config into run specs (problem × method variant × seed × optimizer).
2. **`experiments/runner.py::run_one`** builds the pieces:
   - the problem, via `problems.make_problem`;
   - the policy, via `methods.registry.make_policy`, which checks the parameter names against the class;
   - the engine, optimizer, `BudgetCounter`, DLA tracker, logger and trace.
3. **`core/policy.py::grow`** runs the loop (`docs/methods.md`). After every accepted step it:
   - sends the added and removed generators to the DLA tracker (the method's `dla_rule` says which ones count);
   - computes the metrics and the metric rank;
   - writes one step record to the logger, which the trace prints.
4. **`experiments/live.py`** appends every step record (with the teaching narration) to
   `results/<name>/live/<run_id>.jsonl` as it happens; `hpcqc gui` follows these files.
5. **`experiments/logger.py`** writes `results/<name>/<run_id>.json` at the end, and a `.partial` file after
   every step if requested. Late DLA answers from the worker are patched in before the file is closed.
6. **`analysis/*`** only reads these JSONs. No analysis code imports the runner, so any set of result
   directories (laptop, A100 shards, old runs) can be combined.

## Methods: catalogue and registry

- **`methods/registry.py`** defines `MethodSpec`, which holds:
  - name, family, the problem kinds the method applies to, the factory and its defaults;
  - the reference and the code source, and what the method needs (e.g. a driver start);
  - a one-line doc, a demo problem with what to look for, and the estimate proxy;
  - the DLA cost class and the default rounds.

  It also provides `get` (with a "did you mean"), `compatible`, `make_policy` (unknown parameters are an error)
  and `by_family`.
- **`methods/catalog.py`** holds the methods of the program. One `_m(...)` call per method.
  Variants are the same class with other parameter values.
- **`plugins/methods/`** (outside `src/`, ignored by git) holds methods of your own. `methods/plugins.py` checks a file before
  it is kept there; `registry.load_plugin` loads it. A plugin with a mistake is left out with a message. Start from
  `gui/static/method_template.py`.
- **`methods/explain.py`** builds `hpcqc explain` from the catalogue entry and the docstrings of exactly the rule
  functions the method's parameters select. The explanation is therefore always the code's own description.

## Engines

- **`sim/numpy_sv.py`: the exact statevector engine.**
  - One `apply(theta, psi)` per generator kind: Pauli string, diagonal, Pauli sum, fermionic A with A³ = −A,
    sparse Hermitian.
  - Adjoint gradients.
  - All candidate gradients in one pass: g_j = 2 Im⟨Hψ|G_jψ⟩.
- **`sim/feasible.py`:** the constraint-preserving TSP on vectors of length (n−1)!, with swap involutions as
  index permutations.
- **`sim/device.py`, `sim/gpu.py`:**
  - the same engine code on CuPy arrays: a fused CUDA kernel for Pauli sums and a stepped Taylor series for
    non-commuting exponentials;
  - `device: auto` switches to the GPU from 2^15 amplitudes;
  - test N12 checks that GPU and CPU agree.
- **`sim/pennylane_backend.py`:** the same circuit IR on PennyLane devices, used as a cross-check (spec T1) and
  for `lightning.gpu`.

## Budget, conventions, IR

- **`core/budget.py`:** the measurement cost table (`docs/metrics.md`). Every circuit evaluation is charged
  where it happens, and diagnostics are logged as uncharged.
- **`core/conventions.py`:**
  - bit order: wire 0 is the most significant bit;
  - gates: exp(−iθG) with Hermitian G;
  - the single gradient formula, which FALQON's A_k reuses;
  - operator names.
- **`core/ir.py`:** layers and gates to and from JSON and OpenQASM 2. Family 4 circuits come back through it.

## Paths and environment

`paths.py` anchors `configs/`, `results/`, `reports/` and `reports/generated/` at the project root, so commands
behave the same from any directory.

| variable | effect |
|---|---|
| `HPCQC_ROOT` | move the root |
| `HPCQC_EXPERIMENTS`, `HPCQC_PLUGINS` | the folders `experiments/` and `plugins/` |
| `HPCQC_CACHE` | calculated molecules and tables, default `.cache/` in the folder of the program |
| `HPCQC_THREADS` | BLAS threads, default 1 |
| `HPCQC_DEVICE`, `HPCQC_GPU_MIN_DIM` | engine device |
| `HPCQC_DLA_SPARSE=0` | force the dense DLA path |

## Tests

| suite | command | content |
|---|---|---|
| unit | `make test-unit` (about 20 s) | engine vs dense references, DLA vs the pilot table and two primes, config validation, explain, architecture |
| integration | `make test` (with unit, about 2 min) | every catalogue method on its demo problem with the DLA on; teaching trace; results / compare tables; export and plot |
| slow | `make test-all` | the long DLA cases (weighted MaxCut-6 of spec T4, the LiH block) and every Family 4 adapter end to end (N10) |

How the suites are organised:
- Integration tests are marked automatically by `conftest.py`.
- `slow` is excluded by default (`pyproject.toml`).
- CI (`.github/workflows/ci.yml`) runs lint and the default suite on every push.
