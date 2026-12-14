# hpcqc: static and dynamic variational ansätze in one harness

`hpcqc` runs fixed ansätze (QAOA, hardware-efficient VQE) and growing ansätze through one loop. The growing
methods are the ADAPT family, pruning, feedback, and outer search with the official codes. All 46 methods and
variants are in one catalogue. You can:
- configure experiments in YAML;
- run them on the laptop or on the A100 nodes;
- read and compare the results as tables, figures or CSV;
- watch any method explain itself step by step (`-vv`).

An exact logger computes the dynamical Lie algebra (DLA) of the ansatz at every step.

The earlier seminar code is on the branch `seminar`; the commit this rewrite started from is tagged `v0-seminar`.

## Install

**Windows, as an application:** run `hpcqc-lab-setup-<version>.exe` (built by
`packaging/windows/build_installer.sh`, see [packaging/windows/README.md](packaging/windows/README.md)). It needs no
administrator rights, sets up its own Python, optionally the GPU engine, and adds **hpcqc lab** to the start menu.

**From source (development, WSL/Linux):**

```bash
uv python install 3.11
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/hpcqc     # a venv outside /mnt/c is much faster on WSL
make setup                                          # = uv sync --extra dev (optional: pre-commit install)
uv run --no-sync hpcqc list methods
make test                                           # unit + integration, about 2 min
make test-e2e                                       # the GUI in a real browser, screenshots per step
```

Optional extras:
- `cuda`: CuPy, for the GPU statevector engine (`backend.device: gpu | auto`);
- `gpu`: lightning.gpu, JAX and optax;
- `search`: torch.

Family 4 methods run the official codes in their own environments under `adapters/` (`adapters/<m>/setup.sh`).
They are never installed into the main environment.

## In the browser

```bash
hpcqc gui          # http://127.0.0.1:8765
```

Pick a method, then build a problem (VQE: a molecule or spin chain; QAOA: click MaxCut nodes or TSP cities onto a
canvas); the qubits, the recommended device and the worst-case time with and without dim(DLA) follow. Defaults are
the best settings; "Advanced settings" holds every knob. Then watch every run live:
- what is running and in which phase (scoring candidates 1830/4928, optimising, Lie algebra, ...), with a
  progress / stall indicator;
- the problem and the current solution (cut, tour, orbital occupation and leading configurations);
- quality, energy, the Lie algebra, metric rank and CNOTs, step by step, and other experiments overlaid
  ("Compare with...");
- the candidates each step scored, the method explaining each step in words, CPU, GPU and memory load.

Hover anything for an explanation; right-click a method for its paper, summary, rules and parameters. Runs started
here are detached: restarting the server does not stop them.

Compare finished experiments in tables and figures. [docs/gui.md](docs/gui.md) covers the page. Everything it
does goes through the same code as the commands below.

## From a method to an experiment

```bash
hpcqc explain adapt_qaoa                    # 1. the rule, its paper, parameters and defaults
hpcqc try adapt_qaoa -vv                    # 2. watch it on its demo problem; -vv explains every step
hpcqc try adapt_qaoa,random_adapt --problem maxcut8 --set p_max=12    #    tweak, compare
hpcqc new pools --methods adapt_qaoa,random_adapt --problems maxcut6,maxcut8 --seeds 5
hpcqc validate configs/pools.yaml           # 3. typos are errors with suggestions; lists the runs
hpcqc run configs/pools.yaml --jobs 6       # 4. one JSON per run in results/pools/
hpcqc compare results/pools                 # 5. medians over seeds per problem × method
hpcqc figures results/pools                 # 6. the standard metric dashboards; `export` for CSV
```

[docs/workflow.md](docs/workflow.md) walks through every step.

## All reviewed methods on the same problem

No single problem fits all 25 reviewed methods: chemistry-only pools, constraint methods and QAOA-type methods need
different problems. The configs in `configs/learn/` group them so every method runs where it is defined:

| config | problem | methods that run |
|---|---|---|
| `all_maxcut.yaml` | weighted 3-regular MaxCut, 6 qubits (`maxcut6`) | 19 of 25 |
| `all_vqe_h4.yaml` + `all25_fqa.yaml` | H4 chain at 1.5 Å, 8 qubits (`h4`; FQA from its driver start, `h4d`) | all 18 VQE-type |
| `all25_same_problem.yaml` | one-hot TSP, 4 cities, 9 qubits (`tsp4xy`) and H4 | 21 of 25 on the TSP |

```bash
hpcqc run configs/learn/all_maxcut.yaml --dry-run     # lists the runs and the skipped (method, problem) pairs
hpcqc run configs/learn/all_maxcut.yaml --jobs 2
hpcqc compare results/all_maxcut && hpcqc figures results/all_maxcut
```

Families 1–3 take seconds per run at this size; the Family 4 searches take minutes to about two hours each.

## Commands

| command | what it does |
|---|---|
| `gui [--port P] [--open]` | the browser page: configure, run, watch live, compare |
| `list methods\|problems\|pools` | what exists |
| `explain METHOD [--all]` | the method's rule, paper, parameters with defaults |
| `try METHOD[,...] [--problem P] [--set k=v] [--problem-set k=v] [-v\|-vv\|-vvv]` | run on one problem with a step trace (alias `learn`) |
| `new NAME --methods ... --problems ...` | write a commented config to start from |
| `validate CONFIG` / `run CONFIG [--set k=v] [--jobs K] [--shard i/N] [--resume] [--dry-run]` | check and run an experiment |
| `results DIR...` / `compare DIR... [--by ...]` | one row per run / medians and IQR over seeds |
| `figures DIR...` / `plot DIR... --x budget --y r` / `export DIR... [--runs]` | dashboards / one metric / flat CSV |
| `estimate METHOD --problem P` / `estimate --config CONFIG` | time and memory on the laptop and the A100 before running |
| `demo [METHOD\|--all\|--family F]` | every method on its demo problem, with a health verdict |
| `dla`, `dla-scaling`, `probe p1..p4`, `report d1\|feasibility` | DLA tools and the feasibility probes |

Every command has `--help`.

## Documentation

| page | content |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | **start here:** run experiments from the browser and the terminal, with screenshots |
| [CLAUDE.md](CLAUDE.md) | orientation for agents: purpose, direction, rules, where to pick up |
| [docs/gui.md](docs/gui.md) | the browser page: configure, run, watch live, compare |
| [docs/workflow.md](docs/workflow.md) | explain → try → config → run → results → figures, with examples |
| [docs/configs.md](docs/configs.md) | every config key, expansion, blocks, overrides, seeds |
| [docs/metrics.md](docs/metrics.md) | what each number means: quality, budget units, circuit cost, algebra, JSON fields |
| [docs/methods.md](docs/methods.md) | the method families, how a method is built, how to add one |
| [docs/architecture.md](docs/architecture.md) | layers, the run pipeline, engines, tests |
| [docs/dla.md](docs/dla.md) | the exact Lie-algebra logger and its limits |
| [reports/FINDINGS.md](reports/FINDINGS.md) | decisions and measurements, with how to reproduce them |
| [reports/STATUS.md](reports/STATUS.md) | what works, what is open |

## Layout

```
src/hpcqc/
  core/          conventions, generators, circuit IR, Policy + grow loop, optimisers, budget
  sim/           statevector engines: numpy / CuPy, feasible-subspace TSP, PennyLane
  dla/           exact Lie-algebra closure over GF(p)
  problems/      MaxCut, TSP, ring/path, spin models, molecules; presets; pools
  methods/       catalog.py (every method), registry, explain; static/ grow/ feedback/ search/
  diagnostics/   gradient variance, Lie-algebra variance
  experiments/   config, runner, logger, live events, trace + teaching, estimate, demo, probes
  analysis/      results / compare tables, figures, plots, CSV export
  gui/           `hpcqc gui`: web server, machine sampler, the page (static/)
  cli.py, paths.py
configs/         learn/ (groups A–F), probe/ (P1–P8), static/, thesis/ (E0–E3)
adapters/        Family 4: the official codes, each in its own venv
scripts/         slurm/ (job arrays for the A100 nodes), bench/ (benchmarks behind FINDINGS)
reports/         FINDINGS.md, STATUS.md (hand-written); generated/ (machine-written tables, figures)
results/         run outputs, one JSON per run (gitignored)
tests/           unit/ and integration/; `make test-all` adds the slow cases
docs/            the pages above
```

## GPU

- **Statevector engine:** `backend.device: cpu | gpu | auto` (`--device` on the CLI).
  - The same engine code runs on CuPy arrays. `auto` uses the GPU from 2^15 amplitudes.
  - Measured on the RTX 4070 Laptop: 2× at 15 qubits, 16× at 18, 21–23× at 20–22.
- **Family 4 adapters** use CUDA builds of torch, TensorFlow, JAX, qiskit-aer and CUDA-Q.
- **Not on the GPU:** the exact DLA (GF(p) arithmetic, CPU).

## Development

`make lint` / `make format` (ruff), `make test`, `make test-all`, `make check` (what CI runs). The
architecture test keeps imports pointing downward (`core` ← `problems` ← `methods` ← `experiments` ← `gui` ← `cli`). To
add a method, see [docs/methods.md](docs/methods.md#adding-a-method).
