# hpcqc: static and dynamic variational ansätze in one harness

`hpcqc` runs fixed ansätze (QAOA, hardware-efficient VQE) and growing ansätze through one loop. The growing
methods are the ADAPT family, pruning, feedback, and outer search with the official codes. All 46 methods and
variants are in one catalogue. You can:
- configure experiments in YAML;
- run them on the laptop or on the A100 nodes;
- read and compare the results as tables, figures or CSV;
- watch any method explain itself step by step (`-vv`).

An exact logger computes the dynamical Lie algebra (DLA) of the ansatz at every step.

## Install and run

You need an internet connection for the first setup, about 2 GB of disk space, and 64-bit Windows 10/11, Linux, or
macOS 13 or newer. No Python installation is needed: [uv](https://docs.astral.sh/uv/) downloads the right one.
8 GB of RAM is enough for small problems; 16 GB is better from 14 qubits up. A GPU is optional.

### 1. Install uv

**Linux and macOS**, in a terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows**, in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close the terminal and open a new one, so that it finds the `uv` command.

### 2. Get the code

The commands are the same on all three systems:

```bash
git clone -b thesis https://github.com/ccanberry/school-hpcqc.git
cd school-hpcqc
```

Without git: download the [ZIP file](https://github.com/ccanberry/school-hpcqc/archive/refs/heads/thesis.zip), unpack
it and open a terminal in the unpacked folder.

### 3. Set it up (once) and start it

```bash
uv sync                      # once: downloads Python and the packages, a few minutes
uv run hpcqc gui --open      # starts the page and opens it in the browser
```

If the browser does not open, go to <http://127.0.0.1:8765>. Keep the terminal open while you use the page; `Ctrl+C`
stops it. Experiments that are already running go on without it.

### 4. A first experiment

1. **Method:** pick `adapt_vqe`. Pick a second one, such as `qubit_adapt`, to compare them.
2. **Problem:** pick `h4` (a chain of four hydrogen atoms, 8 qubits).
3. **Hyperparameters** and **Run settings:** keep the defaults.
4. **Review & run:** press **Run experiment**. The page switches to **Live** and shows every step.
5. **Results:** tick the experiment to see the methods side by side.

Or in the terminal, with every step explained: `uv run hpcqc try adapt_vqe -vv`.

**Commands in the rest of this file** are written as `hpcqc ...`. Type `uv run hpcqc ...`, or activate the environment
first: `source .venv/bin/activate` (Linux, macOS) or `.venv\Scripts\activate` (Windows).

### Optional: NVIDIA GPU (Linux and Windows)

```bash
uv sync --extra cuda         # needs an NVIDIA driver with CUDA 12 support
```

The GPU is then used by itself from 15 qubits up, where it is faster than the CPU. Macs run on the CPU.

### What differs between the systems

| | Linux | Windows | macOS |
|---|---|---|---|
| page, command line, all methods of families 1–3 | yes | yes | yes |
| NVIDIA GPU | yes | yes | no |
| family 4 (outer search with the official codes, `adapters/<method>/setup.sh`) | yes | in WSL | not tested |
| tested | Linux in WSL2 (daily use) | Windows 11, from source with these steps and with the installer | not yet |

### If something goes wrong

- **`uv` is not found:** open a new terminal after installing it.
- **Windows reports that a path is too long:** put the folder somewhere short, such as `C:\hpcqc`.
- **Port 8765 is in use:** `uv run hpcqc gui --open --port 8800`.
- **The computer becomes slow or runs out of memory:** lower "Runs at the same time" (step 4, Run settings). The
  default is 20 runs at a time, or the number of cores if that is smaller. In the terminal: `--jobs 2`.
- **A run failed:** the reason is in `results/<experiment>/errors.log`.

### For development

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/hpcqc     # WSL: an environment outside /mnt/c is much faster
make setup                                          # = uv sync --extra dev (optional: pre-commit install)
make test                                           # unit + integration, about 4 min
make test-e2e                                       # the GUI in a real browser, screenshots per step
```

With `UV_PROJECT_ENVIRONMENT` set, use `uv run --no-sync hpcqc ...`. Other extras: `gpu` (lightning.gpu, JAX and optax)
and `search` (torch). Family 4 methods run the official codes in their own environments under `adapters/`; they are
never installed into the main one. A Windows installer with its own Python can be built with
`packaging/windows/build_installer.sh` ([packaging/windows/README.md](packaging/windows/README.md)).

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
- quality, energy, the Lie algebra, metric rank and CNOTs, step by step, for any runs of any experiments side by side
  ("In the graphs"), saved as PNG, SVG or CSV when you need them;
- the candidates each step scored, the method explaining each step in words, CPU, GPU and memory load.

Hover anything for an explanation; right-click a method for its paper, summary, rules and parameters. Runs started
here are detached: restarting the server does not stop them.

Compare finished experiments in tables and figures, or in **Explore** put any metric on x and y: one method's metrics
step by step, or several methods and experiments side by side. [docs/gui.md](docs/gui.md) covers the page. Everything it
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

### Static against the four dynamic families, live, in about five minutes

`configs/learn/families_maxcut10.yaml` runs a static baseline and one method per dynamic family on the same 10-node
MaxCut graph: layerwise QAOA (static), ADAPT-QAOA (1), Pruned-ADAPT (2), FALQON (3) and Conditional-GQE (4, short
training budget).

In the browser: **New experiment** → step 5 **load a saved config** → pick the file → **Run experiment**. **Live**
draws one coloured line per method; compare them in **Quality against measurement cost** and **Quality against
circuit CNOTs**. In the terminal: `hpcqc run configs/learn/families_maxcut10.yaml`.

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
| `add-dla DIR...` | compute dim(DLA) for finished runs that were made without it |
| `dla`, `dla-scaling`, `probe p1..p4`, `report d1\|feasibility` | DLA tools and the feasibility probes |

Every command has `--help`.

## Documentation

| page | content |
|---|---|
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | **start here:** run experiments from the browser and the terminal, with screenshots |
| [docs/gui.md](docs/gui.md) | the browser page: configure, run, watch live, compare |
| [docs/workflow.md](docs/workflow.md) | explain → try → config → run → results → figures, with examples |
| [docs/configs.md](docs/configs.md) | every config key, expansion, blocks, overrides, seeds |
| [docs/metrics.md](docs/metrics.md) | what each number means: quality, budget units, circuit cost, algebra, JSON fields |
| [docs/methods.md](docs/methods.md) | the method families, how a method is built, how to add one |
| [docs/architecture.md](docs/architecture.md) | layers, the run pipeline, engines, tests |
| [docs/dla.md](docs/dla.md) | the exact Lie-algebra logger and its limits |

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
configs/         learn/ (groups A–F), probe/ (P1–P4), static/
adapters/        Family 4: the official codes, each in its own venv
scripts/         slurm/ (job arrays for the A100 nodes), e2e.sh (browser tests)
reports/         written by the report commands (not in the repository)
results/         run outputs, one JSON per run (gitignored)
tests/           unit/ and integration/; `make test-all` adds the slow cases
docs/            the pages above
```

## GPU

- **Statevector engine:** `backend.device: cpu | gpu | auto` (`--device` on the CLI).
  - The same engine code runs on CuPy arrays. `auto` uses the GPU from 2^15 amplitudes.
  - Measured on the RTX 4070 Laptop: 2× at 15 qubits, 16× at 18, 21–23× at 20–22.
- **Family 4 adapters** use CUDA builds of torch, TensorFlow, JAX, qiskit-aer and CUDA-Q.
- **One card:** runs that use the GPU go one after another (`backend.sequential: true`, the default).
- **Exact DLA:** starts on the CPU and moves to the GPU when a step gets slow and the card can hold it
  (`diagnostics.dla.backend: auto | cpu | gpu`).

## Development

`make lint` / `make format` (ruff), `make test`, `make test-all`, `make check` (what CI runs). The
architecture test keeps imports pointing downward (`core` ← `problems` ← `methods` ← `experiments` ← `gui` ← `cli`). To
add a method, see [docs/methods.md](docs/methods.md#adding-a-method).
