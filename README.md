# hpcqc: static and dynamic variational ansätze in one harness

`hpcqc` runs fixed ansätze (QAOA, hardware-efficient VQE) and dynamic, growing ansätze (ADAPT-type, pruning,
feedback and search methods) through the same loop. YAML configs drive it, every run writes one JSON file, and an
exact dynamical-Lie-algebra (DLA) logger tracks the algebra of the ansatz at every step.

It is the experiment code of the M.Sc. thesis *The Algebraic Boundaries of Geometric Growth* (TUM, CAPS). The
branch `thesis` holds this rewrite. The earlier seminar version (fixed-depth QAOA/VQE sweeps) stays on `master` and
under the tag `v0-seminar`.

## Install

```bash
uv python install 3.11
UV_PROJECT_ENVIRONMENT=$HOME/.venvs/hpcqc uv sync            # a venv outside /mnt/c is much faster on WSL
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/hpcqc
uv run --no-sync hpcqc list methods
uv run --no-sync pytest -q                                    # fast tests; add -m slow for the long DLA cases
```

Optional extras:
- `cuda`: CuPy, for the GPU statevector engine (`backend.device: gpu | auto`);
- `gpu`: lightning.gpu, JAX and optax (PennyLane GPU backend);
- `search`: torch.

Family 4 methods run in their own environments under `adapters/` and are never installed into the main
environment.

Environment variables:
- `HPCQC_THREADS` sets BLAS threads (applied on `import hpcqc`). Default 1: fastest for the exact DLA, and
  multithreaded `zdotc` on vectors ≥ 2^14 is up to 50× slower when several runs share the machine.
- `HPCQC_DEVICE` (`cpu | gpu | auto`) and `HPCQC_GPU_MIN_DIM` override the engine device (see below).
- `HPCQC_CACHE` sets the molecular Hamiltonian cache. Default `~/.cache/hpcqc`.

## Command line

| command | what it does |
|---|---|
| `hpcqc learn --problem maxcut6 --methods qaoa,adapt_qaoa,random_adapt -vv` | quick comparison with a step-by-step trace and one figure |
| `hpcqc learn --problem tsp5f --methods adapt_qaoa:city,adapt_qaoa:pos` | `method:pool` picks the pool |
| `hpcqc run configs/learn/group_B.yaml [--jobs 8] [--shard i/N] [--resume] [--dry-run]` | a YAML sweep |
| `hpcqc dla --preset tsp5f --generators cost+pool:city --incremental` | the algebra of one generator set |
| `hpcqc dla-scaling --family ring --sizes 4,6,8 --time-cap 600` | how far the exact DLA goes (rungs R1–R6) |
| `hpcqc probe p1` (or `p2`, `p3`, `p4`) | feasibility probes: runtime of E1, DLA walls, DLA vs trainability, DLA in the loop |
| `hpcqc report d1` (or `feasibility`) | reports in `reports/`, built from the run JSONs |
| `hpcqc estimate adapt_qaoa --type maxcut --size 20 --dla` | time / memory on the laptop and the A100 before running |
| `hpcqc demo adapt_qaoa [--no-dla -vv]` | one method on its default problem: trace, dashboard, verdict |
| `hpcqc figures DIR [DIR ...]` | standard metric dashboards from any set of runs (combinable) |
| `hpcqc plot DIR ... --y r --x budget` / `hpcqc export DIR ...` | one metric of your choice / flat CSV |
| `hpcqc list methods` (or `problems`, `pools`, `presets`) | what exists |

Verbosity:
- `-v`: one line per step (operator, gradient, energy, quality, budget, dim g, metric rank);
- `-vv`: adds the candidate table, the optimiser summary and method-specific lines (pruning, feedback, TETRIS,
  VAns rules, …);
- `-vvv`: adds all scores and the most probable basis states.

## Before you start a run: how long, how much memory (`hpcqc estimate`)

```bash
hpcqc estimate adapt_qaoa --problem maxcut8                   # one method on a preset
hpcqc estimate adapt_vqe,qubit_adapt --type molecule --size 16 --dla
hpcqc estimate falqon --type onehot --size 6                  # TSP one-hot, 6 cities: ≫ 64 days -> do not start
hpcqc estimate --config configs/learn/group_B.yaml --jobs 6   # every run of a config, summed
hpcqc estimate --table [--dla]                                 # family x problem type x size grid
```

What the estimate gives:
- time on the RTX 4070 Laptop and on the A100;
- memory, and whether it fits each machine;
- the extra time with the DLA logger;
- the measurement the estimate rests on.

The full grid is in [reports/estimates.md](reports/estimates.md), and with the DLA in
[reports/estimates_dla.md](reports/estimates_dla.md).

The numbers come from runs on this laptop:
- **Wall study:** the time after every round, per method and size (`reports/walls_measured.json`). Measured sizes are
  used directly, sizes between them are interpolated, and larger sizes use the fitted growth.
- **One-hot TSP:** the P1 anchors.
- **DLA cost:** the P1 runs with and without the DLA.

What to keep in mind:
- **A100:** the time is RTX ÷ 6 for GPU-sized runs. This is an *assumption*. The DLA itself runs on the CPU, so it gets
  no A100 speed-up.
- **Accuracy:** read the numbers as ±2×.
- **Early stops:** runs that reach their target stop earlier than the estimate.

`demo`, `learn` and `run` print the estimate first and do not start a run that would take too long or does not fit in
memory. Override with `--force`, or change the limit with `--max-time` (s):

| command | default `--max-time` |
|---|---|
| `demo`, `learn` | 1800 (30 min) |
| `run` | 3600 per run |

`run --dry-run` lists every run with its estimate.

## Run one method yourself (`hpcqc demo`)

Every registered method (families 0–4) has a small default problem, so each method can be run on its own and checked
from its own figure. There are two ways to use it:
- **to learn how a method runs**: `--no-dla` with `-v` / `-vv`. You see the step-by-step trace (chosen operator,
  gradients, energies, pruning and feedback decisions), and it is fast.
- **as in the real experiments**: with the DLA (the default). You see how the algebra expands step by step: panel (f)
  of the figure, and saturation vs convergence in panel (j).

```bash
hpcqc demo                                  # table: method, family, demo problem, what to look for
hpcqc demo adapt_qaoa --no-dla -vv          # learn: trace with candidate tables, no DLA
hpcqc demo adapt_qaoa                       # with the DLA: how the algebra grows
hpcqc demo random_adapt --seeds 0,1,2,3,4   # several seeds: median + band in every panel
hpcqc demo adapt_qaoa --problem maxcut8     # another preset (`hpcqc list presets`)
hpcqc demo adapt_vqe --set pool=qubit eps=1e-4   # change method parameters
hpcqc demo --family 2                       # every family-2 method, each in its own process
hpcqc demo --all --jobs 6 --timeout 600     # everything; a crash or hang in one method does not stop the others
hpcqc demo --plot-only                      # rebuild figures and the summary from the JSON on disk
```

Each method writes to `results/demo/<method>/` (`<method>__<preset>/` when `--problem` is given):
- `<method>.png`: the standard dashboard (see `hpcqc figures` below);
- the run JSON(s): the source of truth;
- `steps.csv` and `runs.csv`: the same runs flattened, i.e. the data behind the figure;
- `traces/*.log`: the step trace;
- `status.json`: the verdict;
- `stdout.log`: console output, in multi-method mode.

`results/demo/SUMMARY.md` and `results/demo/overview.png` collect all methods.

| verdict | meaning |
|---|---|
| **OK** | the target was reached |
| **RUNS** | the run finished and improved, but did not reach the target |
| **NO PROGRESS** | the energy did not go below the start (step 0) |
| **FAIL** | an exception, an adapter error or no JSON |
| **TIMEOUT** | the run hit `--timeout` (the whole process tree is stopped) |
| **SKIP** | the adapter is not installed, or the estimate is above `--max-time` |

`--device cpu` forces the CPU. For Family 4 it also sets the adapter's torch device.

## Figures from any set of runs (`hpcqc figures`, `hpcqc plot`, `hpcqc export`)

Each run writes one JSON, and that JSON is the source of truth. The figure commands first flatten the JSONs to rows
(the same columns as `export`, saved next to the figures) and then draw from those rows. So any number of result
directories or CSVs can go into one figure. An experiment can therefore be split up in any way and combined
afterwards, for example:
- shards of one config: `hpcqc run cfg.yaml --shard i/N`;
- laptop runs and A100 jobs;
- different days.

```bash
# 1. run in pieces, in parallel or on different machines
hpcqc run configs/thesis/e1.yaml --shard 1/4 --jobs 6        # ... up to --shard 4/4, here or on the A100 nodes
# 2. the standard figures of everything together (one dashboard per problem)
hpcqc figures results/e1_laptop results/e1_a100 --out figs/e1
hpcqc figures results/demo/adapt_qaoa results/demo/random_adapt results/demo/geo_adapt --out figs/maxcut6
# 3. a single metric, your choice of axes
hpcqc plot results/e1_laptop results/e1_a100 --x budget --logx --y r --group method,pool
# 4. or only the flat data, for pandas, Excel or your own scripts
hpcqc export results/e1_laptop results/e1_a100 --out e1_steps.csv          # one row per (run, step)
hpcqc export results/e1_laptop results/e1_a100 --runs --out e1_runs.csv    # one row per run (final values)
```

**The standard dashboard (`hpcqc figures`)** follows the thesis metric suite. It draws only the panels that have data:

| panel | metric | what is drawn |
|---|---|---|
| (a) | convergence | approximation ratio r per step (MaxCut, TSP), or \|E − E_exact\| (molecules and spins; chemical accuracy dotted) |
| (b) | convergence cost | the same against the measurement budget (spec 5.3 units, log axis) |
| (c) | energy | ⟨H⟩ per step, with the exact ground energy |
| (d), (d') | circuit cost | CNOTs per step (naive Pauli-gadget count, an uncompiled upper bound) and parameters |
| (e) | feasibility | P(feasible), constrained problems only |
| (f) | dim(DLA) | dim g_k per step; ▲ marks a lower bound where the closure hit its cap |
| (g) | metric rank | rank of the circuit's QFI (Fubini–Study) metric against the parameter count; the gap is the number of redundant parameters |
| (h) | selection signal | best \|g\| for ADAPT-type methods, β = −A for feedback methods, or the training curve of a Family 4 search |
| (i) | measurements to target | one dot per run; hollow means the target was never reached |
| (j) | dim g saturation vs convergence | per run, the step where the algebra stops growing against the step where the target is reached |
| (k) | gradient variance | when the runs logged it (E2) |

How runs are grouped and combined:
- Each group (default `method,pool`; change with `--group`) is drawn as the median over its runs (seeds or
  instances), with the 25–75 % range as a band.
- There is one dashboard per `--facet` value, which defaults to `problem`.
- `--where` filters runs: `col=a,b` keeps exact matches, `col~text` keeps values that contain the text.
- A run that has stopped keeps its last value, so curves don't drop out.

The flat columns, repeated on every row (`export`):
- run: `run_id`, `method`, `family`, `pool`, `seed`, `problem`, `kind`, `n_qubits`, `E_exact`, `device`;
- step: `step`, `E`, `budget`, `wall_s`, `n_params`, `n_layers`, `cnots`, `chosen`, `score_top`;
- algebra: `dla_dim`, `dla_status`, `dla_lower_bound`, `dla_block_size`, `dla_dim_block`;
- other: `metric_rank`, `reached`, `pruned`, `feedback_beta`;
- every solution metric, as `m_<name>`.

`runs.csv` holds one row per run:
- the target step and its budget;
- the final values;
- the step where dim g saturates.

## YAML

```yaml
name: example
seeds_policy: learn                 # learn (9000+) | calib (1090-1099) | test (>= 2000): the runner refuses other seeds
problems:                           # list values expand as a Cartesian product inside an entry
  - {type: maxcut, n: [6, 8], weighted: true, seeds: [9000, 9001]}
  - {preset: h4}
methods:
  - {name: qaoa, params: {p: [2, 4]}}
  - {name: adapt_qaoa, params: {pool: multi_qubit}}
  - {name: random_adapt, seeds: [0, 1, 2]}
  - {name: adapt_qaoa, label: adapt_symfilter, params: {pool_filter: auto}}
optimizers: [{name: bfgs, gtol: 1.0e-5, maxiter: 500}]     # also lbfgsb, cg, cobyla, nelder-mead, powell, adam, sgd, spsa
backend: {engine: numpy, device: auto}   # device cpu | gpu | auto; or {engine: pennylane, device: lightning.gpu, interface: jax}
budget: {B: null}                   # spec 5.3 cost units; null = log only
diagnostics:
  dla: {enabled: true, worker: true, time_cap_s: 30, wait_at_end_s: 60}
  metric_rank: true
trace: {verbosity: 1, file: true}
output: {dir: "results/{name}", plots: true}
```

Other features:
- **`blocks:`** replaces the top-level `problems`/`methods` with a list of separate products, for when the arms
  differ per problem family (see `configs/probe/p1.yaml`).
- **Compatibility:** pairs of an incompatible method and problem are skipped and listed by `--dry-run`. Unknown
  method parameters are an error at expansion time.
- **Run ids** have the form `{name}-{problem}-{method[params]}-{optimizer}-s{seed}`.

## Design in one paragraph

A method is a `Policy` with these hooks: `propose`, `score`, `select`, `accept`, `post_accept` and `done`. The loop
`policy.grow()` calls them, charges every circuit evaluation to a `BudgetCounter` (spec 5.3), sends each structural
change to the DLA tracker, and logs one record per step.

How the families map onto this:
- Static ansätze are policies that propose their whole circuit once.
- Family 1 and 2 methods are rule settings of one ADAPT core (`methods/grow/adapt.py`): selection, step rule,
  angle rule, pruning, saturation stop.
- Family 3 sets angles by feedback instead of an optimiser.
- Family 4 calls the official code through adapters and re-evaluates the returned circuit.

The engine is an exact statevector simulator (`sim/numpy_sv.py`) with adjoint gradients and one-pass candidate
gradients. The constraint-preserving TSP runs on the feasible subspace directly: vectors of length (n−1)!, one
amplitude per tour with city 0 fixed. PennyLane is the cross-check backend.

## GPU

- **Statevector engine:** `backend: {engine: numpy, device: cpu | gpu | auto}` (CLI `hpcqc learn --device`).
  The same engine code runs on numpy or CuPy arrays: generators dispatch on the array type, Pauli sums use one
  fused CUDA kernel (no per-term index arrays), non-commuting exponentials use a stepped Taylor series. `auto`
  uses the GPU from d = 2^15. Measured on the RTX 4070 Laptop (adjoint energy + gradient): 0.7× at 14 qubits,
  2× at 15, 5× at 16, 16× at 18, 21–23× at 20–22. Test N12 checks GPU = CPU on every generator kind. The run JSON
  records `backend.device_used`.
- **Family 4 adapters:** `device: cpu | gpu | auto` (method parameter, passed in `task.json`). The adapter venvs
  hold CUDA builds: torch 2.15 cu132 (RL-QAS, CRLQAS, TensorRL-QAS, QuantumNAS, GQE), `tensorflow[and-cuda]`
  (DQAS), `jax[cuda13]` (TensorRL warm start), `qiskit-aer-gpu` (EVQE, GPU from 14 qubits under `auto`) and
  CUDA-Q (GQE). `out.json` records the device used.
- **Not on the GPU:** the exact DLA (GF(p) arithmetic; the plan's rung R8 GPU kernel waits for the author's
  approval and is meant for the A100) and qulacs inside the RL codes (CPU build).

## Methods

`hpcqc list methods` prints the registry with references and code sources.

| family | methods (paper rule) | variants (earlier or spec rules) |
|---|---|---|
| 0 (controls) | `qaoa`, `qaoa_layerwise`, `hea_vqe`, `random_adapt` | |
| 1 (grow from a pool) | `adapt_vqe`, `adapt_qaoa`, `qubit_adapt`, `qeb_adapt`, `ceo_adapt`, `tetris_adapt`, `geo_adapt`, `dynamic_adapt_qaoa`, `ahwo_qaoa` | `ceo_adapt_ovp`, `geo_adapt_bfgs`, `geo_adapt_spec`, `geo_adapt_diag`, `ahwo_adapt_qaoa` |
| 1 (DLA in the loop) | | `adapt_dla_weight`, `adapt_algebra_aware`, `adapt_sat_reuse`, `adapt_sat_feedback` |
| 2 (grow and prune) | `pruned_adapt`, `ha_adapt`, `pect`, `quantum_dropout`, `vans` | `pruned_adapt_spec`, `ha_adapt_placeholder`, `algebraic_prune` |
| 3 (feedback) | `falqon`, `fqa`, `falqon_c`, `nova_adapt` | `fqa_multi` (App. B), `fqa_pool`, `nova_adapt_newton`, `nova_adapt_linesearch` |
| 4 (outer search, adapters) | `rl_qas`, `crlqas`, `tensorrl_qas`, `gqe`, `conditional_gqe`, `dqas`, `evqe`, `quantumnas` | |

Every reimplemented method was checked against its paper (2026-12-08). Its docstring cites the sections and
equations it implements, and `reports/FINDINGS.md` 3.6–3.7 lists the verdicts, the fixes and which name runs which rule.
`fqa` needs a driver-start preset (`h2d`, `h4d`, `hubbard2x2d`); `ahwo_qaoa` needs a feasible start (`tsp4xy`).

## The DLA logger

Dimensions are computed exactly. Nothing is computed in floating point.

- **Arithmetic:** over GF(p), p = 16 777 213, using float64 BLAS with a hi/lo split that keeps every partial sum
  exact. Generic weights become random integers, and two draws or a second prime must agree.
- **Single unit Pauli strings:** closed as a set of strings, incrementally.
- **Weighted Pauli sums:** closed as GF(p) Pauli sentences.
- **Elimination:** sparse fully reduced echelon over GF(p) by default. Closure bases are very sparse in the Pauli
  or matrix-entry basis (0.06% filled for heis8 / exchange). It falls back to exact dense BLAS reductions in
  batches of 512 when the rows fill in, and matrix closures use the sparse path only for d ≥ 64.
  `HPCQC_DLA_SPARSE=0` forces the dense path. Effect: heis8 / exchange D1 sequence 1989 s → 4.6 s.
- **String-closure upper bound:** a Pauli-sum algebra lies inside the Lie closure of all the strings of its
  generators, which is computed in milliseconds. The bound stops a closure early (`saturated`), and a timeout
  reports lower ≤ dim ≤ upper.
- **Closure:** incremental, bracketing only with the generators.
- **Smaller spaces:** where they apply, the closure runs on the TSP R-sectors, the molecular N/S_z sector, or the
  block reachable from the start state.
- **Known bounds:** u, su, so, the spin-flip bound and the ring/path formulas stop the closure early, with status
  `saturated`.
- **Worker process:** by default the closure runs in a worker process with a time cap. A timeout logs a lower
  bound and the run continues; late answers are patched into the JSON.

The frozen float closure of the earlier (seminar) code is in `diagnostics/dla/legacy_float.py`, for benchmark D1 only. See
`reports/d1_dla_before_after.md` for where it goes wrong.

Design decisions, measurements and how to reproduce them are logged in `reports/FINDINGS.md`. The benchmark
scripts are in `scripts/bench/` and their raw outputs in `reports/bench/`.

## Layout

```
hpcqc/       conventions, ir, generators, pools, problems/, sim/, policy, methods/, optim, budget,
             diagnostics/ (dla/, gradvar), logger, trace, monitor, runner, cli, plots, probe, report
configs/     learn/ (groups A–F), probe/ (P1, P3, P4), static/, thesis/ (E0–E3, later)
scripts/slurm/   run_array.sbatch (a YAML config as a job array), dla_scaling.sbatch
reports/     STATUS.md, d1_dla_before_after.md, feasibility.md (generated)
tests/       spec tests T1–T20, N1–N10 and N12 (GPU = CPU)
```
