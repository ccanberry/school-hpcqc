# Workflow: from trying a method to a thesis experiment

The same code path serves learning and the thesis experiments. A `try` is a one-run experiment with its config
written for you, and `run` executes a YAML config with any number of runs. Every run writes one JSON file, and
everything afterwards (tables, figures, CSV) is read from those files. Learning results and thesis results can
therefore be compared directly.

```
  explain ──► try -vv ──► new ──► validate ──► run ──► results / compare ──► figures / plot / export
  (rule)     (one run,   (config  (typos,     (many    (console tables)      (PNG, CSV for your own
             step by     skeleton) runs list)  runs,                          analysis)
             step)                             JSON each)
```

Prefer the browser? `hpcqc gui` does every step below on one page, and shows the runs live
([gui.md](gui.md)).

## 1. Understand a method: `hpcqc explain`

```bash
hpcqc list methods                 # by family; [variant] marks spec / earlier / our rules
hpcqc explain geo_adapt            # rule, paper, parameters with defaults, how to try it
hpcqc explain geo_adapt --all      # also the parameters of rules this method does not use
```

The explanation is assembled from the code that runs. It uses the catalogue entry and the docstrings of exactly
the rules the method uses, and those docstrings state the paper's equations and sections. The text therefore
cannot drift from the implementation.

## 2. Watch it run: `hpcqc try`

```bash
hpcqc try adapt_qaoa                          # its demo problem (maxcut6), one line per step
hpcqc try adapt_qaoa -vv                      # teaching mode (below)
hpcqc try adapt_qaoa --problem maxcut8        # another preset (`hpcqc list problems`)
hpcqc try adapt_qaoa --problem-set n=10 seed=9003     # change problem fields
hpcqc try adapt_qaoa --set pool=x_single p_max=12     # change method parameters (`hpcqc explain`)
hpcqc try adapt_qaoa,random_adapt,geo_adapt   # several methods; ends with a comparison table
hpcqc try adapt_vqe:qubit                     # method:pool shorthand
hpcqc try falqon --no-dla                     # skip the Lie algebra for speed
```

Verbosity:

| flag | what you see |
|---|---|
| `-v` (default) | one line per step: operator added, best score and runner-up, energy, quality (r, P(opt), error), parameters, budget (selection share), dim g, metric rank |
| `-vv` | **teaching mode.** Before step 1: the problem, the method's rule (with its paper), the pool and how to read the lines. After every step, in plain words: how the candidates were scored, what was chosen and whether it was a near tie, what changed in the circuit (cost layer or not), what the optimiser did, how energy and quality moved (chemical accuracy, target), how the Lie algebra and the metric rank changed, and pruning or feedback decisions. At the end: the stop reason, explained. |
| `-vvv` | adds raw records: optimiser details, pruning records, feedback values, every candidate score, the most probable basis states |

The trace is also saved to `results/try/<name>/traces/*.log`. `try` refuses runs whose time estimate is above
`--max-time` (default 30 min); override with `--force`.

## 3. Turn it into an experiment: `hpcqc new`, `validate`, `run`

```bash
hpcqc new pools_maxcut --methods adapt_qaoa,random_adapt --problems maxcut6,maxcut8 --seeds 5
#   -> configs/pools_maxcut.yaml, commented; edit it (docs/configs.md has every key)
hpcqc validate configs/pools_maxcut.yaml      # every typo is an error with a suggestion; lists the runs
hpcqc run configs/pools_maxcut.yaml --dry-run # every run with its time estimate
hpcqc run configs/pools_maxcut.yaml --jobs 6  # results/pools_maxcut/*.json (+ traces/, figures/)
```

Useful `run` options:
- `--set dotted.key=value ...` overrides config values without editing the file, e.g.
  `--set diagnostics.dla.enabled=false budget.B=20000`.
- `--resume` skips runs whose JSON already exists, so a stopped experiment continues where it was.
- `--shard i/N` runs every N-th run starting at i. Shards are disjoint and together complete, so one config can
  be split over the laptop and the A100 nodes (`scripts/slurm/run_array.sbatch`) and the result directories read
  together afterwards.
- `--max-time S` skips runs estimated above S seconds unless `--force` is given.

Failed runs do not stop the others. Their tracebacks go to `results/<name>/errors.log`, and the exit status is 1.

**Thesis experiments.** E0–E3 are configs like any other (`configs/thesis/`). Use `seeds_policy: calib` or
`test` there. The runner refuses problem seeds outside the policy's range, which keeps learning, calibration and
test instances apart (the plan's seed rule).

## 4. Read the numbers: `hpcqc results`, `hpcqc compare`

```bash
hpcqc results results/pools_maxcut                         # one row per run
hpcqc results results/pools_maxcut --where method=adapt_qaoa --sort final_budget
hpcqc compare results/pools_maxcut                         # one row per problem x method (x pool)
hpcqc compare results/e1_laptop results/e1_a100 --by method,problem --csv e1.csv
```

`results` shows, per run: quality in the problem's own terms, steps, the step and budget at which the target was
first reached, total budget, parameters, CNOTs, dim g, metric rank, wall time and the stop reason. Quality is the
energy error in mHa for molecules (chemical accuracy 1.6), r and P(optimal) for cost problems, and P(feasible)
for constrained ones.

`compare` aggregates over seeds. It reports the number of runs, the share that reached the target, medians, and
[q25, q75] for the quality columns. `--where key=value[,value2]` or `key~substring` filters runs in both commands.
[docs/metrics.md](metrics.md) defines every column.

## 5. Figures and data for your own analysis

```bash
hpcqc figures results/pools_maxcut                        # the standard dashboard, one per problem
hpcqc figures results/e1_laptop results/e1_a100 --out figs/e1   # several directories combined
hpcqc plot results/pools_maxcut --x budget --logx --y r --group method,pool
hpcqc export results/pools_maxcut --out steps.csv         # one row per (run, step), for pandas / Excel
hpcqc export results/pools_maxcut --runs --out runs.csv   # one row per run (final values)
```

Standard dashboard panels (only those with data are drawn):

| panel | metric | drawn |
|---|---|---|
| (a) | convergence | r per step (MaxCut, TSP) or \|E − E_exact\| (molecules, spins; chemical accuracy dotted) |
| (b) | convergence cost | the same against the measurement budget (log) |
| (c) | energy | ⟨H⟩ per step with the exact ground energy |
| (d), (d′) | circuit cost | CNOTs on hardware (all-to-all, no routing) and parameters per step |
| (e) | feasibility | P(feasible), constrained problems only |
| (f) | dim(DLA) | dim g_k per step; ▲ marks a lower bound (capped closure) |
| (g) | metric rank | rank of the circuit's Fubini–Study metric against the parameter count |
| (h) | selection signal | best \|g\| (ADAPT), β = −A (feedback), training curve (Family 4) |
| (i) | measurements to target | one dot per run; hollow = target never reached |
| (j) | saturation vs convergence | step where dim g stops growing against the step where the target is reached |
| (k) | gradient variance | when the runs logged it (E2) |

Each group (default `method,pool`) is drawn as the median over its runs with the 25–75 % band, one dashboard per
`--facet` value (default `problem`). The plotted numbers are saved as CSV next to the figures.

## Before a big run: `hpcqc estimate`

```bash
hpcqc estimate adapt_qaoa --problem maxcut8
hpcqc estimate adapt_vqe,qubit_adapt --type molecule --size 16 --dla
hpcqc estimate --config configs/learn/group_B.yaml --jobs 6
hpcqc estimate --table [--dla]         # family x problem x size grid -> reports/generated/estimates*.md
```

Estimates come from runs measured on the laptop (the wall study and probe P1). The inputs are in
`reports/generated/walls*.json` and `reports/generated/estimate_calibration.json`.
- **A100.** The A100 time is the laptop time ÷ 6 for GPU-sized runs. This factor is an assumption, not a
  measurement.
- **Accuracy.** Read every value as ±2×. Runs that reach their target stop earlier than the estimate.

## Health check of every method: `hpcqc demo`

```bash
hpcqc demo                     # table: method, family, demo problem, what to look for
hpcqc demo --all --jobs 4      # every method in its own process; results/demo/SUMMARY.md + overview.png
hpcqc demo --family 2          # one family
```

| verdict | meaning |
|---|---|
| OK | the target was reached |
| RUNS | finished and improved, target not reached |
| NO PROGRESS | the energy did not go below the start |
| FAIL | exception, adapter error or no JSON |
| TIMEOUT | hit `--timeout` (the whole process tree is stopped) |
| SKIP | adapter not installed, or the estimate is above `--max-time` |
