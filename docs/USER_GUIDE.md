# User guide: running experiments

This page is the short path from "I want to run something" to results, in the browser and from the terminal. The
details live in [gui.md](gui.md), [workflow.md](workflow.md) and [configs.md](configs.md).

## 0. Once per terminal

```bash
cd ~/…/TUM/Thesis/school-hpcqc            # the repo, branch `thesis`
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/hpcqc
alias hpcqc='uv run --no-sync hpcqc'       # never a plain `uv run`: it rebuilds a 4.9 GB .venv inside the repo
hpcqc list methods                         # check that it works
```

## 1. In the browser

```bash
hpcqc gui          # then open http://127.0.0.1:8765 in any Windows browser
```

### Configure and run

The **New experiment** tab is a five-step wizard: method → problem → hyperparameters → run settings →
review & run.

![Step 1: method](img/gui_wizard_method.png)

1. **Method:** pick one or several methods from the tiles (filter by family or search). 
2. **Problem:** presets the picked methods can run on come first (maxcut6, tsp5f, h4, …); others are greyed out
   with the reason. "custom" adds any problem; a list in a field, such as `seed: [1090, 1091]`, makes one problem
   per value.
3. **Hyperparameters:** the knobs inside each method (when it stops, how it picks and removes operators, how it sets the
   angles), one tab per method, plus the classical optimizer and the repeats. Every default is marked: from the paper,
   from the authors' code, or our choice with the reason. You can skip this step: everything is at its default. Several
   values in one field, such as `[0.1, 0.01]`, make one run each.
4. **Run settings:** the time estimate, the name, what to measure (dim(DLA), metric rank), the computer (CPU / GPU, runs
   at the same time) and limits per run. dim(DLA) can also be computed afterwards (right-click the run in Live).
5. **Review & run:** the validation and the run list. **Run experiment** writes `configs/gui/<name>.yaml` and
   starts it. The same file reruns from a terminal.

### Watch it live

![Live view](img/gui_live.png)

- Pick the result folder at the top left. A link such as `http://127.0.0.1:8765/?dir=results/probe/p8_stoprule#live`
  opens a folder directly.
- **Charts:** quality per step and against the measurement budget, energy, dim of the Lie algebra, metric rank and
  CNOTs. Click a point to inspect that step.
- **Step inspector:** the scored candidates and the chosen one.
- **What the method is doing:** the method explains every step in words.
- **Machine:** CPU and GPU load.
- Runs started from a terminal show up here too.

### Compare

Under **Results**, tick folders and press **Compare**. This gives medians over seeds per problem and method, the
run table, and **Make figures**.

## 2. From the terminal

```bash
hpcqc explain adapt_qaoa                          # the rule, the paper, parameters and defaults
hpcqc try adapt_qaoa --problem tsp5f -vv          # one run with a step-by-step explanation
hpcqc new myexp --methods adapt_qaoa,random_adapt --problems maxcut6,maxcut8 --seeds 5   # a commented config
hpcqc validate configs/myexp.yaml                 # typos are errors with suggestions; shows the run list
hpcqc run configs/myexp.yaml --jobs 6             # one JSON per run in results/myexp/
hpcqc compare results/myexp                       # medians and IQR over seeds
hpcqc figures results/myexp                       # standard dashboards; `hpcqc export` gives CSV
```

Useful flags:
- `--set key=value` overrides a config value without editing the file;
- `--resume` skips finished runs, so an interrupted experiment can be continued;
- `--shard i/N` splits a run for the A100 array jobs (`scripts/slurm/`);
- `--dry-run` lists the runs without starting them.

Every command has `--help`.

## 3. The scale-free ADAPT stop rule (FINDINGS 3.12)

Optional parameters of every ADAPT-type method. The defaults keep the published behaviour.

| parameter | values | what it does |
|---|---|---|
| `stop_rule` | `abs` (default) / `relative` | `relative`: stop "converged" when ΔH/ΔH0 < `stop_delta`, "stalled" when max visibility < `stop_tau` |
| `stop_delta` | e.g. `0.01` | recommended value; works on all 7 calibration families |
| `stop_tau` | `0` to disable | keep at 0 for stopping. The visibility is logged either way, as `max_rel` in each step's selection |
| `gamma0_unit` | `abs` / `dH0` | ADAPT-QAOA trial angle measured in units of 1/ΔH0 (scale-free) |
| `opt_unit` | `H` / `dH0` | cost angles and the inner objective in units of ΔH0, so the BFGS tolerance becomes relative |

```bash
hpcqc try adapt_qaoa --problem tsp5f --set stop_rule=relative --set stop_delta=0.01 --set stop_tau=0 \
    --set gamma0_unit=dH0 --set opt_unit=dH0 --set gamma0=0.02 --set init_gamma=0.02 -v
```

## 4. Reproducing this week's probes

| probe | command | summary |
|---|---|---|
| P5 pools and ε | `hpcqc run configs/probe/p5_eps.yaml --jobs 6` | `scripts/bench/p5_eps_summary.py` |
| P6 selection vs pool | `hpcqc run configs/probe/p6_selection.yaml --jobs 6` | `scripts/bench/p6_selection_summary.py` |
| P7b TSP-7 | `hpcqc run configs/probe/p7b_tsp7.yaml --jobs 6` | `scripts/bench/p5_eps_summary.py --dir results/probe/p7b_tsp7` |
| P8, P8b stop rules | `hpcqc run configs/probe/p8_stoprule.yaml --jobs 10`, then `p8b_stoprule.yaml` | `scripts/bench/p8_stoprule_replay.py` |
| variance prediction | `scripts/bench/p5_variance_prediction.py predict …`, then `compare` | `reports/generated/varpred/` |
| stall classification | `scripts/bench/stall_diagnostic.py --jobs 16` | `reports/generated/stalls/` |

Run the Python scripts as `uv run --no-sync python scripts/bench/<script> …`.

## 5. On the A100 nodes

Use `scripts/slurm/run_array.sbatch` with `--shard`. Set the partition and account at the top of the script.
Results come back as JSON shards that `compare` reads together with the laptop runs. The author submits these
jobs.
