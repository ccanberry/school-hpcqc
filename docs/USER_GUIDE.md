# User guide: running experiments

For a first visit with pictures, read [GUI_INTRODUCTION.md](GUI_INTRODUCTION.md).

This page is the short path from "I want to run something" to results, in the browser and from the terminal. The
details live in [gui.md](gui.md), [workflow.md](workflow.md) and [configs.md](configs.md).

## 0. Once per terminal

```bash
cd school-hpcqc                            # the folder of the program
alias hpcqc='uv run hpcqc'                 # Linux, macOS; or type `uv run hpcqc ...` every time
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

- Pick the result folder at the top left. A link such as `http://127.0.0.1:8765/?dir=results/my_experiment#live`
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

### The page "Experiments" and a second opinion

- **One folder per experiment.** The page shows what is in the folder `experiments/`: each experiment is a folder with a `README.md` (its first heading is the
  title) and `configs/*.yaml`; its runs go to `results/` next to them. **run** starts a config as it is, **results** opens its runs in Live, **look at it** fills
  steps 1 to 4 of *New experiment* from the file.
- **You manage the files, the page only shows and runs them.** Add, rename and delete experiments and YAML files in your file browser (a click on the path below the list shows the folder there). The page
  reads the folder again when you come back to it. If you change a loaded config in the steps, your version becomes an experiment of your own in `results/`.
- **Your experiments are a folder of their own.** The program has none, only an example (`examples/experiments`). Make a folder `experiments/` next to it (git
  ignores it, so it can be a repository of its own), or choose a folder from anywhere: **open folder…** on
  the page, or `hpcqc gui --experiments DIR` (or `$HPCQC_EXPERIMENTS`). Nothing is copied; the page remembers the folder. Whoever gets
  the folder sees the same experiments and results. In the configs, `output: {dir: "experiments/<name>/results/{name}"}` means this folder.
- **A method of your own is a plugin.** *New experiment*, step 1, **Import a method**: choose a Python file (the same dialog has a template to start from), or in
  the terminal `hpcqc import-method my_method.py`. The file is checked and kept in `plugins/methods/`, which git ignores. A plugin can also be a folder there, with
  an `__init__.py`. `plugins/commands/` holds commands of your own. A plugin is a program: use only files that you trust. `hpcqc gui --no-plugins` starts without them.
- **Is the simulator right?** `hpcqc replay results/my_experiment --with qiskit,pennylane` computes every finished circuit again in Qiskit and PennyLane and compares
  energy, chance of the best answer and all slopes (setup: `adapters/replay/setup.sh`). It writes
  one row per run into the folder; with `--missing` it computes only runs without a row, or runs that changed since. For a large folder
  `hpcqc replay ... --missing --at-most 100` does the next 100 runs and stores them, so it can be repeated until nothing is left.

### Example: does growing pay off? (less than a minute)

1. **Experiments** → *Example: does growing pay off on a small graph?* → **run** next to `first_look`: QAOA with 1 to 3 layers against ADAPT-QAOA on a graph with 6 nodes.
2. **Live** opens with one coloured line per run. Compare in **Quality against measurement cost** (who reaches a good cut with fewest measurements) and
   **Quality against circuit CNOTs** (whose circuit is cheapest to run). Click a point to see that step in the inspector.
3. **Results** → tick `first_look` → **Compare** for the table.

To change something first, press **look at it**: it fills steps 1 to 4 of *New experiment*. **import YAML…** at the top of that page does the same with any YAML file; its
results always go to `results/<name>`.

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

## 3. An optional relative stop rule for ADAPT

Optional parameters of every ADAPT-type method. The defaults keep the published behaviour.

| parameter | values | what it does |
|---|---|---|
| `stop_rule` | `abs` (default) / `relative` | `relative`: stop "converged" when ΔH/ΔH0 < `stop_delta`, "stalled" when max visibility < `stop_tau` |
| `stop_delta` | e.g. `0.01` | share of the first step's energy spread |
| `stop_tau` | `0` to disable | keep at 0 for stopping. The visibility is logged either way, as `max_rel` in each step's selection |
| `gamma0_unit` | `abs` / `dH0` | ADAPT-QAOA trial angle measured in units of 1/ΔH0 (scale-free) |
| `opt_unit` | `H` / `dH0` | cost angles and the inner objective in units of ΔH0, so the BFGS tolerance becomes relative |

```bash
hpcqc try adapt_qaoa --problem tsp5f --set stop_rule=relative --set stop_delta=0.01 --set stop_tau=0 \
    --set gamma0_unit=dH0 --set opt_unit=dH0 --set gamma0=0.02 --set init_gamma=0.02 -v
```

## 4. On the A100 nodes

Use `scripts/slurm/run_array.sbatch` with `--shard`. Set the partition and account at the top of the script.
Results come back as JSON shards that `compare` reads together with the laptop runs.
