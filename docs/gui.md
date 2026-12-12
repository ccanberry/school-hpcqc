# The browser GUI: `hpcqc gui`

```bash
hpcqc gui              # then open http://127.0.0.1:8765 (Windows browsers reach WSL's localhost directly)
hpcqc gui --open       # also open the default browser
hpcqc gui --port 9000
```

The page is a front end to the same code the command line uses: no second implementation. It listens on
127.0.0.1 only. Runs started from the page keep running if the server is stopped.

## New experiment (a five-step wizard)

The page walks through one decision per step, in the order you think about an experiment: what to run, on what,
on which resources, what to look at, then a review. The panel on the right ("Your experiment") summarises the
choices so far, with the run count and the time estimate once a method and a problem are chosen. Any step can be
reopened from the stepper at the top; Next is enabled once the step has what it needs.

![Step 1: method](img/gui_wizard_method.png)

| step | what you do | what it uses |
|---|---|---|
| 1 Method | tiles grouped by family; filter by family or search by name, paper or rule; "variants" also shows our variants of paper methods. Pick one method, or several to compare them on the same problems. Each picked method gets a card below with its parameters: changed values are highlighted and only they enter the config; a list sweeps (`[city, pos]`); "explain" opens the rule and the paper | the catalogue (`methods/catalog.py`) |
| 2 Problem | problem kinds (MaxCut, TSP, chains, spin, molecules); presets the picked methods can run on come first, the others are greyed out with the reason; "show all" lifts the filter. A custom problem of any type is under "custom". A list in a field (`seed: [1090, 1091]`) makes one problem per value | the presets, the problem builders' signatures, `/api/presets` (which methods fit which preset) |
| 3 Resources | device (auto / cpu / gpu), parallel runs (slider, with this machine's cores, memory and GPU shown), budget B and time limit per run, optimiser, method seeds, seed policy, resume / force. A live estimate (runs, single-core time, wall time with the chosen parallelism) updates as you change them | `experiments/estimate.py` through `/api/validate` |
| 4 Plots & scope | which live charts to show (quality, budget, energy, DLA, metric rank, CNOTs), the headline metric, DLA and metric rank on or off (a chart that needs one switches it on), resource monitor, run name and output folder, plots at the end | the config schema (`docs/configs.md`) |
| 5 Review & run | the validation result (same checks and messages as `hpcqc validate`) and the run list. "Run experiment" writes `configs/gui/<name>.yaml` and starts `hpcqc run` on it in its own process group; the same file reruns from a terminal. "YAML" shows the config the wizard produces; "edit YAML" switches to the text and "load a config…" opens any file in `configs/` (blocks and everything else included) | `experiments/config.py`, `experiments/runner.py` |

![Step 3: resources](img/gui_wizard_resources.png)

The chart choice of step 4 carries over to the Live view (chips above the charts switch them on and off there).

![Step 4: plots and scope](img/gui_wizard_scope.png)

## Live

The page follows the event file every run writes (`results/<name>/live/<run_id>.jsonl`, one line per step). It
therefore also shows runs started from a terminal (`hpcqc run`, `hpcqc try`). Finished runs from before the GUI
are replayed from their JSON, without the narration.

- **Runs:** status (running, done, ✓ target, stopped, error), step, current quality. Click a run to focus it.
  Click its colour square to hide it in the charts.
- **Problem:** the charts show one problem at a time, because they share one axis. "auto" follows the selected
  run; "all problems" overlays everything.
- **Quality:** auto (r where defined, else |error|) or any logged metric (r, P(opt), P(feasible), leak, E, …).
- **Colour by:** method (seeds share a colour) or run.
- **Charts:**
  - quality per step and against the measurement budget;
  - energy with E₀;
  - dim of the Lie algebra (▲ marks a lower bound);
  - metric rank against the number of parameters;
  - CNOTs.

  Hover for values. Click a point to inspect that step.
- **Step inspector:** the top candidates and their scores (the chosen one highlighted), the optimiser's work,
  pruning and feedback decisions, and the algebra. The slider steps through the run; "follow" sticks to the
  newest step.
- **What the method is doing:** the teaching narration (the same text as `-vv`):
  - before step 1: the method's rule with its paper, the problem and the pool;
  - after every step: what was scored and chosen, what changed, and what it did to the energy, the quality and
    the algebra;
  - at the end: the stop reason in words.
- **Circuit:** the operators in the order they were added. Cost layers are amber; pruned operators are struck
  through.
- **Machine:** CPU and GPU utilisation over the last 5 minutes, per-core load, VRAM, GPU temperature and power.
  The meters in the header show the same at all times. Click them for the hpcqc processes (from the page or a
  terminal) with their CPU and RAM.
- **Stop** ends the experiment's process group (all its runs). **log** shows the console output.

## Results

Tick result folders (any mix of experiments, laptop and A100 shards), choose the grouping, and press Compare:

- the comparison table is `hpcqc compare`: medians over seeds, with [q25, q75] for quality;
- the run table is `hpcqc results`;
- both tables sort by clicking a column.

"Make figures" draws the standard dashboards (`hpcqc figures`) and shows them. "Open in Live" replays one folder
step by step.

## How it is built

```
hpcqc/gui/server.py     standard-library HTTP server + JSON API (catalog, explain, compat, yaml, validate, run,
                        stop, jobs, experiments, live, results, figures, system)
hpcqc/gui/system.py     machine sampler (psutil + nvidia-smi), 1 s
hpcqc/gui/static/       index.html, style.css, charts.js (small SVG charts), app.js
hpcqc/experiments/live.py   the event stream every run writes (output.events, default on)
```

There are no new dependencies and no build step. The page polls once a second.
