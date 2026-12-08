# The browser GUI: `hpcqc gui`

```bash
hpcqc gui              # then open http://127.0.0.1:8765 (Windows browsers reach WSL's localhost directly)
hpcqc gui --open       # also open the default browser
hpcqc gui --port 9000
```

The page is a front end to the same code the command line uses: no second implementation. It listens on
127.0.0.1 only. Runs started from the page keep running if the server is stopped.

## Configure

| panel | what you do | what it uses |
|---|---|---|
| 1 Problems | click presets, or add a custom problem of any type. "fields" edits a preset's fields; a list such as `[9000, 9001]` expands into several problems | the presets and the problem builders' signatures. Each problem is built once to show its size and E₀ and to filter the methods |
| 2 Methods | search by name, paper or rule; filter by family; "fits" hides methods that do not run on the chosen problems. Each selected method gets a card | the catalogue (`methods/catalog.py`) |
| method card | edit any parameter. Changed values are highlighted, and only they enter the config. A list sweeps a parameter (`[city, pos]`). "explain" opens the method's rule and paper (`hpcqc explain`) | the class defaults and the method's own settings (● marks parameters the method sets itself) |
| 3 Run settings | name, seed policy, optimizer, device (auto / cpu / gpu), parallel runs, budget, time limit, DLA and metric rank on or off | the config schema (`docs/configs.md`) |
| Validate | same checks and messages as `hpcqc validate`, plus the run list with the time estimate per run | `experiments/config.py`, `experiments/estimate.py` |
| Run | writes `configs/gui/<name>.yaml` and starts `hpcqc run` on it in its own process group. The same file reruns from a terminal | `experiments/runner.py` |
| Config | the YAML the form produces, live. "edit YAML" switches to the text; "load a config…" opens any file in `configs/` (blocks and everything else included) | |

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
