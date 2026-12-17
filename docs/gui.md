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
on which resources, what to look at, then a review. The bar under the main menu ("Your experiment") summarises
the choices so far, with the run count and the time estimate once a method and a problem are chosen; it stays on
screen while you scroll, and a click on a field opens its step. Any step can be
reopened from the stepper at the top; Next is enabled once the step has what it needs.

![Step 1: method](img/gui_wizard_method.png)

| step | what you do | what it uses |
|---|---|---|
| 1 Method | tiles grouped by family, each with its type: **VQE** (ground-state energy: molecules, spin models), **QAOA** (combinatorial: MaxCut, TSP, rings / paths) or **VQE · QAOA** (our variants and controls, meant for both; `gui/server.py: method_task`); filter by type, by family, or search by name, paper or rule; "variants" also shows our variants of paper methods. Pick one method, or several to compare them on the same problems. Each picked method gets a card below with its parameters: changed values are highlighted and only they enter the config; a list sweeps (`[city, pos]`); "explain" opens the rule and the paper | the catalogue (`methods/catalog.py`) |
| 2 Problem | only the problems of the picked methods' type that every picked method can run on (a VQE method is not offered MaxCut, where it stops at step 0 from \|+⟩); "show all problems" shows the rest, dimmed with the reason ("other type" / "cannot run"). Tiles have readable names, the group chips count the problems, ★ marks a method's example problem, molecules show how correlated they are (HF weight in the exact ground state; "hard" below 0.6), and the builder opens on the matching VQE or QAOA card. Presets: MaxCut 6–20 nodes, TSP 4–10 cities (feasible) and 3–5 (one-hot), stretched molecules (FINDINGS 20). A custom problem of any type is under "custom". A list in a field (`seed: [1090, 1091]`) makes one problem per value | the presets, the problem builders' signatures, `/api/presets` (which methods fit which preset) |
| 3 Hyperparameters | one tab per picked method and one for the classical optimizer and the repeats. Every setting has a plain name, a sentence on what it does, its default, and where the default comes from: **paper**, **authors' code** or **our choice** (with the reason). Grouped by question: when it stops, how it chooses operators, how it removes them, how it sets the angles, the circuit, start values. Settings of rules a method does not use, or that do not matter for the problem, are hidden; "automatic" shows its value for the chosen problem. A thesis experiment that does not apply to the method, the problem or the other settings is greyed out with the reason (`SWITCHES`, `NOT_FOR`, `BLOCK` in `methods/hyper.py`). "Thesis experiments (not in the papers)" and "The method's own rules" are folded: changing them gives another method. `[0.1, 0.01]` makes one run per value. Everything at default needs no action | `methods/hyper.py` (names, texts, sources; `tests/unit/test_hyper.py` keeps it complete) |
| 4 Run settings | the time estimate (worst case, with and without dim(DLA)), the name (filled in from the choices; a warning if it exists), what to measure (dim(DLA) with its device and time limit, metric rank, computer load), the computer (automatic / CPU / GPU, runs at the same time, default 20, GPU runs one after another), limits per run (time, measurement budget). Long runs are started, not skipped: the estimate is shown before | `hpcqc estimate`, the config schema (`docs/configs.md`) |
| 5 Review & run | the validation result (same checks and messages as `hpcqc validate`) and the run list. "Run experiment" writes `configs/gui/<name>.yaml` and starts `hpcqc run` on it in its own process group; the same file reruns from a terminal. "YAML" shows the config the wizard produces; "edit YAML" switches to the text and "load a config…" opens any file in `configs/` (blocks and everything else included) | `experiments/config.py`, `experiments/runner.py` |

![Step 3: resources](img/gui_wizard_resources.png)

Which graphs are shown is chosen in Live (the chips above them).

![Step 4: plots and scope](img/gui_wizard_scope.png)

## Live

The page follows the event file every run writes (`results/<name>/live/<run_id>.jsonl`, one line per step). It
therefore also shows runs started from a terminal (`hpcqc run`, `hpcqc try`). Finished runs from before the GUI
are replayed from their JSON, without the narration.

Finished runs first arrive as light overviews: the chart numbers of at most 150 steps per run (always the first,
the last and the step that first reached the target). The selected run is then loaded in full (candidate scores,
narration, pictures). A large folder arrives in pieces ("loading 180 of 480…" above the run list). The overviews are
kept on disk, so a folder opens much faster the second time (see "Speed" below).

- **Plateaus** ("mark plateaus", on by default): flat stretches are marked in the quality and energy graphs, from
  logged numbers only (`plateaus` in `app.js`, tested in `tests/unit/test_gui_plateaus.py`). With several runs in the
  graphs, bands are drawn for the active run only; symbols for all.
  - *converged*, not marked: the energy spread ΔH is below 1 % of its start value (older runs without ΔH: within 0.1 %
    of the way from the start to the exact energy);
  - *flat*, light band: less than 1 % of the energy gained so far was gained over the last 3 steps;
  - *stuck*, ◆ and a darker band: at two rankings in a row, the best operator sees less than 1 % of the largest
    possible slope, |g|/(2ΔH‖G‖) (FINDINGS 3.12), while the run is not converged. These are the limits of the relative
    stop rule. Without that rule only max|g| is logged, so max|g|/(2ΔH) is used, which assumes ‖G‖ = 1 and can only
    overstate the share;
  - *stuck from the start*, ■: already at the first ranking. That is how a barren plateau shows up in a single run.
    A barren plateau proper is a statement about many random starts and growing qubit numbers, which one run cannot
    test. Later stops are local traps (FINDINGS 13), not barren plateaus.
- **Fixed circuits as baselines:** a static method (QAOA with fixed p, HEA-VQE, quantum dropout) builds and optimises
  its whole circuit in one step. In the per-step graphs it is drawn as a dashed level line over the steps of the
  growing methods; on the cost and CNOT axes it stays one point.
- **Optimizer per step:** the iterations of the classical optimizer inside each step (natural-gradient updates for
  Geo-ADAPT). ✕ where it hit its iteration limit or its line search failed (SciPy's message, shown on hover): a flat
  stretch with ✕ marks may be the optimizer giving up rather than a flat landscape.
- **In the graphs:** the runs drawn in the charts, from any folder. Each has its own colour, which is the key of every
  chart, and a **−** that takes it out. The run clicked last is the *active* run (blue frame): all detail panels show it.
  The box keeps its runs while you browse other folders; "clear" empties it (nothing is deleted).
- **Runs in this folder:** the folder chosen at the top. **+** adds a run to the graphs, a click adds it and makes it the
  active run, "add all" adds the folder. An experiment that is running puts its runs into the graphs by itself; of a
  finished folder only the first run is shown until you add more.
- **Job queue** (only while there is something in it): the running experiments and the dim(DLA) computations, running and
  waiting, with progress and stop / cancel.
  - *Experiments:* one at a time by default; "experiments at a time" raises it. While one runs, the Run button reads "Add
    to queue": the next one waits and starts by itself, "run it next" changes the order. Waiting experiments survive a
    restart of the GUI, but start only while the GUI server runs (the page itself may be closed).
  - *dim(DLA):* 4 runs at a time by default (1, 2, 4 or 8); 1 = one after another.
- **dim(DLA) afterwards:** "Run dim(DLA)" in the graphs box computes it for the finished runs there that do not have it;
  a right click on a run or a folder has "Run dim(DLA) now". No experiment is run again: the dim(DLA) graph switches
  itself on and fills step by step, and the values are stored in the run files (`hpcqc add-dla`, docs/dla.md).
- **Right-click:**
  - a run: add / remove, details, run dim(DLA), run again, open its folder, delete, and the method's paper, rules,
    parameters and code;
  - a folder (the folder list at the top of Live, the lists of Results and Explore): open, add all its runs, table in
    Results, file browser, copy the path, run dim(DLA), continue unfinished runs, run all again, delete;
  - a graph: save it.

  Deleted runs and folders, and the old results of "run again", move to `results/_deleted/`: move them back to restore
  them, empty that folder to free the space. What is still running cannot be deleted.
- **Saving graphs:** "Save graphs" puts all visible graphs into one picture; "save" on a graph, or a right click, gives a
  PNG, an SVG (vector graphic, for documents) or the numbers as CSV. Files go to `results/<experiment>/graphs/`, with
  white background, title and colour key. "Open folder" shows them.
- **Panels** (graphs box, job queue, run list, problem, step inspector, narration, circuit, machine) fold with ▾; the
  choice is remembered.
- **Quality shown as:** automatic (energy error for molecules and spin models, approximation ratio r for MaxCut and
  tours) or any logged metric (P(opt), P(feasible), leak, E, …).
- **Colours** are automatic: one per run up to 12 runs (after 8 they repeat with a dashed line), above that one per
  method.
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
- **Machine load:** the meters in the header. Click them for the last 5 minutes, every core, VRAM, GPU temperature and
  power, and the hpcqc processes.
- **Stop** ends the experiment's process group (all its runs). **log** shows the console output.

## Results

Tick result folders (any mix of experiments, laptop and A100 shards) and choose the grouping; the tables follow by
themselves (Compare reads the folders again; the filter applies with Enter):

- the comparison table is `hpcqc compare`: medians over seeds, with the middle half of the seeds [25 %, 75 %] for
  quality;
- the run table is `hpcqc results`;
- the page uses readable column names (steps to target = `hit@step`, cost to target = `hit@budget`, total cost =
  `budget`, …); hover a column name for its meaning;
- when the ticked runs solve different problems, a note above the table says so (a warning when "problem" is not in
  the grouping, because then each row mixes problems);
- both tables sort by clicking a column; the run table folds away with ▾.

Right-click a folder for its menu (the same in Live, Results and Explore; see "Right-click" above). "Open folder" shows
the folder with all experiments in the file browser.

"Make figures" draws the standard dashboards (`hpcqc figures`) and shows them. "Open in Live" replays one folder
step by step.

## Explore

Plot any logged metric against any other, from finished experiments. Nothing is computed again: the data are the
run JSONs (`hpcqc/analysis/explore.py`, `POST /api/explore`).

- **Experiments** (left): result folders as a tree (top folder → experiments), newest first, with run counts and
  age. Ticking one plots it at once; ticking several compares them (colour by *experiment* or
  *experiment · method*). The chosen folders and axes are remembered in the browser and come back when the page
  opens. Right-click a folder for its menu (open, run again, delete, …).
- **method**: *all methods (compare)* or one method (focus). With one method, *all metrics* draws one small chart per
  logged metric against the step, coloured by what differs between its runs (pool, problem, seed).
- **x / y**: each can hold several metrics; every (x, y) pair gets its own small chart on its own scale (never two
  units on one axis). x can also be a category (method, pool, experiment): with *per run* data that puts the final
  values of every method side by side, one dot per run and a bar at the median.
- **colour by** any category; the same value has the same colour in every chart. Click a legend entry to hide it.
- **filter**: `problem=maxcut6; seed=0,1; step>2; method~adapt` (`=` list, `~` contains, `>` `<` numbers).
- **median per colour**: at each x when x takes few values (steps), otherwise in 30 bins along x.
- CSV and PNG download what is shown. Hover a point for its run, step and values.

Metrics added for this view (logged per step from 2026-12-14; older runs simply lack them): `dH` (energy spread),
`s_chosen` and `sel_dH` (gradient split of the chosen operator, ADAPT-type), and the derived `dE`, `dH_rel`,
`sel_margin`, `redundant` (parameters − metric rank), `budget_sel_share`, `stop_class`.

## How it is built

```
hpcqc/gui/server.py     standard-library HTTP server + JSON API (catalog, explain, compat, yaml, validate, run,
                        stop, jobs, experiments, live, results, figures, system, explore, delete_experiment)
hpcqc/gui/system.py     machine sampler (psutil + nvidia-smi), 1 s
hpcqc/gui/static/       index.html, style.css, charts.js (small SVG charts), app.js, explorer.js (Explore tab)
hpcqc/experiments/live.py   the event stream every run writes (output.events, default on)
```

There are no new dependencies and no build step.

## Speed

The repository and `results/` sit on the Windows drive, where every file access is slow (about 0.5 ms per file
lookup, 2.5 ms per file read). What the GUI does about it:

- **Disk cache of parsed folders** (`hpcqc/analysis/cache.py`, in `~/.cache/hpcqc/analysis` or
  `$HPCQC_CACHE/analysis`): the step and run tables of each result folder, the packed Explore data and the Live
  overviews. A cache entry is used only while the name, time and size of every run file and the source of the code
  that built it are unchanged; the run JSONs stay the only source (deleting the cache loses nothing).
  `HPCQC_NO_ANALYSIS_CACHE=1` switches it off. `hpcqc figures` and `compare` use the same cache.
- **Explore** data are sent packed (numbers as base64 float32/float64, texts once with an index per row): 23 MB
  instead of 75 MB for 480 runs.
- **Live** sends finished runs as overviews (above), reads new files with 8 threads, and answers a large folder in
  pieces of about 2 s.
- **Folder list:** answered from the last scan at once and renewed in the background; opening Results, Explore or
  the Compare picker asks for a new scan right after, so a just-started experiment appears.
- **Polling:** Live once a second while something runs, every 5 s otherwise; the folder list every 8 s and only on
  Live and Results; nothing while the browser tab is hidden.
- Replies never contain NaN or inf (not JSON; one of them made the browser refuse the whole reply): they become null.

Waiting times measured in the browser on this laptop (`results/thesis`, before → after; "first" = nothing cached):

| | before | after, first | after, again |
|---|---|---|---|
| Open the page on Results (folder list) | 1.9 s | 0.9 s | 0.9 s |
| Live, e1_maxcut (480 runs) | 6.5 s | 2.4 s | 0.3 s |
| Live, e0_calibration (1 200 runs) | 15.7 s | about 10 s | 1.1–1.6 s |
| Selecting another run in Live | 0.1 s | 0.1 s | 0.1–0.3 s |
| Explore, e1_maxcut | 6.2 s | 7.4 s | 0.9 s |
| Explore, e0_calibration | 15.4 s | 15.7 s | 2.2 s |
| Results, e1_maxcut | 2.8 s | 3.4 s | 2.3 s |
| Results, e0_calibration | 5.8 s | 7.8 s | 3.8 s |

The first Explore / Results opening of a folder is not faster (it reads every file and then writes the cache); every
later opening is.

## Tests

`scripts/e2e.sh` runs the browser tests (`tests/e2e/`, Playwright in its own venv; screenshots and an HTML report in
`tests/e2e/artifacts/<test>/`). `test_new_features.py` covers the method-type problem filter, the dim(DLA) switch,
light Live runs, collapsible cards, delete, packed Explore data and, if present on the machine, the two largest result
folders. The server side is covered by `tests/integration/test_gui.py` and `test_explore.py`.
