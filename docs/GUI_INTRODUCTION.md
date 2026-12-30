# The program in the browser: a guide with pictures

This page takes you from an empty computer to your first comparison of five methods. It needs about 15 minutes, and most of that is the installation.

**Contents:** [Start](#1-start) · [The five pages](#2-the-five-pages) · [Your first benchmark](#3-your-first-benchmark) · [What the numbers mean](#4-what-the-numbers-mean) · [The budget](#5-how-the-budget-is-counted) · [Seeds](#6-seeds) · [Your own experiment](#7-your-own-experiment)

## 1. Start

You need [uv](https://docs.astral.sh/uv/) (the [README](../README.md#install-and-run) shows how to install it). Then:

```bash
git clone -b thesis https://github.com/ccanberry/school-hpcqc.git
cd school-hpcqc
uv sync                 # once: downloads Python and the packages
uv run hpcqc gui        # then open http://127.0.0.1:8765
```

Everything runs on your own computer. Keep the terminal open while you use the page.

## 2. The five pages

| Page | Question it answers |
|---|---|
| **New experiment** | What do I want to run? |
| **Experiments** | Which experiments exist, and are they done? |
| **Live** | What happens inside a run, step by step? |
| **Results** | Which numbers came out? |
| **Explore** | How do many runs compare in one picture? |

At the top right you see how busy the computer is. **Rest the mouse on almost anything, and a short explanation appears.**

## 3. Your first benchmark

Five methods get the same three graphs and the same budget. The task is **MaxCut**: divide the nodes of a graph into two groups so that the connections between the groups weigh as much as possible.

| Method | Idea in one sentence |
|---|---|
| `qaoa_layerwise` | QAOA: always the same layer, one more per step |
| `falqon` | no training: the slope of the energy sets the next angle |
| `adapt_qaoa` | tests a list of operators and adds the one with the largest slope |
| `tetris_adapt` | the same, but adds several operators at once |
| `random_adapt` | adds an operator by chance: the control |

### Step 1: open the example

Page **Experiments**, then **Example: which method is good at what?**

![The page Experiments](img/guide_1_experiments.png)

| Button | What it does |
|---|---|
| **run** (later **run again…**) | starts all runs of this file. Older results move to a folder `_deleted` |
| **look at it** | fills in the page *New experiment* from this file. Nothing starts |
| **results** | opens the runs on the page *Live* |
| **open folder…** | shows the experiments of another folder. Nothing is copied |

### Step 2: see how it is made

Press **look at it**. The page *New experiment* opens with everything filled in. An experiment has five steps, and **Next** leads through them.

![Step 1, the methods](img/guide_2_method.png)

| Step | What you choose |
|---|---|
| **1 Method** | one method, or several to compare. They are sorted by family |
| **2 Problem** | a molecule, a spin chain, a graph or a tour. Only problems that fit are shown |
| **3 Hyperparameters** | the knobs that are set before a run. Everything has a default, and you see where it comes from: *paper*, *authors' code* or *our choice* |
| **4 Run settings** | the name, what to measure, the simulator (our own or PennyLane), CPU or GPU, time limits |
| **5 Review & run** | every run with its estimated time, and the configuration file |

![Step 3, the hyperparameters](img/guide_3_hyperparameters.png)

![Step 5, the review](img/guide_4_review.png)

The estimate is the worst case. These 15 runs are done after a few seconds on a laptop.

### Step 3: run it and watch

Go back to **Experiments** and press **run**. The page **Live** opens. Press **add all** in the box *Runs in this folder* to see all runs in the graphs. **−** takes one out again.

![The page Live](img/guide_5_live.png)

- **Charts** at the top switches single graphs on and off.
- **Click on a run** to see its numbers in the boxes. *Step inspector*, further down, shows which operators were tested and which one won.
- **Left graph: quality against cost.** Far left is cheap, high up is good. FALQON (orange) is the cheapest.
- **Middle graph: quality against circuit size.** Now FALQON is the most expensive, with almost 3,000 CNOTs.

### Step 4: read the table

Page **Results**: type `small_benchmark` into the search field and **tick** the folder. For one row per method, switch **problem** and **pool** off at *group by*. The page warns you that every row now mixes three graphs. That is what we want here, because every method solved the same three.

![The page Results](img/guide_6_results.png)

Every value is the median of the three graphs. In brackets is the middle half.

| Method | Solved | Measured values | CNOTs |
|---|---|---|---|
| `tetris_adapt` | 3 of 3 | 1,380 | 64 |
| `adapt_qaoa` | 3 of 3 | 5,025 | 182 |
| `qaoa_layerwise` | 3 of 3 | 7,757 | 192 |
| `falqon` | 3 of 3 | **236** | 2,832 |
| `random_adapt` | 0 of 3 | 25,891 | 490 |

### Step 5: compare in one picture

Page **Explore** plots any number against any other. On the left, type `small_benchmark` into the search field and **tick** it. One line is one run:

![Explore after ticking the folder](img/guide_7_explore_start.png)

Now make it easier to read:

| Click | Why |
|---|---|
| **x axis:** *measurements (budget units)*, **y axis:** *approximation ratio r* | cost against quality |
| **log** next to *x axis* | the costs lie between 2 and 35,000 |
| ***median per colour*** | one line per method |
| **dot** all the way to the left | only lines |

![Explore with one line per method](img/guide_8_explore.png)

- **Top left is best:** a good answer for few measurements.
- **Legend:** a click hides or shows a method. *show all* and *hide all* do it for all of them.
- **Zoom:** draw a rectangle in the graph. Double click goes back.
- **Filter:** for example `method=falqon,adapt_qaoa`, or `run_id~s9100` for one graph.
- **CSV** and **PNG** save the numbers or the picture.

**What do we learn?** Choosing by slope beats choosing by chance. And the cheapest method to run, FALQON, has the largest circuit. Every advantage has a price.

**Careful:** this is a tour of the program and not a result. We picked three small graphs on which these methods work. To say which method is better you need many graphs, more sizes, and graphs that nobody picked.

## 4. What the numbers mean

| Box on *Live* | What it means |
|---|---|
| **step** | one more layer or operator, then all angles are trained again |
| **energy** | what the method makes as small as possible. E₀ is the exact lowest value |
| **r** | approximation ratio: average cut ÷ best cut. 1 is perfect |
| **\|err\|** | for molecules, in place of r: distance to the exact energy. The goal is 0.0016 Hartree (*chemical accuracy*) |
| **budget** | measured values so far. In brackets: the part for choosing an operator ("sel") |
| **params** | number of angles, and below it the CNOTs of the circuit |
| **dim g** | size of the Lie algebra: how many directions the operators can create together |
| **rank** | how many angles really move the state in a new direction |
| **time** | computing time, and why the run stopped |

**Three numbers matter most:** *r* says how good the answer is, *budget* what it costs to find it, and *CNOTs* how large the circuit is.

**When is a graph solved?** In this example, when at least 75 % of the shots give the best cut, or one within 1 % of it (`target: best_cut`). A high r alone is not enough, because r is an average. Without this line, a graph counts as solved from r = 0.95.

## 5. How the budget is counted

One **unit** is one measured energy: prepare the circuit, measure many shots, take the average. We do not count seconds, because seconds only measure the computer at hand.

| What the method does | Units | Why |
|---|---|---|
| measure the energy | **1** | one average |
| slope of one angle | **2** | parameter shift: measure with the angle a bit larger and a bit smaller |
| test one operator of the list | **2** | its slope at angle 0, so again two energies |
| one FALQON layer | **2** | one slope sets the next angle, no training |

For one rotation gate the parameter-shift rule is **slope = [E(θ + π/2) − E(θ − π/2)] ÷ 2**.

**Training:** each time the optimizer asks, it needs the energy and the slopes of all angles:

> **units = number of requests × (1 + 2 × number of angles)**

With 14 angles, one request costs 1 + 2 × 14 = 29 units.

**Why not backpropagation, as in a neural network?** Backpropagation stores every value on the way forward and walks back through them. A quantum computer cannot do that: a measurement destroys the state, and a state cannot be copied. So every slope needs its own measurements.

**The simulator** does not measure. It calculates energies and slopes exactly, once forward and once back through the circuit. The units are the price that a quantum computer would pay.

**One angle can belong to many gates,** for example in QAOA. We count 2 units per *angle*. The strict parameter-shift rule needs 2 per *gate*, so for QAOA our count is the cheap end.

## 6. Seeds

A **seed** is the number that starts the random generator. Same seed, same graph. So every method gets the same graphs, and everybody can repeat a run.

| Seed | What it decides |
|---|---|
| **Problem seed** | which graph (its edges and weights) |
| **Random seed** | the random choices inside a method, for example start angles. Without random choices, one is enough |

Whoever chooses the settings on the same graphs that count later has seen the exam before. So the program knows groups of problem seeds, and a configuration file can be limited to one of them:

| `seeds_policy` | Problem seeds | Used for |
|---|---|---|
| `calib` | 1090 to 1099 | choosing settings (homework) |
| `learn` | 9000 to 9999 | experiments that you may look at and learn from (practice exam) |
| `test` | 2000 to 2999 | one last check, with nothing changed after it (final exam) |

## 7. Your own experiment

1. **New experiment:** choose methods and a problem. *Build your own problem* sets size and seed.
2. **Run settings:** type a **new name**. The name is the result folder, and a new one keeps old results safe.
3. **Review & run:** press **Run experiment**.

**From a file:** *import YAML…* at the top right fills in all five steps. The same file runs in a terminal: `uv run hpcqc run FILE.yaml`.

**Your own collection:** make a folder `experiments/` next to `src/`, with one folder per experiment ([how it looks inside](../examples/experiments/README.md)), or open any other folder with **open folder…**.

**A method of your own:** step 1, **+ Import a method**. You can download a template there. [THE_CODE.md](THE_CODE.md#6-how-do-i-add-a-method) explains it.

**More:** every control of the page is in [gui.md](gui.md), every number in [metrics.md](metrics.md), every line of a configuration file in [configs.md](configs.md).
