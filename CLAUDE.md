# CLAUDE.md: orientation for agents working in this repository

## What this is

`hpcqc` is the experiment harness of Cansin Canberi's M.Sc. thesis at TUM CAPS, *The Algebraic Boundaries of
Geometric Growth*. It runs 25 variational methods from 4 families, static and adaptive, through one loop:
1. grow from a pool (ADAPT-VQE, ADAPT-QAOA, Geo-ADAPT, TETRIS, …);
2. grow and prune;
3. feedback (FALQON, FQA, NoVa);
4. outer search, run through the official codes under `adapters/`.

The problems are MaxCut, the TSP (feasible subspace and one-hot qubits), ring/path graphs, spin models and small
molecules. Every run uses an exact Lie-algebra (DLA) logger and hardware-equivalent budget accounting.

**Research questions** (`../experiments/EXPERIMENTS_SPEC.md`, the authoritative plan):
- RQ2: compare the methods across families under one measurement budget.
- RQ3: how the DLA of the growing ansatz relates to trainability.

**Current direction** (week of 2026-12-08):
- the cross-family benchmark (E1) is the backbone;
- the method contribution is a scale-free ADAPT that tells "converged" from "stalled". The gradient splits exactly
  as |g_j| = 2·ΔH·‖G_j‖·s_j (FINDINGS 3.12);
- the pool study is narrowed: a pool's algebra predicts the cost of random growth, not of gradient-selected growth
  (FINDINGS 3.8–3.9);
- logging dim(DLA) per step is a demoted, mostly negative result.

Status and plan: `reports/STATUS.md`, `reports/FINDINGS.md`, and the wrap-up document linked in STATUS.

## Environment (WSL2, 22 cores, 15 GB RAM, RTX 4070 8 GB)

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/hpcqc
uv run --no-sync hpcqc …                 # NEVER a plain `uv run`: it rebuilds a 4.9 GB .venv inside the repo on /mnt/c
uv run --no-sync pytest -q tests/unit    # about 40 s; tests/integration about 2.5 min
uvx ruff check src tests scripts         # line length 120
```

The repo sits on `/mnt/c` (NTFS), so many small files are slow. Results go to `results/`, which is gitignored.

## Layout (more in README.md and docs/architecture.md)

```
src/hpcqc/core/         generators (op_norm), policy + grow loop (ctx.optimize), optimisers, budget
src/hpcqc/sim/          statevector engines (numpy / CuPy), feasible-subspace TSP, PennyLane backend
src/hpcqc/dla/          exact Lie-algebra closure over GF(p): never floating-point ranks
src/hpcqc/problems/     problem builders + presets + pools (tsp.py has cost_scale)
src/hpcqc/methods/      catalog.py (every method); grow/adapt.py = AdaptPolicy, the shared ADAPT loop
src/hpcqc/diagnostics/  gradient variance, Lie-algebraic variance, stalls.py (wall classification)
src/hpcqc/experiments/  config, runner, logger, trace/teach, estimate, probes
src/hpcqc/analysis/     results/compare tables, figures;  src/hpcqc/gui/  the browser GUI
configs/probe/          probe configs P1–P8;  scripts/bench/  the scripts behind every FINDINGS number
reports/FINDINGS.md     every thesis-worthy finding: method, evidence, reproduction command (sections 1–8)
reports/STATUS.md       what works, what is open, what is running
docs/USER_GUIDE.md      how to run experiments (CLI + GUI)
```

Imports point downward only (`core` ← `problems` ← `methods` ← `experiments` ← `gui` ← `cli`), enforced by
`tests/unit/test_architecture.py`.

## Rules (from the author; follow them)

- **Ask before you:**
  - make any git commit, tag, push or merge (never push unless asked);
  - delete files;
  - change anything in the Thesis folder outside this repo (spec, chapters);
  - implement DLA rung R8 (GPU).
- **Seeds:**
  - learning runs use 9000+;
  - calibration uses 1090–1099;
  - pilot seeds 1000–1089 appear only in tests that reproduce the pilot;
  - **never touch test seeds ≥ 2000** (the frozen set) without the author's OK.
- **Never compute a Lie-algebra dimension in floating point** inside the harness. `qml.lie_closure` is allowed
  only as an external cross-check.
- **Implement methods from the paper PDFs** in `../Papers`, not from summaries, and say what was read. Where the
  paper and the plan disagree, follow the paper and record the difference in STATUS.
- **One JSON per run**; figures and tables are built from the JSON only.
- **Every thesis-worthy finding or run-based decision goes into `reports/FINDINGS.md`** with method, evidence and
  a reproduction command. Keep STATUS.md current.
- Standing OK: local experiments on calibration and learning seeds when the CPU or GPU is idle. A100 jobs are
  submitted by the author (`scripts/slurm/`).
- New method options keep their defaults at the published behaviour, so earlier results reproduce. Example: the
  stop rule is opt-in through `stop_rule: relative`, `gamma0_unit: dH0` and `opt_unit: dH0`.
- Report results as they are, including negative ones. A criterion that is revised after looking at data is
  recorded as revised (see the P8 replay script).

## Where to pick up

`reports/STATUS.md` (the latest section) lists what is running and what is next. In short:
1. test the relative stop rule under shot noise (the size ladder is done, FINDINGS 3.13);
2. get the advisor's decisions, then pre-register and start E0.

Done on 2026-12-09: the stall classification (3.10: 0 algebra walls, 2 pool walls in 518 runs), the variance
prediction and TSP-7 (3.11: the random-growth pool effect holds at 5–6 cities only), the size ladder (3.13).
