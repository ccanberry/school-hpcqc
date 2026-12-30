# Config reference

A config is a YAML file that says what to run. `hpcqc validate CONFIG` checks it, and `hpcqc run CONFIG` runs
it. Every key below is optional except `problems` and `methods` (or `blocks`). An unknown key, an unknown
method, method parameter, problem preset or problem parameter is an **error** with a suggestion for near
misses; nothing is silently ignored.

```yaml
name: pools_maxcut                 # results go to results/<name>/ (output.dir)
description: "city vs pos pool on feasible TSP"
seeds_policy: learn                # learn (9000-9999) | calib (1090-1099) | test (>= 2000) | null (no check)

problems:                          # list-valued fields expand (Cartesian product inside one entry)
  - {preset: maxcut6}                              # a named problem (`hpcqc list problems`)
  - {preset: h4, bond: 2.0}                        # a preset with a field changed
  - {type: maxcut, n: [6, 8], weighted: true, seeds: [9000, 9001]}   # 4 problems
  - {type: tsp, cities: 5, encoding: feasible, seed: 9101}

methods:                           # params: any parameter of the method (`hpcqc explain METHOD`); lists expand
  - {name: adapt_qaoa}
  - {name: adapt_qaoa, params: {pool: [city, pos], p_max: 30}}       # 2 method variants
  - {name: random_adapt, seeds: [0, 1, 2, 3, 4]}                     # 5 method seeds
  - {name: adapt_qaoa, label: adapt_symfilter, params: {pool_filter: auto}}   # label: its own name in results

optimizers:                        # one run per optimizer for methods that use one (not families 3 and 4)
  - {name: bfgs, gtol: 1.0e-5, maxiter: 500}       # bfgs lbfgsb cg cobyla nelder-mead powell adam sgd spsa

backend: {engine: numpy, device: auto, sequential: true}   # device cpu | gpu | auto (GPU from 2^15 amplitudes)
                                         # sequential: true (default) = GPU runs one after another (one card), CPU
                                         # runs in parallel up to --jobs (default 20); false = 2 GPU runs at a time
                                         # or {engine: pennylane, device: lightning.qubit}: PennyLane computes the whole run
                                         # (GUI: step 4, Simulator; not for tours with valid tours only)
budget: {B: null, max_wall_s: null}      # B: measurement units per run (null = log only); max_wall_s: time limit

diagnostics:
  dla:
    enabled: true          # exact dim of the dynamical Lie algebra after every structural change
    worker: true           # in a worker process with a time cap (the run never waits); false = in-process
    time_cap_s: 30         # per request; a timeout logs a lower bound and the run continues
    wait_at_end_s: 60      # wait this long at the end for late answers
    spaces: [auto]         # auto | full | feasible | sector:R+ | sector:NSz | block
    backend: auto          # auto: starts on the CPU and moves to the GPU when one step takes longer than 3 s, the
                           #       algebra fits on the card and no other run uses it; cpu: never; gpu: from the start
    dim_cap: 20000
    mem_cap_gb: 8
    draws: [0]             # generic-weight draws; [0, 1] checks that two draws agree
  metric_rank: true        # rank of the circuit's Fubini-Study metric per step
  monitor: {enabled: false, interval_s: 0.5}   # CPU / RAM / GPU sampling into the JSON
  noise:                   # run the finished circuit again with random errors (off: exact, noiseless standard)
    enabled: false
    p2: 1.0e-3             # error chance per CNOT (a random two-qubit Pauli error)
    p1: 1.0e-4             # the same per one-qubit gate (rz, s, z are free)
    readout: 1.0e-2        # chance that a qubit is read wrongly
    trajectories: 200      # simulated runs with at least one error
    every_step: false      # true: also after every step (steps[i].noise), not only final.noise
    time_cap_s: 60         # no new simulated runs after this time (the result says how many were done)
    seed: 0

trace: {verbosity: 1, file: true}        # 1 = a line per step, 2 = teaching narration, 3 = raw detail
output: {dir: "results/{name}", plots: true, partial: false, events: true}
                         # partial: also write <run>.json.partial after every step
                         # events: live/<run>.jsonl, one line per step (followed by `hpcqc gui`)
```

## Expansion

`runs = problems × methods (parameter combinations × seeds) × optimizers`. A (method, problem) pair the method
does not apply to is skipped and listed by `validate` and `run --dry-run`.

The run id is `{name}-{problem}-{method[non-seed params]}-{optimizer}-s{seed}`. It is the JSON file name and is
what `--resume` checks.

**Blocks.** When different problem families need different arms, use `blocks` instead of top-level
`problems`/`methods`. Each block expands on its own:

```yaml
blocks:
  - problems: [{preset: tsp4f}, {preset: tsp5f}]
    methods:  [{name: adapt_qaoa, params: {pool: [city, pos]}}]
  - problems: [{preset: h4}]
    methods:  [{name: adapt_vqe, params: {pool: [fermionic, qubit]}}]
```

## Overrides without editing

```bash
hpcqc run CONFIG --set diagnostics.dla.enabled=false budget.B=20000 trace.verbosity=2
hpcqc validate CONFIG --set output.dir=results/test_{name}
```

Values are read as YAML, so `false`, `1e-4`, `[city, pos]` and `null` work as written.

## Problems

`hpcqc list problems` lists the presets. The problem types and their fields:

| type | fields |
|---|---|
| `maxcut` | `n`, `graph` (3regular, connected, er, ring, path, complete, spin_glass), `weighted`, `seed`, `target` (`r`: average cut / best cut ≥ `target_r`; `best_cut`: a cut within 1 % of the best in at least the share `target_p` = 0.75 of the shots) |
| `tsp` | `cities`, `encoding` (feasible, onehot_penalty, onehot_ring_xy), `seed`, `penalty`, `target_p1`, `squared` |
| `ring`, `path` | `n`, `weighted`, `seed`, `target_r` |
| `tfim` (also `J`, `coupling` X or Z, `periodic`) | `n`, `h`, `start` |
| `heisenberg` | `n`, `delta`, `h` (field), `periodic`, `spread` (bonds of random strength), `start` |
| `hubbard` | `nx`, `ny`, `t`, `u`, `start` (neel, driver) |
| `molecule` | `name` (H2, H4, LiH, ...), `bond` / `geometry`, `start` (hf, driver), `target` (energy, state), `integrals` (folder with stored integrals; a config that names it can be repeated on another computer) |
| `qubo` | `n`, `density`, `single` (factor on the terms of single variables), `seed`, `target_p` |
| `mis`, `mis_qubo` | independent sets, with moves between allowed sets or with a penalty: `n`, `graph`, `p`, `seed`, `penalty`, `target_p` |
| `maxsat` | `n`, `clauses` (signed numbers from 1, as in a DIMACS file), `target_p` |
| `nae3sat` | `n`, `clauses`, `seed`, `target_p` |

All types accept `name` (a label for results) and `seed`. Deterministic problems ignore the seed.

## Seeds

`seeds_policy` protects the separation of instances: learning problems use 9000+, calibration 1090–1099, and the
thesis test set ≥ 2000. Seeds 1000–1089 are the pilot's and are not used. A problem seed outside the range is an
error. Presets carry their own seeds and are exempt.
