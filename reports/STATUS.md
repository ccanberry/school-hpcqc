# STATUS (branch `refactor`, from `thesis` 7e1f859)

Last update: 2026-12-08 (repository refactor). Kept up to date during the plan stages (plan Section 1, rule 6).

## Decisions taken while implementing

- **The seminar code is only a template.** The author confirmed (2026-12-07) that nothing has to match the
  seminar behaviour; the only idea kept is "experiments configured by YAML in one harness". Consequences:
  - Plan stage 1d (seminar parity) and test N11 are dropped (N11 deleted).
  - Seminar-driven pieces removed or renamed: the TSP `legacy` encoding is now `onehot_full` (distances from
    `coords_distances`); `adapt_exchange` and `adapt_exchange_dla` are deleted (they were `adapt_vqe` /
    `adapt_dla_weight` with the exchange pool); the QAOA default init is `linear_ramp`.
  - D1 uses each problem's own start state (HF for molecules, the preset start for spin models, |+>^n for MaxCut),
    not the seminar's |+>^n everywhere. It compares the frozen float closure with the exact tracker on the
    generator sequences ADAPT actually selects.
- **YAML `blocks:`** (runner): one config can hold several problems x methods products. This is needed for E1,
  where the arms differ per problem family. A method entry's `label` replaces only the method name in the run id;
  the parameters are still appended.
- **P4(d) saturation stop** implemented as `sat_stop` in the ADAPT core, with two registered variants:
  - `adapt_sat_reuse`: skip pool scans for q steps and add the next operators of the last ranking;
  - `adapt_sat_feedback`: switch to FALQON-type feedback layers on the selected operators, with up to
    `sat_fb_max` cheap layers beyond p_max.
- **`pool_filter: auto`**: R symmetry on the feasible TSP, N/S_z on molecules, global spin flip on MaxCut and
  chains.

## What works (verified)

- Engine: tests N1, N2, T1, T9, T20 pass. T20 tolerance is 1e-7, because Brillouin's theorem only holds to
  HF-convergence accuracy (singles gradients ~2e-9).
- Exact DLA:
  - every checked value of spec 8.1 (T4) matches, including TSP 4/5, the squared-distance variant, ring/path
    tables and growth, MaxCut-6 prism growth, the molecular sectors and blocks, and the H4 qubit pool
    8064 / 64 / 2016;
  - N3–N6, N8, N9 pass;
  - `hpcqc dla` and `hpcqc dla-scaling` work (smoke: TSP 4/5, ring 4/6, H4).
- Methods: T10–T15, T17, T18, N7 and ADAPT-VQE on H2 pass. Pilot molecule reproduction:
  - H4 fermionic: chemical accuracy at step 10, convergence at 19, block 20/190, sector 310;
  - H4 qubit: chemical accuracy at step 14, convergence at 30 (pilot 29), block 32/496;
  - LiH fermionic 4/10, block 11/55; LiH qubit 4/19, block 64/2016.
- Gradient variance (spec 8.3, `diagnostics/gradvar.py`): the city/pos normalised variance ratio is 1.7–2.9 at
  4 and 5 cities (d = 4, 16), consistent with the pilot (≈ 2, range 1.2–2.6).

## Findings so far (details in reports/generated/d1_dla_before_after.md and reports/generated/feasibility.md)

- **D1, float closure is wrong with generic weights.** Weighted MaxCut-6 ADAPT-QAOA: {H_C, Z2Y3} gives a legacy
  dim of 14, but the exact dim is 13.
- **D1, `dla_weight` with the legacy closure scores mostly partial counts.** In one selection step (149
  candidates, 1.5 s cap each), 98 legacy closures timed out and 13 of 149 Δdim values were wrong. The exact
  `delta(mode="full")` is correct but took 282 s for the step. DLA-aware selection must use `membership` /
  `one_bracket` (cheap lower bounds) or a smaller space.
- **P1 (partial):** inline exact DLA dominates wall time on MaxCut. For example, MaxCut-8 ADAPT-QAOA takes 242 s
  wall, of which 241 s is DLA. The optimisation alone is seconds. E1 should run the DLA only where E2 needs it
  (spec: MaxCut n = 6, preserving TSP 4/5) or in worker mode.
- **ADAPT-QAOA on `maxcut6` (seed 9000)** stops at a stationary point after 4 layers: r = 0.984, p_opt = 0.5,
  max|g| < 1e-3. Zhu 2022 expects the exact solution in about 3 layers. On calibration seeds 1090/1091 it
  reaches r = 1.0. To check in E0(c): eps, gamma0, and whether Zhu's instances avoid this degeneracy.
- **The algebra saturates before the energy converges** on ring6 with P_X: dim = 132 = 2n(2n−1) at step 6, while
  r = 0.79.

## Paper check of the reimplemented methods (check 2026-12-08 afternoon, fixes 2026-12-08 evening; FINDINGS 3.6, 3.7)

Each paper method now has the paper's name; the previous rule is kept as a named variant. The demo result is the
`hpcqc demo <method> --fresh` rerun after the fix (default demo problem, DLA on).

| method (paper rule) | was | fixed to | old rule kept as | demo after the fix |
|---|---|---|---|---|
| ceo_adapt | **bug** (0 CEOs) | OVP-CEOs over all orbitals + single QEs; MVP-CEO when > 1 QE has a nonzero gradient (CEO-ADAPT-VQE*) | `ceo_adapt_ovp` (OVP only) | H4: target at step 8 (adapt_vqe: 10) |
| qeb_adapt | minor | pool = all 238 QEs (`qeb_all`) | pool `qeb` | H4: target at step 10 |
| falqon_c | differs | cost-only layer, feedback on L = H_c + γ H_pen, one controller per qubit, K = 1, Δt = 0.02 | — | tsp4p: monotone, r 0.982, feasible 0.071 |
| nova_adapt | differs | η = −γ dE/dθ, γ = 1 | `nova_adapt_linesearch` (exact 1-D) | H4: target at step 43; Newton (`nova_adapt_newton`) 33; line search 32 |
| dynamic_adapt_qaoa | differs | B/C/D test (Alg. 1), re-score at γ = ±0.1 | — | maxcut6: same E as adapt_qaoa, 0 cost layers, 4 vs 8 parameters |
| pruned_adapt | differs | decision factor e^{−10 i/N}/θ_i², τ = 0.1·mean(last 4), no undo, stop criteria 1 and 3 (3 generalised to cycles) | `pruned_adapt_spec` (spec 7; P1/P4 use it) | H4: target at step 10, stops on a cycle |
| ha_adapt | differs | 1-D sub-Hamiltonian VQE, score \|h_i sin 2θ*_i\|, ‖θ*‖ stop, adaptive-tol pruning | `ha_adapt_placeholder` | H4: target at step 11, error 7e-11 |
| fqa | differs | single driver H₁ (molecules) or T (Hubbard), driver ground-state start (`h2d`, `h4d`, `hubbard2x2d`), Δt = 0.01 | `fqa_pool` (one β per pool operator); App. B groups = `fqa_multi` | h4d 2000 layers: error 0.33 Ha (slow); hubbard2x2d `fqa_multi`: 1.1e-2 |
| ahwo_qaoa | differs | multi-angle fixed-p QAOA, mixer sum grows by Hamming-weight operators, energy selection | `ahwo_adapt_qaoa` | tsp4xy: feasible 1, optimal tour at step 2 |
| pect | differs | adaptive threshold H, per-layer proportional regrowth, start uniform in [−0.1, 0.1], oscillation stop | — | H4: error 7.7e-3 (was 1.5e-2) |
| vans | differs | qvans rules r1–r5 (r5 = ZXZ compile), rule-6 removals, relative acceptance 1 %, return to best | — | TFIM-4: error 1.3e-4 (was 5.1e-2) |
| geo_adapt | differs | pinv(F), stop on √(gᵀF⁻¹g), skip a repeated operator, QNGD inner loop | `geo_adapt_spec` (spec 7: ridge 1e-3, max\|ν\| stop, BFGS); `geo_adapt_bfgs` | H4: target at step 15; maxcut6: r 1.000, p_opt 0.99 |
| quantum_dropout | minor | R = 50 % of the compatible clauses (not violated by the 4 lowest excited states) | — | maxcut6: r 0.857 (fixed p = 4) |
| qubit_minimal pool | missing | Tang {G_j}, completeness = transitive on the real sphere (test) | — | — |
| adapt_qaoa / adapt_vqe pools | minor | optional `multi_qubit_z2` (Zhu) and `fermionic_gen` (Grimsley) pools; spec pools stay the default | — | — |
| Hubbard 2x2 | fixed | E0 = the minimum in the start state's sector (was the full-space minimum) | — | — |
| qubit_adapt, tetris_adapt, falqon | match | — | — | — |

Found by the reruns (FINDINGS 3.7): the AHWO cost terms and the molecular H / H₁ were rejected by the exact DLA
(real coefficients); fixed with value-keyed generic weights. Geo-ADAPT with BFGS deadlocked on a repeated
zero-gradient operator; it now stops ("stalled").

## Since the last update (2026-12-07 evening)

- **Thesis log:** `reports/FINDINGS.md` holds the design decisions, measurements and decision log (with
  reproduction commands); `scripts/bench/` + `reports/generated/bench/` hold the benchmark scripts and their raw outputs.
- **GPU statevector engine:** `backend.device: cpu | gpu | auto`, using CuPy. Test N12 checks GPU = CPU. `auto`
  switches from 2^15.
- **DLA:**
  - sparse exact elimination by default (Pauli sentences; matrices for d ≥ 64);
  - string-closure upper bound;
  - incremental string closure and block algebra;
  - P2 rung RS;
  - heis8 / exchange D1 sequence: 1989 s → 4.6 s.
- **Metric rank:** incremental forward-mode tangents. The FALQON test went from 55 s to 3 s, and the fast suite
  runs in 38 s.
- **Adapters:**
  - CUDA builds everywhere, with a `device` option;
  - TensorRL-QAS finished (h2 error 3e-5 Ha);
  - the RL adapters stop exactly at the budget;
  - Conditional-GQE adapter written and its environment verified, but the pretrained model must be downloaded by
    hand: Zenodo returns 403 to this machine. See `adapters/conditional_gqe/README.md`.
- **P1:** v1 stopped at 121/132 (the inline DLA wall) and archived. It is being rerun with the current code.
- **Tests:** slow tests are deselected by default (`-m slow` runs them). The N10 adapter tests are slow.

## 2026-12-08 night

- **P3 done** (54 runs; `reports/generated/probe_p3.json`); the feasibility report shows pooled and within-size correlations.
- **Conditional-GQE runs end to end** with both published checkpoints (`checkpoint: general | finetuned`); both
  solve maxcut6 exactly with 2000 samples in about 90 s on the GPU.
- **Wall study (author's request):** `scripts/bench/walls.py` grows the size per method with a 15-min CPU / 10-min GPU cap per run
  (lanes maxcut, molecule, tsp, search) and `scripts/bench/walls_report.py` fits time vs size, time per round and
  memory per amplitude, and extrapolates to the laptop's and an A100's limits → `reports/generated/walls.md`,
  `reports/generated/walls/*.png|pdf`. Runner support: `budget.max_wall_s` (stop_reason `time_limit`) and
  `output.partial` (`<run>.json.partial` after each step).
- New molecules for the ladder: H6 (12 qubits), BeH2 (14), H8 (16); molecule run ids include the molecule name.

## 2026-12-08 morning

- **Wall study done** (02:47–06:50, 179 runs; FINDINGS Section 4.1, `reports/generated/walls.md`, feasibility Section 6b).
  - The laptop reaches MaxCut 18 q (ADAPT-QAOA family ≤ 2 min, target in ≈ 10 s), H8 16 q (only FQA meets
    chemical accuracy in 10 min), feasible TSP 8–9 cities.
  - Most walls are set by the ADAPT stop rule (runs go on long after the target), not by the size.
  - Geo-ADAPT with the full metric is the only memory wall: 16 q on 8 GB, 20 q on 80 GB.
  - A100 (assumed 6×): about +2.6 qubits at equal time; no help for feasible TSP (factorial growth).
  - Report models revised (P26): fixed-rounds fits, overhead + c·d, capped runs as lower bounds, time to target.
- **P2:** ring, path, MaxCut and molecule families done. TSP is running after P1 without the DLA (chain in the
  background).
- **Ragone check** (FINDINGS 3.2) and **P4** (3.3) done.

## 2026-12-08 late morning: run each method yourself

- New commands:
  - `hpcqc demo` runs any method on its own small default problem and writes a six-panel figure plus a verdict
    (`--all`, `--family F`, `--seeds`, `--problem`, `--set`);
  - `hpcqc export` flattens run JSONs to CSV;
  - `hpcqc plot` merges result directories or CSVs into one figure, showing the median and band over seeds.
  - README sections: "Run one method yourself" and "Combine runs from anywhere".
- Demo batch (FINDINGS 3.4): 36 methods.
  - 26 reach their target, 4 improve without reaching it, 2 make no progress (CRL-QAS and EVQE return the HF
    circuit).
  - 4 Family 4 searches need more than 10 min on the CPU; they are being rerun with a 40 min limit.
- Bugs found and fixed:
  - NoVa angle on molecules;
  - DLA worker trial copy;
  - VAns blocks (now ported from qvans);
  - AHWO start state;
  - 10–35 s start-up spent importing PennyLane.
- New tests: `tests/integration/test_demo.py`, `test_nova_angle.py`, `test_export_plot.py`.
- The wall-study NoVa molecule row is invalid and needs a rerun. H4/H6 can run on the CPU; H8 needs the GPU.
- **GPU hung since about 07:05** (`cudaErrorUnknown` in two P1 runs; a one-line CuPy test does not return in
  60 s). The 5 remaining 16-qubit one-hot TSP-5 P1 runs are stuck, use one core each, and hold 7.6 GB of GPU
  memory. Needs `wsl --shutdown` (author) after the stuck job is stopped.

## 2026-12-08 midday: estimates, dashboards, CNOT counts

- `hpcqc estimate`: time and memory on the laptop and the A100, with and without the DLA, from the measured wall
  study.
  - Tables: `reports/generated/estimates.md` and `reports/generated/estimates_dla.md`.
  - `demo` / `learn` / `run` refuse runs over `--max-time` or over the memory unless `--force`; `run --dry-run`
    lists the estimates.
- `hpcqc figures`: the metric dashboard from any set of runs (directories or CSVs), median and band over seeds.
  The demo figures use it too.
- CNOT count logged per step (`cnots`).
- README: "Before you start a run", "Run one method yourself", "Figures from any set of runs".
- Tests: `test_estimate.py` added; `test_export_plot.py` now also covers the dashboard and the CNOT column.
- The demos run before midday have no CNOT column: rerun them with `hpcqc demo --all` once the GPU is reset.

## 2026-12-08 afternoon: repository refactor (branch `refactor`, not committed yet; FINDINGS 1.6, P42–P44)

- **Layout.**
  - The package lives in `src/hpcqc/`, in layers: `core`, `sim`, `dla`, `problems`, `diagnostics`, `methods`,
    `analysis`, `experiments`, `cli`.
  - `tests/unit/test_architecture.py` keeps imports pointing downward.
  - Tests are split into `tests/unit/` and `tests/integration/`.
  - Machine-written reports moved to `reports/generated/`.
- **One catalogue.** Every method is one entry in `src/hpcqc/methods/catalog.py`.
- **Commands.**
  - `explain` shows the rule from the docstrings of the rules the method uses.
  - `try` (alias `learn`) uses the same runner as `run`.
  - `new` writes a commented starting config.
  - `validate` reports every error with suggestions.
  - `run --set` overrides config keys.
  - `results` and `compare` turn the run JSONs into tables.
- **Teaching mode.** `-vv` prints an intro and a plain-words narration after every step, and `-vvv` the raw
  records.
- **Tooling:** ruff, Makefile, pre-commit, GitHub Actions CI, the `dev` extra.
- **Docs:** README (entry point), and `docs/` workflow, configs, metrics, methods, architecture, dla.
- **Regression check:** 20 demos bit-identical before and after (`scripts/bench/refactor_regression.py`).
- **Fixed on the way:** test T5 scanned nothing after the move; it is now guarded.

## 2026-12-08 evening: browser GUI (`hpcqc gui`, branch `refactor`, not committed; FINDINGS P45, docs/gui.md)

- **Configure.** Choose problems and methods from the catalogue, with compatibility filtering. Edit any
  parameter; lists sweep. The live YAML preview can also be edited. Validate gives the same errors and estimates
  as the CLI. Run writes `configs/gui/<name>.yaml` and starts `hpcqc run`.
- **Live.**
  - Shows any result folder: runs from the page, from a terminal, or old JSONs, which are replayed.
  - Charts: quality per step and against budget, energy, dim g (lower bounds marked), metric rank against
    parameters, CNOTs.
  - A step inspector (candidate scores), the teaching narration, the circuit, and Stop / log.
- **Machine.** CPU per core, RAM, GPU utilisation, VRAM, temperature and power, and the hpcqc processes.
- **Results.** The `compare` and `results` tables, sortable, and the standard dashboards.
- **Backend.**
  - Every run writes `live/<run_id>.jsonl` (`output.events`, default on).
  - `teach` now produces paragraphs, which the console wraps (console output unchanged).
  - `results` / `compare` expose their cells.
- **Tests:** `tests/integration/test_gui.py` (11 tests). The architecture test now includes the `gui` layer.


- P1 without the DLA: 125 of 132 done. 2 runs crashed on the GPU error; 5 are stuck (author's decision: stop and
  summarise). Then P2 TSP and the P1/P2 summaries.
- Rerun the wall-study lanes of the methods changed in FINDINGS 3.7 (NoVa molecule lane first).
- Feasibility verdicts (`reports/feasibility_verdicts.md`) and direction A–F.
- CPU timings of the neural-network adapters (DQAS, QuantumNAS, RL-QAS), to set their `auto` device.
- Learning runs of all methods (`configs/learn/group_*.yaml`) and the official-code cross-checks.
- Commits: `thesis` is committed and pushed (7e1f859). The `refactor` branch waits for the author's OK to commit,
  push and merge into `thesis`.
- Unused 4.9 GB `.venv` inside the repo (the environment is `~/.venvs/hpcqc`): delete only with the author's OK.

## 2026-12-08 evening (later): probes P5–P8, stall diagnostic, scale-free stop rule (not committed)

- **Probes P5, P6** (FINDINGS 3.8, 3.9): the ε step-0 stops are a threshold artefact. The pool's algebra predicts
  the cost of random growth, not of gradient-selected growth.
- **Stall classification** (`src/hpcqc/diagnostics/stalls.py`, `scripts/bench/stall_diagnostic.py`, tests in
  `tests/unit/test_stalls.py`): wall class per run and pool floors. A rerun including P5 is in progress; FINDINGS
  3.10 follows.
- **Variance prediction of random-growth cost** (`scripts/bench/p5_variance_prediction.py`): TSP-4/5 done,
  TSP-6 running; FINDINGS 3.11 follows.
- **Scale-free ADAPT stop rule** (FINDINGS 3.12, decision P46): `AdaptPolicy` options `stop_rule: relative`
  (`stop_delta`, `stop_tau`), `gamma0_unit: dH0`, `opt_unit: dH0`.
  - New supporting code: `Generator.op_norm`, `ctx.optimize(obj_scale=…)`, and a TSP `cost_scale`.
  - Defaults unchanged, so earlier runs reproduce.
  - Probes P8 / P8b (466 runs), replay `scripts/bench/p8_stoprule_replay.py`, tests
    `tests/unit/test_relative_stop.py` (3 tests).
- **Finished:**
  - TSP-7 at 150 steps: every run reaches the target; random growth: city pool cheaper on 2 of 4 instances
    (median 1.32), gradient: 0.82 (`reports/generated/p7b_tsp7_summary.md`).
  - TSP-6 variance predictions: 1.98 predicted vs 2.01 measured on 4 instances
    (`reports/generated/varpred/compare_all.md`).
- **Overnight 2026-12-08/09 (all finished; FINDINGS 3.10, 3.11, 3.13):**
  - stall classification: 473 of 518 runs reached the target, 43 stopped at the threshold with a visible
    slope, 2 hit pool walls, none an algebra wall;
  - TSP-7 on 10 instances: no random-growth pool effect (4 of 10), so the pool claim holds at 5–6 cities only;
  - stop-rule size ladder (MaxCut 10–14, LiH, H6): the relative stop works on all 12 families; the absolute ε
    also works at these natural scales.
- **Wrap-up (2026-12-08):**
  - wrap-up document: https://claude.ai/artifact/JruCxA8Eu2kfA7nVZZCKwh (status, findings, directions,
    experiment phase, decisions);
  - `CLAUDE.md` (agent orientation) and `docs/USER_GUIDE.md` (CLI + GUI, screenshots in `docs/img/`);
  - GUI deep link `?dir=<result folder>`.
  - **Nothing is committed since 11dfbdd.**

## Wall times (laptop, WSL2, 22 cores; single-thread BLAS)

| task | time |
|---|---|
| default test suite (`make test`: unit + integration, slow deselected; 161 passed, 1 skipped) | 92 s |
| weighted MaxCut-6 QAOA closure {H_C, ΣX} (dim 2046) | ~100 s before; 8.8 s with the string bound |
| heis8 / exchange D1 sequence (dim 6307) | 1989 s before; 4.6 s sparse (reports/generated/bench) |
| H4 fermionic sector closure (dim 630), rung R4 | 17 s |
| D1 MaxCut-6 case (5 steps + one selection step) | ~8 min |
