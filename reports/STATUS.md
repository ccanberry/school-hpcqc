# STATUS (branch `thesis`)

Last update: 2026-12-10 (thesis experiments E0–E2). Kept up to date during the plan stages (plan Section 1, rule 6).

## 2026-12-10: thesis experiments E0–E2 on the frozen instances (not committed; FINDINGS 9–14, 10.1)

- **GUI:** the configure page is a 5-step wizard (method → problem → resources → scope → run); docs/gui.md and
  docs/USER_GUIDE.md updated with new screenshots. `docs/img/gui_configure.png` is no longer referenced (not deleted).
- **Pre-registration:** `reports/thesis/PREREGISTRATION.md` (written before any test-seed run), with amendments
  A1 (target tolerance 1e-6, no effect on E1 or B) and A2 (held-out stop-rule replay, registered before running).
- **E0 done:** census (9.1, every pilot value reproduced; TSP-6 H_C+H_M and H_C+city = 7199 confirmed, pos/adj/G at
  6 cities still running), calibration (9.2; the qubit-TSP 5-city λ and B are still running: 88 runs of 16 qubits,
  ≈ 1 h each), reproductions (9.3), SCF guard (9.4, Brillouin criterion in `problems/molecules.py`).
- **E1 done for MaxCut and feasible TSP** (1080 runs + 200 validation; 10). The qubit-TSP row (penalty QAOA, ring-XY,
  FALQON penalty) waits for the 5-city calibration: then `python scripts/thesis/e0_calibrate.py`, add the 5-city
  values as an amendment, `python scripts/thesis/make_e1_configs.py`, run `configs/thesis/e1_tsp_qubit.yaml`.
- **E2 done:** (d) gradient variance (9.5); (c) chains, (e) pool study and (f) VQE twin (11); (b) profiles of the
  E1 runs (14: on TSP the algebra saturates at step 2–4, long before the target; Geo = ADAPT dimension on TSP, so H5
  holds on rings only). The 6-city R+ dimension was dropped by `e2_profiles.py` before the fix of 2026-12-10.
- **Exploratory stall study (13)** and `reports/thesis/LIVING_DOC_UPDATE_v3.md` (the direction-doc update, to be
  copied in by hand: the living doc is not reachable from the agent session).
- **Held-out stop-rule test (12):** δ = 0.01 does not beat the best ε on the E1 families (both 8/9), but the
  ΔH/ΔH0 + max s factorisation separates every MaxCut stall from every convergence (12 stalls, 5 convergences).
- **New option `stall_escape: energy`** in `AdaptPolicy` (off by default; test `tests/unit/test_stall_escape.py`):
  at a detected stall, score involutory candidates by their exact 1-D energy drop (1 unit each). Exploratory run on
  calibration seeds: `configs/thesis/x1_stall_escape_calib.yaml`.
- **Fixes:** `adapters/_common/taskio.py` falls back to the CPU when `device: auto` cannot open a CUDA context (the
  N10 adapter tests failed with CUDA_ERROR_OUT_OF_MEMORY while ~10 calibration processes held the GPU); the
  harness TSP target uses P_1% ≥ 0.5 − 1e-6; `p8_stoprule_replay.py` recognises E1 MaxCut ids.
- **Qubit-TSP E1 row done** (FINDINGS 10.1):
  - 210 runs; 5 cities on the GPU with 2 workers and `CUPY_GPU_MEMORY_LIMIT` = 3 GB.
  - H2 (a): preserving arms are 2–3 orders of magnitude cheaper than penalty QAOA (3 of 4 comparisons with Holm 0.008;
    ADAPT city at 5 cities n.s.).
  - Ring-XY QAOA is stuck at its feasible start by penalty leakage (a property of the arm, not a bug).
  - With this, **E1 is complete.**
- **Untouched:** a repo-local `.venv` (387 MB) exists in `school-hpcqc/`. It was not created this session and was not
  deleted.
- **Tests:** all 195 pass, slow tests included (`pytest -m ""`, 11:48, `reports/thesis/e0_tests.{log,xml}`). The 7 N10
  adapter failures of the earlier run were GPU contention and are gone; `tab-e0` regenerated.
- **Scripts:** `scripts/thesis/` (instances, census, calibration, reproductions, E1/E2 configs and analyses,
  `figures.py` for the spec §13 figures and tables → `reports/thesis/figures/`, `reports/thesis/tables/`).
- Commit 972e841 is still unpushed (push was blocked; the author pushes).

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

## 2026-12-16: Live rebuilt around chosen runs, dim(DLA) afterwards, version 0.3.0 (not committed)

- **Live:** "In the graphs" (runs of any folder, one colour each, the detail panels follow the active run) replaces
  "Compare with…"; job queue; right-click menus for runs and folders (run again, dim(DLA), file browser, delete) instead
  of bin icons; graphs saved as PNG / SVG / CSV; panels fold. docs/gui.md.
- **dim(DLA) of finished runs:** `hpcqc add-dla` and "Run dim(DLA)" in the GUI (queue, fills live). Reproduces 7 538 of
  7 538 stored exact values on 104 runs. Runs now store `gens_added` / `gens_removed` per step.
- **dim(DLA) CPU → GPU** by itself when a step gets slow (FINDINGS 21); one holder of the card at a time across processes.
- **Faster block algebra** for molecules: incremental while the block stays the same; 4 728 of 4 728 stored values
  (124 runs) reproduced.
- **Experiment queue:** experiments started while one runs wait and start by themselves (one at a time by default;
  kept across GUI restarts).
- **Page clean-up:** no problem filter, colour switch or machine card in Live; formulas in the narration and the method
  pages are set as formulas (`gui/static/math.js`).
- **Large Hamiltonians on the GPU everywhere:** energies and dH in the metrics and the selection applied H on the CPU even
  in GPU runs (H8: 2 912 terms, 1 s per application under WSL, 4 s on Windows, against 0.02 s). H8, 2 steps, profiled: 38 →
  23 s (WSL). H8 CEO-ADAPT with 5 steps on Windows: more than 7 min before, 35 s after.
- **VAns** crashed when its simplification left fewer gates than qubits (H6 from Hartree-Fock): the new gates now go to the
  end of the circuit. This is our choice; earlier runs are not affected (the case always crashed).
- **Default parallel runs:** 20 (was 16; author).
- **Wizard reorganised:** method → problem → hyperparameters → run settings → review, without collapsed "advanced" boxes.
  `methods/hyper.py` names and explains all 107 parameters of the 48 methods and marks the source of each default (paper /
  authors' code / our choice), checked against the PDFs. Most stop limits are our choice: the papers test several
  thresholds or stop at a depth chosen per figure.
- **Thesis experiments** (relative stop rule, units, symmetry filter, saturation stop, stall escape): the page greys out
  each one that does not apply to the method, problem or pool, with the reason. Every method was run with every switch
  (`tests/unit/test_hyper.py`). Found and fixed on the way:
  - `stall_escape` crashed on tours (swap operators have no Pauli terms);
  - with the default `stop_tau` the run stopped as "stalled" before the escape could act. It now stops only when no
    operator lowers the energy. The runs of FINDINGS 13 used `stop_tau: 0` on MaxCut and are not affected;
  - on pools without a closed-form drop (fermionic, QEB, CEO) the escape took the first operator; it now falls back to the gradient;
  - `sat_stop: reuse` crashed for random growth, which has no ranking to reuse.
- **Plateau marks in Live** (author's request): flat stretches (light band), stuck (◆, the relative rule's
  "stalled" test at two rankings in a row) and stuck from the first step (■, barren-plateau-like), from logged numbers
  only; the light records of finished runs now keep ΔH and the gradient share (`overview.VERSION` 4). On the author's
  maxcut16 adapt_qaoa run: flat from step 14, stuck from step 33 at r = 0.991. On learn_h4 the known ADAPT-VQE
  plateau (steps 10–18) is marked flat.
- **Static methods as baselines in Live:** a dashed level line over the steps of the growing methods (author: the
  benchmark is about the dynamic methods; the static ones are the baseline). New graph "Optimizer per step":
  iterations per step, ✕ where the optimizer hit its limit or its line search failed. On maxcut16 adapt_qaoa the
  optimizer needs 5–15 iterations per step up to step 12 and 60–190 in the flat stretch, always ending cleanly.
- **GPU slow on 2026-12-18 (machine, not code):** the dim(DLA) closure of Heisenberg-6 took 90–133 s on the GPU (CPU
  16 s; 1.4 s on 2026-12-16), also with the last committed code. The card stays in P8 (2 W of 55 W), filling 512 MB
  takes 0.11 s (~4.6 GB/s) and the first allocation 40 s. `test_a_slow_closure_moves_to_the_gpu_with_the_same_dimension`
  fails for that reason. To check after a Windows restart. `test_api_system` waited for the first system sample:
  fixed (it raced when run first).
- **Windows installer 0.3.0** (`dist/`, not in git): its files and its setup script were tested natively in a temporary
  folder, also over an existing environment: H8 on the GPU, queue, dim(DLA) afterwards, saving graphs, run again. The
  installer window itself was not clicked through.
- **Crash on 2026-12-16, about 20:06:** Windows went down without a clean shutdown (Kernel-Power 41, no memory dump) 3
  minutes into an H8 run on the GPU. The PC had resumed from sleep an hour before and the GPU answered very slowly (256 of
  2 464 candidates in 160 s; normally all in about 1 s). Cause not proven. The same run after the reboot had normal speed
  (14 steps in 2 min) and was stopped by the author.

## 2026-12-15 (evening): scheduling, large molecules, exact DLA at 16 qubits

- **Scheduling:** 16 runs at a time by default (GUI and `hpcqc run`; `-v` without `--jobs` and the SLURM script keep
  1). New config key `backend.sequential` (default true; GUI switch): runs that use the GPU go one after another while
  CPU runs go in parallel; false = 2 GPU runs at a time. It applies inside one experiment, not across experiments.
- **Config check without building the molecule** (`problems/base.problem_traits`): H8 review 14 s → < 0.01 s; H10
  no longer kills the GUI server. Cost: a bad geometry (SCF guard) of a molecule above 10 qubits is reported when the
  run starts, not by the check.
- **DLA of molecules without the 2^n x 2^n table** (`Generator.gfp_sub`): H8 runs died at step 1 asking for 32 GB.
  Sectors above 1 500 states use the sparse CPU closure even with `dla.backend: gpu`. A closure that cannot fit in
  memory is now logged as "skipped" and the run goes on. The block closure stops after 3 unfinished steps in a row
  (last value kept as the lower bound) and may use mem_cap_gb / 4.
- **Memory:** A^2 of the excitation operators is computed on first use: CEO pool of H8 4.3 → 2.3 GB, 14 → 2.5 s.
- **Check run** (h8_stretched, 18 steps, GPU; not a thesis result): dim g in the N, S_z sector exact up to step 16 for
  CEO-ADAPT (8 316), then above the cap of 20 000; exact at all 18 steps for Geo-ADAPT (11 388). Peak RAM of the whole
  PC 8.5 GB.
- **Other computers:** README has install steps for Windows, Linux and macOS. Child processes use fork on Linux and
  spawn elsewhere (`core/procs.py`; `--jobs` > 1 could not start on Windows before: the run target was a nested
  function); GUI jobs no longer need the `setsid` command, which macOS does not have. Both paths are tested on Linux
  only.
- **Windows from source** (2026-12-16, Windows 11, the README steps in a temporary folder): uv sync 10 s, GUI, an
  experiment with 2 runs in parallel (spawn) finished; results equal to Linux to 7 digits. Full suite 312 passed.
- **Not verified:** runs at 20 qubits (H10, N2); a run on a real Mac.
- **Tests:** unit + integration 311 passed; browser 14 passed, 2 (large folders) skipped; new
  `tests/unit/test_scheduling_and_large_dla.py` and one browser test.

## 2026-12-15: GUI speed, fixes and tests

- **Faster on the Windows drive** (docs/gui.md "Speed"): disk cache of parsed result folders
  (`analysis/cache.py`; also used by `hpcqc figures` / `compare`; checked equal to the uncached tables on
  results/thesis/e1_maxcut, alone and with a second folder), packed Explore data (75 → 23 MB), light Live overviews
  with the selected run loaded in full (`gui/overview.py`, `/api/live_run`), parallel reads, answers in pieces,
  folder list from memory, less polling. Second opening of a 480-run folder: Live 6.5 → 0.7 s, Explore 6.2 → 0.9 s.
- **Bugs fixed:** replies with NaN/inf were invalid JSON; charts spread every point into Math.min/max (stack overflow
  from about 100 000 points); opening the page on #explore never listed the folders; the Compare picker and Explore
  missed an experiment started moments before; joining folders turned some number columns into text (`plot.load_rows`);
  the page showed the configure tab until the folder scan ended.
- **Clearer pages:** Results compares by itself, readable column names with explanations, a note when the runs solve
  different problems; Live legend "method · pool", chart subtitles without "spec 5.3"; clearer filter and empty texts.
- **Tests:** browser suite 15/15 (`scripts/e2e.sh`; 3 tests repaired for the folded problem builder, 5 new in
  `tests/e2e/test_new_features.py`); new integration tests for light Live runs, pieces, NaN-free replies, the cache
  and packed Explore data.

## 2026-12-14: Explore view, four diagnostic panels

- **Logged per step (diagnostic, not charged, no effect on runs):** `dH` = energy spread of the state after every
  step (all methods); for ADAPT-type selection `selection.dH` and `selection.s_chosen` = the gradient split
  |g_j| = 2·dH·||G_j||·s_j of the chosen operator (FINDINGS 3.12), also under the default absolute stop rule.
  Runs from before 2026-12-14 lack these fields.
- **`hpcqc figures`:** four new panels: (l) gradient split dH/dH_0 vs s, (m) energy gain per step, (n) selection
  margin, (o) why the runs stopped (stop class; with `--stalls` the wall class from `diagnostics/stalls.py`, written
  to `stalls.json`; runs that reached the target are not diagnosed).
- **Fix:** `diagnostics/stalls.rebuild` resolved a default pool (`pool: null`) to no pool and `cost_layer: auto` to
  true on every problem; it now resolves both as AdaptPolicy does. Earlier stall reports used explicit pools, so their
  numbers are unaffected.
- **GUI Explore tab** (docs/gui.md): experiment tree, any metrics on x / y as small multiples, one-method and compare
  modes, category x for per-run comparisons, delete to `results/_deleted/`. Tests: `tests/integration/test_explore.py`.
- **GUI New experiment:** every method has a type (VQE / QAOA / general, `gui/server.py: method_task`); the problem
  step shows only problems of the picked methods' type unless "show all problems" (so a VQE method is no longer
  offered MaxCut, where it stops at step 0); readable problem names, group descriptions, ★ example problem; Live
  quality charts name their metric (e.g. "Energy error |E − E₀| per step"). dim(DLA) on / off from the estimate card
  (step 3); "Your experiment" is now a sticky bar under the main menu. Runs lists of Live and Results fold away;
  bin icon on the Results folders.
- **New presets (FINDINGS 20):** MaxCut 12–20 nodes, TSP 7–10 cities (feasible) and a 16-qubit one-hot TSP-5, eight
  harder molecules (stretched H₄/H₆/LiH/BeH₂/H₈, H₂O, stretched H₂O, N₂ CAS(6,6); new GEOM entries `H2O`, `N2_cas`).
  Molecules log `HF_weight` and `E_corr`. Leaner tour tables (identical outputs; 10 cities 0.2 GB), H_M built on
  first use, dim g skipped above 8 cities, TSP above the free RAM refused; 11-12 cities left to the A100. The GUI
  caches the preset summary on disk (`~/.cache/hpcqc/gui_presets_*.json`; first build ≈ 50 s).
- Observation (one MaxCut-6 run, not yet a finding): ADAPT-QAOA's top two candidates are often the two directions of
  the same edge (Z_iY_j vs Y_iZ_j) with |g| equal to 4 digits, so the selection margin is ≈ 0. Check on E1 data
  before writing it up.

## 2026-12-13: simulation model, TSP circuits, builder (not committed)

- **Simulation model written down** (`docs/SIMULATION_MODEL.md`, decisions D18/D19): exact noiseless simulation,
  hardware qubits and compiled CNOTs reported, what is not modelled; references for feasible-subspace simulation.
- **TSP tour encoding = an exact compression of a real circuit** (FINDINGS 17): every tour operator compiled to
  gates on (n−1)² + 1 qubits (`problems/tsp_circuits.py`, OpenQASM export), checked gate by gate on the full
  register; runs log `qubits_hw` and hardware CNOTs. Tour tables vectorised (10 cities: 94 s -> 6.5 s setup).
  GPU from 2^15 tour amplitudes (D19).
- **New (exploratory, FINDINGS 19):** selection rule `visibility` / method `adapt_visibility` (|g_j|/ΔG_j; worse
  than the gradient on MaxCut, no difference shown on TSP-6) and TSP pool `two_opt` (2-opt segment reversals,
  compiled; not better than city swaps on TSP-6). Geo-ADAPT-QAOA runs verified end to end on the hardware register
  (FINDINGS 17 addendum). The uniform-tour state preparation is not compiled (author: not needed for the benchmarks).
- **Cross-simulator reproducibility** (FINDINGS 18): Geo-ADAPT and ADAPT-QAOA choose the same operators on numpy
  and PennyLane `default.qubit`; pool gradients equal PennyLane autodiff to 1e-9.
- **GUI builder:** QAOA by parameters + Create. MaxCut: nodes, random (connectivity p, 1 = complete) or
  3-regular, weighted or not, seed. TSP: cities, encoding, seed (the harness's random Euclidean instance, every
  pair connected; same n and seed = the preset). The server builds the exact instance (`/api/instance`) and
  returns the classical optimum, drawn in red. New MaxCut graph `connected` (option `p`). Charts: "Quality
  against circuit CNOTs" added; CNOT labels corrected. Backend also accepts MaxCut `[a, b, w]` edges and TSP
  `dist`/`roads` (YAML only).

## 2026-12-12: GUI as a product, hard algebra cap, Windows installer (not committed)

- **GUI:**
  - live problem pictures per step (`experiments/views.py`): MaxCut cut, TSP tour + city x position, molecule
    orbital occupation and leading configurations, spin chains;
  - live phase reporting with heartbeat (`core/progress.py`; scoring k/N, optimiser evaluations, Lie algebra, ...)
    and a stall indicator; "now" banner;
  - problem builder: VQE (molecule tiles, spin chains) or QAOA (click-to-place MaxCut nodes / TSP cities),
    qubits and recommended device automatic; TSP `coords` and MaxCut `pos` problem options;
  - estimate card: worst-case time with and without dim(DLA), CPU/GPU recommendation, auto parallel runs;
    best defaults with "Advanced settings" boxes; hover descriptions everywhere; right-click method panel
    (paper PDF from Thesis/Papers or arXiv, summary, rules, parameters, code); Compare with... (overlay of
    experiments); molecule presets h6, beh2, h8, lih_full;
  - jobs are detached (survive server restarts, re-attached on start); folder listing cached (18 s -> 1.8 s).
- **Method:** `adapt_dla_capped` (select `dla_cap`, cap c * n^k, exact trial closures, finishes unfinished
  closures before testing; FINDINGS 15). Config `configs/thesis/cap_ladder.yaml` (MaxCut n = 6..12, 10 seeds,
  c = 1, 4, 16; 160 runs); n = 14 dropped after the pilot (closures of dim 2000-4200, > 4 GB, OOM kills).
  Diagnostic `gradvar_final` (variance of the final circuit over random angles).
- **Molecules:** H10 and N2 (20 qubits) added to `GEOM`; their build needs > 4 GB and was not yet verified.
- **Tests:** `tests/unit/test_gui_parts.py` (19), `tests/integration/test_gui_full.py` (14, incl. Node and headless
  Chrome), `tests/e2e` (Playwright user flows with per-step screenshots, `make test-e2e`).
- **Windows:** installer `packaging/windows` (Inno Setup, uv-managed Python, optional CuPy), cross-platform job
  wrapper `gui/jobwrap.py`, spawn where fork is missing, `~/hpcqc-lab` data folder for installed copies.
- **R8 (GPU DLA), approved:** `dla/gpu.py`, `diagnostics.dla.backend: gpu`, GUI toggle; exact weighted MaxCut-8
  (dim 32 766) in 349 s, 10-20x faster than the same algorithm on the CPU (FINDINGS 16). Bench section H and the
  su(128) CPU baseline were not completed (the agent ended before they reported).
- **Windows installer verified** on this machine (silent install, managed CPython 3.11.18 in the app folder, CuPy
  14.2): CLI run, 16-qubit run on the GPU (device_used gpu), GUI server + API, detached GUI job (rc 0, live
  events), re-attach after a server restart, stop, silent uninstall. Fixes found by it: UTF-8 console and
  `encoding="utf-8"` on every text file, `--python-preference only-managed` (uv had picked the Store Python).
- **GUI robustness pass** (after the lab run showed a stale banner and an unnoticed GPU fallback):
  - Live identifies a launch by the first line of its live file. Run again re-reads from 0; runs from an earlier
    launch are never shown as the running one, and a "starting" state is shown until the new run reports.
  - A run is "running" exactly while its launch (job) runs. Stopped/killed runs say why (Stop button; exit 137
    = killed by the system, usually out of memory; other exit codes).
  - GPU fallback is reported in every phase event and shown as a warning with a "CPU (GPU not usable)" badge;
    on GPU / on CPU badge per run; test hook HPCQC_SIMULATE_GPU_FULL=1.
  - No unhandled errors while the server is away (background polls guarded; Stop/config load show a message).
    The top "Running now" line follows the same job state as the rest of the card.
  - "Run again" button on Live; a search also finds method variants; probabilities below 0.1 % keep two digits;
    float noise (|x| < 1e-12) shows as 0; budgets are integers in the tables; chart x-axes padded.
  - e2e tests (Playwright) 3 → 9: stop + run again, killed process, GPU fallback, server restart during a run,
    every method panel (47 methods × all tabs), Results tab (compare, figures, open in Live). Every screenshot
    also checks that the page shows no NaN / undefined / [object Object] / float noise.
- **Incident:** two runs of the author were killed (once by a GUI server restart before jobs were detached, once
  by the OOM killer while the H10/N2 build and the 14-qubit pilot ran beside a 22-qubit GPU run).

## Wall times (laptop, WSL2, 22 cores; single-thread BLAS)

| task | time |
|---|---|
| default test suite (`make test`: unit + integration, slow deselected; 161 passed, 1 skipped) | 92 s |
| weighted MaxCut-6 QAOA closure {H_C, ΣX} (dim 2046) | ~100 s before; 8.8 s with the string bound |
| heis8 / exchange D1 sequence (dim 6307) | 1989 s before; 4.6 s sparse (reports/generated/bench) |
| H4 fermionic sector closure (dim 630), rung R4 | 17 s |
| D1 MaxCut-6 case (5 steps + one selection step) | ~8 min |
