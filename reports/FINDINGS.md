# Findings for the thesis (running log)

Contents:
1. harness design;
2. exact dim(DLA) and its walls;
3. method behaviour;
4. GPU;
5. Family 4 official codes;
6. open questions;
7. **decision log**: every choice that a run decided, including failed and rejected attempts.

Started 2026-12-07; updated during every stage of the plan. `reports/STATUS.md` tracks what is implemented.
This file collects what the thesis can use:
- design decisions and their reasons;
- measured numbers, with their setup;
- problems found in other people's code;
- behaviour of the methods.

Hardware for every number unless stated: laptop, WSL2, 22 cores, 15 GB RAM, RTX 4070 Laptop GPU (8 GB, sm_89).

---

## 1. Harness design (methodology chapter)

**1.1 One loop for static and dynamic ansätze.**
- Every method is a `Policy` with six hooks: `propose`, `score`, `select`, `accept`, `post_accept`, `done`.
  `policy.grow()` runs them.
- Static QAOA and HEA-VQE are policies that propose their whole circuit once.
- Families 1–2 (grow, prune) are rule settings of one ADAPT core: selection rule, step rule, angle rule,
  pruning rule, saturation stop.
- Family 3 sets angles by feedback instead of an optimiser.
- Family 4 runs the authors' official code through adapters, and the returned circuit is re-evaluated in the
  harness's own engine.
- **Why:** the comparison is fair only if every method is charged with the same cost model (spec 5.3), runs on
  the same exact simulator, and logs the same diagnostics, the DLA in particular, at every step.

**1.2 Experiments as YAML.**
- An experiment is the Cartesian product problems × method parameters × optimisers × seeds. `blocks:` holds
  several such products when the arms differ per problem family, as in E1.
- One JSON file per run; every figure and report is built from these JSONs only.
- Seed ranges are enforced by the runner:
  - learning runs: 9000+;
  - calibration: 1090–1099;
  - test instances: 2000 and above, untouched until E1/E2.

**1.3 Cost accounting.**
- Every circuit evaluation is charged to a `BudgetCounter` by event type: expectation, gradient component, pool
  candidate, metric element, feedback.
- Family 4 training evaluations are logged separately as `offline_cost`, because they are spent before the
  circuit exists.
- Adapters stop exactly at the evaluation budget. The RL codes are stopped inside an episode: one TensorRL
  episode alone used 12 995 evaluations when the budget was 2000.

**1.4 Official code for Family 4, unchanged.**
- The harness calls each method through an adapter in its own environment: it writes `task.json` and reads
  `out.json`, which holds a QASM circuit, the energy history and the number of evaluations.
- The authors' modules are imported, not ported.
- Commits are pinned:

  | method | commit or version |
  |---|---|
  | RL-QAS | 75346f2f |
  | TensorRL-QAS | af7173aa |
  | CRLQAS | anonymous zip, sha256 727e64fc… |
  | torchquantum (QuantumNAS) | 8dc3255 |
  | QUEASARS (EVQE) | 0.3.3 |
  | tensorcircuit-ng (DQAS) | 1.11.0 |
  | cudaq-solvers-cu12 (GQE) | 0.6.0 |

  The problems found in their code are listed in Section 5.

**1.5 Start-state convention for codes that always start from |0…0⟩** (RL-QAS, CRLQAS, TensorRL-QAS).
- Let U0 be the Clifford preparation of the problem's start state: X on the set bits for HF, H on every qubit
  for |+⟩^n.
- The search runs on H' = U0 H U0, and the exported circuit is U0 V U0.
- This gives the same energy, and the circuit acts on the problem's own start state.

**1.6 Repository structure after the refactor (2026-12-08, branch `refactor`).**
- **What changed:**
  - The package moved to `src/hpcqc/` and was split into layers. From the bottom: `core`, `sim`, `dla`,
    `problems`, `diagnostics`, `methods`, `analysis`, `experiments`, `cli`.
  - `tests/unit/test_architecture.py` parses every module and fails on an import that points upward.
  - Every method is one entry in `methods/catalog.py`. The registry, `hpcqc list`, `hpcqc explain`, `hpcqc demo`,
    the estimate proxies and the smoke tests all read this one entry. Before, this information was spread over
    four files.
  - Configs are validated before anything runs. An unknown key, method, parameter or problem field is an error
    with a "did you mean" suggestion, and all errors are reported at once. Before, a misspelt config key (e.g.
    `diagnostics.dla.time_cap`) was silently ignored and the default was used. A misspelt problem field failed
    only when its run started, after other runs had already been spent.
  - Overrides work from the command line: `--set dotted.key=value`.
  - The learning path and the experiment path are the same code. `hpcqc try` writes a one-run config and runs it
    through the same runner as `hpcqc run`.
  - New commands `results` and `compare` read the run JSONs into tables.
  - `-vv` became a teaching mode, built from the step records and from the docstrings of the rules the method
    uses.
  - Hand-written reports stay in `reports/`, and machine-written ones moved to `reports/generated/`.
  - Tooling: ruff, a Makefile, pre-commit and CI. Docs are in `docs/`.
- **Why:** the experiments (E0–E3) have to be configured, run on two machines, combined and compared. With the
  catalogue and the validation, a typo cannot silently change an experiment. The teaching trace is generated
  from the code that runs, so it cannot drift from the implementation.
- **Evidence that nothing changed numerically:**
  - Setup: the demos of 20 methods (all families 0–3, one per rule class) were rerun after the refactor, with the
    DLA off, seed 0 and the CPU. They were compared with the demo JSONs written before it (all older than commit
    7e1f859).
  - Result: all 20 have the **same final energy to the last digit (|ΔE| = 0) and the same number of steps**.
  - Reproduce: `python scripts/bench/refactor_regression.py --ref results/demo` (raw output
    `reports/generated/bench/refactor_regression.txt`).
  - The full default test suite passes as well.
- **Found on the way: a vacuous test.**
  - Test T5 checks spec rule 10: no floating-point Lie closure inside the harness. It walked `ROOT/hpcqc`, so
    after the move to `src/` it scanned zero files and passed.
  - Fix: it now walks `src/hpcqc` and fails if it scans fewer than 50 files.
  - Lesson for the thesis: a check that "finds nothing" must also show that it looked.

---

## 2. Computing dim(DLA) exactly, and the walls

### 2.1 Why not floating point and not PennyLane's `lie_closure`

- Floating-point closure (the old code and `qml.lie_closure`) decides linear independence with a tolerance.
  With generic weights this gives wrong dimensions:
  - D1: weighted MaxCut-6, generators {H_C, Z2Y3}: float closure 14, exact 13;
  - pilot: 575 instead of 145.
- The old code also brackets every pair of basis elements, recomputes from scratch after every step, and returns
  the partial count as the dimension when it times out.
- The harness instead computes over GF(p), p = 16 777 213 (p ≡ 1 mod 4, so √−1 exists). Generic real weights
  are replaced by random integers, and two independent draws must agree.
- It brackets only with the generators and is incremental: adding a generator brackets it only with the existing
  elements.

D1 results (`reports/generated/d1_dla_before_after.md`):

| case | legacy float closure | exact tracker |
|---|---|---|
| maxcut6 / multi_qubit | dim wrong at 1 of 5 steps | |
| maxcut6 `dla_weight` selection step (149 candidates, 1.5 s cap each) | 180 s; 98 of 149 closures timed out | 93 s |
| h4 / qubit (8 qubits) | times out | 0.06 s in total, final dim 3968 |
| heis8 / hea_pauli | times out | final dim 16 256 in 0.63 s |
| heis8 / exchange | times out | final dim 6307 in 1989 s (before the sparse elimination, Section 2.3; now 9.4 s) |

In the maxcut6 selection step the two closures give different Δdim for 11 of the 149 candidates.

### 2.2 Three representations, chosen by the generator set

| generators | representation | cost |
|---|---|---|
| single unit Pauli strings | closure as a set of strings (commutator of strings = string; bit masks) | milliseconds even at dim 16 256 |
| weighted Pauli sums | GF(p) Pauli sentences: sparse vectors in the Pauli-string basis | see 2.3 |
| non-Pauli operators (TSP feasible subspace, molecular N/S_z sectors, reachable blocks) | d×d matrices over GF(p) | see 2.3 |

### 2.3 Finding: the closure bases are extremely sparse, so use sparse exact elimination

Profiling the heis8 exchange closure (8 generators, dim 3136):
- 96% of the time was spent in the dense echelon reduction. The basis was stored as dense rows of length 8064,
  one entry per Pauli string of the bounding algebra.
- Each reduction handled only about 8 new commutators, so the work was limited by memory bandwidth: the full
  200 MB basis streamed through memory for 8 rows.
- The basis in reduced echelon form has **4.5 nonzeros per row out of 8064 (density 0.06%)**.
- Matrix closures are sparse too. TSP-6 feasible subspace with the city pool (d = 120, d² = 14 400 columns) has
  72–120 nonzeros per row (about 0.5–0.8%).

Changes (all exact):
1. **Batched reduction:** about 512 commutators per reduction instead of 8.
2. **Sparse fully reduced echelon over GF(p)** (`src/hpcqc/dla/sparse_span.py`):
   - rows are {column key: coefficient};
   - a column → rows index makes back-substitution touch only the rows that contain the new pivot;
   - Python integers, so the arithmetic is exact;
   - automatic switch to the dense BLAS echelon if the rows fill beyond 2% of the columns.
3. **String-closure upper bound:**
   - every Pauli-sum generator lies in the span of its strings, so the DLA lies inside the Lie closure of all
     those strings, which is computed in milliseconds;
   - the closure stops with status `saturated` when the dimension reaches the bound;
   - a timeout reports lower ≤ dim ≤ upper instead of only a lower bound.

Measured effect. The reproducible values come from `reports/generated/bench/*.txt` on an idle machine, at commit
38e31ce plus the uncommitted changes listed in STATUS.md. The first exploratory numbers, measured on a loaded
machine, are in brackets.

| case | before | after |
|---|---|---|
| heis8 / exchange, D1 sequence (19 distinct generators, final dim 6307) | D1: 1989 s, 2 steps hit the 600 s cap. Dense rerun: batch 8 → 77.9 s for the first 8 generators; batch 512 → 499 s for all | **sparse: 4.6 s** (dim-3136 step 0.89 s, dim-6307 step 2.0 s) [9.4 s] |
| weighted MaxCut-6 QAOA {H_C, ΣX} (dim 2046 = string bound, so the closure stops as saturated) | about 100 s without any bound (STATUS, earlier) | 5.0 s with the sparse start (switches to dense: the rows fill in); 4.4 s dense. The gain is the bound, not the representation |
| TSP-6 feasible, {H_C} + city pool, 120 s cap | dim 4117 (old dense, batch 32, loaded machine) | dense batch 256: **6959**; sparse: **7171** (2.7 nnz/row) [5083 / 5762 on a loaded machine]. Still a timeout: the wall moves, it does not vanish |
| TSP-5 feasible, {H_C} + city pool (d = 24) | | 0.1 s in both modes (dim 145) |

All dimensions are unchanged, and the test suite compares against dense GF(p) closures (N3, N4, T4).

**Open:**
- Can the TSP-6 matrix closure be made exact on the laptop? Pilot: 7199 for the full set, about 100 min.
- A GPU kernel (plan rung R8) needs the author's approval. It pays off on the A100 (FP64 9.7 TFLOPS) but
  hardly on the 4070 (FP64 at 1/64 rate). It applies only to the dense fallback.

### 2.4 Finding: the time cap of an inline DLA is soft

- The deadline is checked between batches, and one batch can run far over it.
- In P1, 11 runs never finished within 2 h 50 min: MaxCut n = 10/12 and 16-qubit one-hot TSP-5, with the exact
  DLA computed in the same process. The machine was also swapping (9 GB held by the probe).
- Consequence for E1/E2: compute the DLA in the worker process, which never blocks the run and patches late
  answers into the JSON, or only where an experiment needs it.

### 2.5 Finding: the inline exact DLA dominates wall time on MaxCut

- P1 (partial): MaxCut-8 ADAPT-QAOA took 242 s wall, of which 241 s was DLA.
- MaxCut-12 random ADAPT reached dim ≥ 12 726 (lower bound, timeout) at step 27 while r was already 1.000.
- The without-DLA companion run (`configs/probe/p1_nodla.yaml`) will give each arm's optimisation-only time.

---

## 3. Behaviour of methods and algebras (learning runs and probes)

- **The algebra saturates before the energy converges.** ring6 with the P_X pool reaches
  dim = 132 = 2n(2n−1) (the free-fermion bound) at step 6, while r = 0.79.
- **ADAPT-QAOA on maxcut6 (seed 9000)** stops at a stationary point after 4 layers: r = 0.984, p_opt = 0.5,
  max|g| < 1e-3. On calibration seeds 1090/1091 it reaches r = 1.0. Zhu 2022 expects the exact solution in about
  3 layers. To check in E0(c).
- **random_adapt never stops at the target.** MaxCut-12 reached r = 1.000 at an early step and kept growing to
  p_max. The DLA work after the target is wasted; E1 should stop at the target.
- **Gradient variance, TSP pools** (spec 8.3): the normalised variance ratio city/pos is 1.7–2.9 at 4 and
  5 cities, consistent with the pilot (≈ 2).
- **TSP mixers that leak** (spec T8): the ring and constrained XY mixers on the full n²-qubit one-hot encoding
  conserve only the total Hamming weight. They leak to invalid assignments (p_valid ≈ 0.17 in test T8).

### 3.1 Probe P3: does the DLA say anything? (`hpcqc probe p3`; `reports/generated/probe_p3.json`)

Setup:
- runs: `configs/probe/p3.yaml`, 54 runs, calibration seeds 1090/1091, BFGS, DLA in the worker (30 s cap,
  900 s wait at the end);
- arms:
  - feasible TSP with 4/5/6 cities × {city, pos} × {ADAPT-QAOA, random ADAPT (3 seeds)};
  - ring 6/8 × {x_single, x_plus};
  - H4 × {fermionic, qubit};
- fixed-depth normalised gradient variance (spec 8.3) at d = 4, 16, 64 with 400 samples;
- run on 2026-12-07 at 22:50–23:15, 4 parallel jobs, next to P1 on 6 jobs.

Results:

- **Pooled correlations are mostly a size effect.** Over all feasible-TSP runs:
  - log dim(g) vs budget to target: ρ = 0.91 (n = 36);
  - gradient variance vs budget: ρ = −0.88.

  Within one size (Spearman per size, then the correlation of within-size ranks), log dim(g) vs budget:

  | stratum | ρ | n | p |
  |---|---|---|---|
  | TSP-4 | −0.30 | 6 | 0.56 |
  | TSP-5 | 0.49 | 15 | 0.06 |
  | TSP-6 | 0.47 | 7 | 0.28 |
  | pooled within-size ranks | 0.32 | 28 | |

  Gradient variance vs budget within size has no consistent sign: TSP-5 +0.43, TSP-6 −0.47, pooled within-size
  0.01.

  → The thesis must not report the pooled correlations as evidence that the DLA predicts cost. Within a size,
  dim(g) separates the pools: the smaller algebra (city) is cheaper. This is a weak-to-moderate effect, not a
  continuous predictor.
- **Same direction in every family** (pool comparisons; one instance each, so anecdotal):

  | problem | smaller algebra | larger algebra |
  |---|---|---|
  | H4 | fermionic pool: dim 310 (block 20 / 190), target after 1583 budget units | qubit pool: dim 3968 (block 32 / 496), 7509 |
  | ring6 | x_plus: dim 17, 949 | x_single: dim 132 (saturated), 5474 |
  | ring8 | x_plus: dim 23, 2163 | x_single: dim 240, target not reached (r = 0.875) |

- **Pilot checks:**
  - city/pos normalised gradient variance ratio at d = 16: 1.8 / 1.6 (TSP-4), 2.3 / 2.0 (TSP-5), 2.4 / 2.6 (TSP-6),
    consistent with the pilot (≈ 2);
  - median budget to target, city vs pos:

    | size | ADAPT-QAOA city | ADAPT-QAOA pos | random ADAPT city | random ADAPT pos |
    |---|---|---|---|---|
    | TSP-5 | 908 | 2479 | 677 | 3348 |
    | TSP-6 | 9091 | 10 681 | 12 890 | 21 979 |

    **Update (3.8, ten instances per size):** the city pool stays cheaper for random ADAPT (TSP-5: 10 of 10
    instances), but not for ADAPT-QAOA (TSP-5: 5 of 10 with the stop threshold fixed). The ADAPT-QAOA numbers above
    rest on two instances; on seed 1091 the position-pool run stopped at step 0.

  - H4 fermionic pool stays in a 20-state block (pilot: yes).
- **Exact DLA at TSP-6 completes in the worker:** H_C + city pool reaches 7199 (= the pilot's value, which took
  about 100 min in the pilot), and the pos pool reaches 14 400 (saturated). Several TSP-6 runs ended before their
  worker answered (`abandoned`), so they are excluded from the dim correlations.
- **ADAPT-QAOA's first step depends on the units of the cost (a spec issue).** On calibration seed 1091 it stops at
  step 0 ("max|g| < 0.001", dim 0) for TSP-4 (both pools) and TSP-5 (pos pool).
  - The gradients are not zero. The first-step gradient is linear in γ₀: on TSP-4 seed 1091, city pool,
    7.8e-4 / 7.8e-3 / 7.6e-2 at γ₀ = 0.01 / 0.1 / 1.
  - It falls below the absolute threshold eps = 1e-3 (spec 7) on the instances with the smallest spread of tour
    lengths: TSP-4 seed 1091 L ∈ [2.31, 2.65] gives 7.8e-4, while seed 1090 L ∈ [2.08, 2.74] gives 2.9e-3. TSP-6
    instances are above the threshold.
  - Reproduce: the loop in the session log, or `cand_grads(HC.expm(γ₀, ψ0), H, pool)` per instance.
  - Proposed fix, for the author and advisor, because it changes the spec: make the stop rule scale-free, either
    by normalising H_C to unit spectral width for every problem (QAOA angles simply rescale, metrics still use the
    raw L), or with a relative threshold eps·max|g_first|. Not implemented: defaults follow spec 7.

---

### 3.2 Does dim g predict the variance? Ragone et al. 2024 checked on the P3 ensembles

**Question (author, 2026-12-08):** is the dim(DLA) reading meaningful in our experiments, do they fit the theory,
and from what point does dim g relate to barren plateaus?

**Theory used** (Ragone et al., Nat. Commun. 2024, arXiv:2309.09342, read from `Thesis/Papers/2309.09342v3.pdf`):
- Theorem 1: if O ∈ ig or ρ ∈ ig, and the circuit is deep enough to be a 2-design on each simple or abelian
  component of G = e^g, then Var_θ[ℓ] = Σ_j P_{g_j}(ρ) P_{g_j}(O) / dim g_j. The sum runs over the simple ideals; the
  centre contributes only to the mean. P_g(H) = Σ_a Tr[B_a H]² over an HS-orthonormal Hermitian basis of ig.
- Theorem 3: the variance of an L-layer circuit approaches this value exponentially fast in L. The rate depends on
  the expressiveness of one layer.
- Corollary 1: a BP follows if dim g, 1/P_g(ρ) or 1/P_g(O) grows like b^n with b > 2.
- The paper treats the loss and says the gradient version is a "straightforward modification".

**Gradient formula (our derivation, not in the paper).** Take a gate exp(−itA) in the middle of a deep circuit.
The parts before and after it are independent and Haar on G. The adjoint action of a simple ideal is a real
irreducible orthogonal representation, which gives

  Var[∂ℓ/∂t] = Σ_j P_j(ρ) P_j(O) ‖ad_A‖²_{F,j} / dim(g_j)²,

where ‖ad_A‖²_{F,j} = Σ_{a∈g_j} ‖[A, B_a]‖²_HS. For g_j = su(D) this is 2D·Tr A² − 2(Tr A)².

**Where Theorem 1 applies in our experiments:**
- **QAOA-type ensembles** (TSP feasible and ring, each layer = cost layer + random pool operator): O = H_C is
  itself a generator, so O ∈ ig. The theorem applies.
- **Molecular pools** (H4, no cost layer, HF start): the generators are i·(real antisymmetric), and H and ρ_HF are
  real. The projection of O onto i·so(N) is exactly 0, so Theorem 1 would predict a variance of 0, which is
  wrong. Instead, when the block algebra is all of so(N), which is checked exactly, the deep circuit maps HF to
  a uniform point on the real sphere S^{N−1}. That gives exactly
  Var[ℓ] = 2(Tr O_b² − (Tr O_b)²/N) / (N(N+2)).
  The gradient term is computed by Monte Carlo over Haar SO(N).

**How the check is performed** (`scripts/bench/ragone_check.py`, module `src/hpcqc/diagnostics/lie_variance.py`):
1. **Ensemble.** Exactly the P3 ensemble (`gradvar.fixed_depth`): a random pool operator per layer, a cost layer
   with scaled H_C for QAOA-type problems, angles uniform. Calibration seeds 1090 and 1091. Problem × pool:
   TSP-4 and TSP-5 × {city, pos, adj, G_all}; ring6 and ring8 × {x_single, x_plus}; H4 × {fermionic, qubit};
   TSP-6 × {city, pos}.
2. **Exact dimension.** dim g of Lie⟨H_C, pool⟩ from the GF(p) closure (tracker), including the exact sector and
   block dimensions.
3. **Decomposition.**
   - The algebra is split along the symmetry sectors: tour reversal R for TSP, global X parity for rings.
   - Inside each sector, a floating-point HS-orthonormal basis is built by bracket closure. It is used only for
     projections; its size is cross-checked against the exact dimension.
   - The centre is the null space of the brackets with the generators.
   - Simple ideals come from the eigenvalues of the adjoint Casimir Σ_a ad²_{B_a}.
   - A sector whose exact dimension is d_j² (all of u(d_j)) uses the su(d_j) formulas directly.
4. **Validation of the predictor.** Random u(4) reproduces the Haar formula exactly (0.5325929 = 0.5325929). An
   su(2) ⊕ su(3) direct sum is split into ideals of dimension 3 and 8 and reproduces the blockwise Haar sum to
   1e-15.
5. **Empirical variance.** Loss and middle-gradient variance at depths 2, 4, …, 256 with S = 400 circuits each
   (sampling error about ±10 %).
6. **L\*.** The first depth from which the measured variance stays within 15 % of the prediction for the loss, or
   20 % for the gradient.

**Results so far** (TSP-4 and TSP-5, all 16 cases; raw output `reports/generated/bench/ragone_check.txt`, tables
`reports/generated/ragone_check.{json,md}`, figures `reports/generated/ragone/`):

| case | dim g (exact) | predicted Var[loss] | measured at depth 4 / 16 / 64 / 256 | L* loss | L* grad |
|---|---|---|---|---|---|
| tsp4 s1090 city | 18 = su(3)⊕su(3)⊕centre | 0.0235 | 0.018 / 0.0254 / 0.0226 / 0.0224 | 8 | 4 |
| tsp4 s1090 pos | 36 = u(6) | 0.0135 | 0.0093 / 0.0138 / 0.0142 / 0.0137 | 16 | 8 |
| tsp4 s1090 G_all | 36 | 0.0135 | 0.0046 / 0.0105 / 0.0122 / 0.0142 | 32 | 8 |
| tsp5 s1090 city | 145 | 0.00804 | 0.0074 / 0.0086 / 0.0077 / 0.0081 | 4 | 2 |
| tsp5 s1090 pos | 576 = u(24) | 0.00418 | 0.0032 / 0.0041 / 0.0041 / 0.0044 | 8 | 2 |
| tsp5 s1090 adj | 576 | 0.00418 | 0.0030 / 0.0035 / 0.0043 / 0.0046 | 32 | 8 |
| tsp5 s1090 G_all | 576 | 0.00418 | 0.0007 / 0.0023 / 0.0040 / 0.0043 | 64 | 32 |
| tsp5 s1091 city | 145 | 0.00353 | 0.0029 / 0.0036 / 0.0035 / 0.0036 | 8 | 128 (noise) |
| tsp5 s1091 G_all | 576 | 0.00184 | 0.0003 / 0.0007 / 0.0017 / 0.0017 | 64 | 64 |

All 16 TSP cases reach the deep-circuit prediction within the sampling error. The other seeds and pools are in
`reports/generated/ragone_check.md`.

**What this says for the thesis (TSP so far):**
- **dim g is predictive only in the deep regime, and with the purities.**
  - The deep-circuit variance is exactly P(ρ)P(O)/dim g per ideal. With the uniform start, the TSP state lives
    only in the R+ sector, so P(ρ) of the R− ideal is 0 and that ideal does not count.
  - City vs pos at 5 cities: dims 145 vs 576 (ratio 4.0), predicted variance ratio 1.9. The purities, not
    dim g alone, set the ratio. This matches P3's measured city/pos variance ratio of 1.6–2.6.
  - "Smaller algebra = larger variance" holds in the deep limit, but not in proportion to 1/dim g.
- **The depth at which dim g starts to govern the variance (L\*) depends on the pool.** Below L*, the measured
  variance is smaller than the deep value (shallow circuits are not yet 2-designs on G):
  - L* is 2–16 for pools whose single layers already spread over the algebra (city, pos);
  - L* is 32–64 for G_all, which has many operators each acting on a small part.
- **Comparison with ADAPT.** On these instances (`reports/generated/probe_p3.json`), P3's ADAPT-QAOA and random-ADAPT runs
  reached the target at step 0–9: ADAPT-QAOA runs ended after 0–14 steps, random-ADAPT after 60. That is at or
  below L* (4–16 for city and pos at 5 cities). So during an ADAPT run the circuit is mostly not in the regime where dim g fixes the variance, and the
  "dim g ↔ BP" reading applies to random initialisation of deep circuits, not to the grown circuits
  themselves. P3's weak within-size correlation (Section 3.1) is consistent with this.
- **Barren plateaus in n.** With dim g = u((n−1)!) for the pos pool, the deep-circuit variance falls like 1/(n−1)!
  times the purities. That is a BP by Corollary 1 for deep circuits, regardless of the pool's sector structure
  (the city pool keeps half the space).

**The remaining cases** (finished 2026-12-08 04:30):

| case | dim g (exact) | structure (from the decomposition) | predicted Var[loss] | measured at depth 16 / 64 / 128 / 256 | L* loss / grad |
|---|---|---|---|---|---|
| tsp6 s1090 city | 7199 | su(60) ⊕ su(60) ⊕ centre (R sectors, each all of u(60) by exact dim 3600) | 0.00193 | 0.0021 / 0.0022 / 0.0019 / 0.0018 | 16 / 16 |
| tsp6 s1090 pos | 14400 | u(120) | 0.000974 | 0.00091 / 0.0011 / 0.00098 / 0.00097 | 16 / 16 |
| ring6 x_single | 132 | so(12) ⊕ so(12) (X-parity sectors, each simple, Casimir check) | 0.545 | 0.68 / 0.59 / 0.56 / 0.53 | 32 / 8 |
| ring6 x_plus | 132 | same | 0.545 | 0.61 / 0.57 / 0.49 / 0.50 | 8 / 8 |
| ring8 x_single | 240 | so(16) ⊕ so(16) | 0.533 | 0.93 / 0.59 / 0.53 / 0.52 | 64 / 32 |
| ring8 x_plus | 240 | same | 0.533 | 0.64 / 0.54 / 0.58 / 0.53 | 64 / 16 |
| h4 fermionic | 630 (block 36: so(36)) | Theorem 1 not applicable; sphere formula, N = 36 | 0.0103 | 0.027 / 0.011 / 0.0081 / 0.0098 | 256 (noise) / 64 |
| h4 qubit | 8064 (block 64: so(64), 2016) | Theorem 1 not applicable; sphere formula, N = 64 | 0.0112 | 0.020 / 0.010 / 0.013 / 0.0115 | 64 / 32 |

**Conclusions over all 26 cases:**
1. **Where Theorem 1 applies (every QAOA-type ensemble, 22 cases), the deep-circuit variance equals the
   Lie-algebraic prediction within the sampling error.** This holds for loss and gradient, from 18 to 14 400
   dimensions. So the dim g reading is meaningful in our TSP and ring experiments, with three qualifications (2–4).
2. **dim g enters with the purities and only through the ideals the state actually sees.**
   - With the uniform start, the TSP state lies in the R+ sector, so only one of the two su(60) ideals of the
     6-city city pool counts. The variance ratio city/pos at 6 cities is 1.98 (5 cities: 1.92), although
     dim g differs by 2.0 (5 cities: 4.0).
   - On the ring, the variance stays O(1): 0.545 at n = 6, 0.533 at n = 8. dim so(2n) grows like 2n², but
     P_g(O) grows with it. This is the "polynomial DLA, no BP from expressiveness" case of Ragone's Corollary 1,
     seen directly.
3. **The full-space dim g can be the wrong number.** H4: the qubit pool generates dim 8064 on the full space,
   12.8× the fermionic pool's 630, but the deep-circuit loss variances are 0.0112 vs 0.0103 (measured 0.0115 vs
   0.0098). What sets the variance is the reachable block and its algebra: N = 64 vs 36, so(N), in the exact sphere
   formula. Here Theorem 1 does not even apply, because neither O nor ρ lies in ig. This supports direction B
   ("the algebra the state sees") over the full dim g.
4. **dim g governs the variance only beyond a depth L\*.**
   - L* is 2–16 layers for city and pos pools, 32–64 for G_all, 8–64 on the rings, and 32–256 for H4.
   - Below L*, the variance can be smaller (TSP, G_all: up to 14× at depth 2) or larger (ring8: 1.7× at depth
     16; H4: 5–13× at depth 2–4) than the deep value.
   - The ADAPT runs of P3 reach their targets at step 0–9, mostly below L*. So the dim g ↔ BP statement
     concerns deep randomly initialised circuits, not the circuits ADAPT grows. This is consistent with P3's weak
     within-size correlation between dim g and the cost to target (Section 3.1).
5. **For n-scaling (barren plateaus):**
   - pos pool: u((n−1)!), so the deep-circuit variance ∝ 1/(n−1)! up to purities, a BP by Corollary 1;
   - city pool: two su((n−1)!/2) ideals, of which the state sees one; still factorial;
   - ring P_X: polynomial, no BP from expressiveness, confirmed numerically for n = 6, 8;
   - molecules: set by the reachable block N, which grows combinatorially with orbitals and electrons.

### 3.3 Probe P4: DLA in the loop (`hpcqc probe p4`; `reports/generated/probe_p4.json`)

**How.** `configs/probe/p4.yaml`, presets tsp4f, tsp5f (city, pos), ring6 (x_single), maxcut6 (multi_qubit) and h4
(fermionic, qubit); learning seeds; BFGS; inline exact DLA (cap 30 s), 30-min wall limit per run (P23). There are
104 runs, one instance per problem, so every comparison is anecdotal. They ran 04:03–04:18 with 4 jobs,
alongside the wall study. Cost = budget units to target, compared with the base method on the same instance
(ratio < 1 means cheaper).

**Results:**

| variant | effect |
|---|---|
| (a) `dla_weight` c ∈ {−0.5, 0.5, 1} | H4 qubit 0.78 / 1.01 / 0.81; ring6 1.0 / 1.0 / 0.80; H4 fermionic 0.99 / 1.0 / **1.55**; TSP, maxcut6 ≈ 1.0 |
| (b) algebra-aware λ ∈ {−1, 0.1, 1, 10} | H4 qubit fails / **0.69** / 1.28 / 1.18; ring6 fails / 1.0 / 1.0 / 0.80; H4 fermionic fails / 1.0 / 1.0 / **1.43**. λ = −1 fails on H4 (both pools) and ring6 (r = 0.75) |
| (c) symmetry-filtered pool | maxcut6 **0.70**, same r; ring6, TSP city, H4 fermionic 1.0; tsp4f pos and H4 qubit: the filter keeps no operator (no pos or qubit-pool operator commutes with R or N, S_z), so the run makes 0 steps |
| (d) saturation stop (reuse / feedback) | reuse ≈ 1.0 (ring6 1.02); feedback ≈ 1.0, except ring6, which fails (r = 0.81 after 218 layers) |
| (e) algebraic pruning vs plain pruning | identical to plain pruning everywhere (no pruning event changed the algebra) |

**Other observations:**
- On tsp4f and tsp5f with the city pool, every variant selects exactly the same operators as plain ADAPT-QAOA.
  With pools of 6 and 10 operators, the DLA terms never change the argmax.
- tsp5f with the pos pool: every arm stops at step 0. This is the ADAPT-QAOA ε / cost-scale issue of Section 3.1
  (preset seed 9101).
- **Classical cost.** On maxcut6, the DLA-scored selections take 42–76 s of wall time against 0.6–0.7 s for the
  base, about 100× slower. The difference is the Δdim computed per candidate; the in-loop DLA itself is only
  0.4–0.6 s. Elsewhere the DLA time is < 1 s.

**Reading for the direction decision (D).** There is no consistent gain: the same variant saves 20–30 % on one
problem and costs 40–55 % more on another. The only clean saving is the symmetry filter on maxcut6, and that comes
from a smaller pool (fewer candidates to score), not from the algebra. The filter also needs a fallback when it
empties the pool. Direction D is not supported by this probe as it stands. A test with several seeds per problem
would be needed before claiming any effect.

### 3.4 Every method on its own: `hpcqc demo` (2026-12-08)

How it was run:
- `hpcqc demo --all --jobs 6 --device cpu --timeout 600`. Each of the 36 registered methods runs in its own
  process on a small default problem (table in `src/hpcqc/experiments/demo.py`, `DEMOS`).
- The machine was shared: 5 stuck P1 workers held 5 of 22 cores, and the GPU was hung (Section 4.1 caveats). So
  everything ran on the CPU, including the Family 4 adapters (torch `device=cpu`).
- Methods fixed after the first pass were rerun with `--fresh`; the four Family 4 timeouts were rerun with
  `--timeout 2400`.
- Each method writes its JSON, a six-panel figure and `status.json` to `results/demo/<method>/`. The overview is
  `results/demo/SUMMARY.md` and `overview.png`.
- Verdicts are computed from the JSON:
  - **OK**: the problem's target was reached;
  - **RUNS**: the final energy is below step 0 (the start state), but the target was not reached;
  - **NO PROGRESS**: the final energy is not below step 0.

Result, after the fixes below (Family 4 CPU reruns: see `results/demo/SUMMARY.md`):

| family | OK | RUNS | NO PROGRESS | notes |
|---|---|---|---|---|
| 0 static and controls | qaoa, qaoa_layerwise, hea_vqe, random_adapt (5/5 seeds) | — | — | |
| 1 grow | all 14 | — | — | adapt_qaoa / dynamic / geo stop at r = 0.984, p_opt = 0.5 on maxcut6 s9000 (the stationary point already noted in Section 3) |
| 2 grow + prune | pruned_adapt (maxcut8), ha_adapt, algebraic_prune | pect (H4 err 1.5e-2), quantum_dropout (r 0.923), vans (TFIM-4 err 5.1e-2) | — | |
| 3 feedback | falqon, fqa (tsp5f, city drivers), nova_adapt (H4, chemical accuracy at step 32) | falqon_c (tsp4p, feasible 0.13; placeholder H_p) | — | |
| 4 search (2000 evaluations, CPU) | rl_qas, tensorrl_qas (H2) | — | crlqas, evqe (return the HF circuit: err = 2.05e-2 = HF error) | gqe, conditional_gqe, dqas, quantumnas: > 600 s on the CPU (Conditional-GQE took 83 s on the GPU in Section 5) |

Bugs found by the demos (each fixed, with a regression test or a check):
1. **NoVa-ADAPT never moved on molecules.**
   - Cause: fermionic excitations are not involutory, so the angle fell back to a 5-point scan on [−π/2, π/2].
     From HF the best angle is small (about 0.1), so θ = 0 won, the energy stayed at E_HF, and the same operator
     was selected for 40 steps.
   - Fix: these generators satisfy G³ = G, so E(θ) = a0 + a1 cos θ + b1 sin θ + a2 cos 2θ + b2 sin 2θ. E(0)
     plus 4 energies at θ = 2πj/5 fix the curve exactly (4 budget units), and its minimum is taken.
   - Result: H4 reaches chemical accuracy at step 32 (before: never).
   - Tests: `tests/integration/test_nova_angle.py` (200 random trig-2 curves; H4 end to end).
   - **Consequence: the "molecules NoVa-ADAPT" row of the Section 4.1 wall table (target "never") came from this
     bug and is invalid; rerun pending.** MaxCut NoVa runs are not affected: Pauli generators are involutory and
     use the exact 2-point rule.
2. **DLA-in-the-loop selection crashed when the DLA ran in its worker process** (adapt_dla_weight,
   adapt_algebra_aware).
   - Cause: `delta` deep-copies the closure for a trial candidate. The copy also tried to pickle the closure's
     progress hook, a `multiprocessing.Value`, which Python forbids outside inheritance. The worker answered
     `{"error": …}`, and the selection code took that dict as a number.
   - Fix: trial copies are made without the hook (`tracker._trial_copy`), which also stops a trial from moving
     the logged lower bound. A non-numeric answer now counts as "unknown".
   - Probe P4 is not affected: it ran the DLA in-process (`worker: false`).
3. **VAns could not entangle.**
   - Cause: the two-qubit block was CNOT·RZ_c·RX_t·CNOT. Both rotations commute with that CNOT, so the block was
     a product of local rotations. All angles also started at 0, and |0000⟩ is a stationary point of the TFIM, so
     BFGS stopped at iteration 0 and every insertion was rejected (NO PROGRESS, err 0.43).
   - Fix: ported qvans `utilities/idinserter.py` (commit 6ee1139). The two-qubit block is now CNOT, RZ RX RZ on
     the control, RX RZ RX on the target, CNOT; new angles are ±ε with ε = 0.1 and random signs.
   - Result: blocks are accepted and the error goes from 0.43 to 0.051 (the best product state gives 0.06). VAns
     still stalls after about 4 accepted blocks.
   - Still TODO(verify): the simplifier against qvans `simplifier.py`, and the 1 + floor(Exp(rate)) blocks per
     step.
4. **AHWO-QAOA started from the uniform state over all 9 qubits** on `tsp4p` (P(feasible) = 0.012). The
   Hamming-weight-preserving pool kept it at exactly 0.012, so it never reached the target.
   - Fix: problems whose start state lies in the feasible subspace get the tag `feasible_start`. These are the
     one-hot ring-XY encoding, with the same penalty Hamiltonian and a start in the uniform superposition of
     valid tours. AHWO requires the tag.
   - Result: on `tsp4xy` feasibility is 1.000 at every step and the optimal tour is reached at step 2.
5. **Run start-up took 10–35 s** because the logger imported PennyLane only to record its version. It now reads
   package metadata: an ADAPT-QAOA demo takes 8 s instead of 2 min. (The first import of Matplotlib or PennyLane
   from `/mnt/c` can also take about 17 s with a cold file cache; the second import takes 0.5 s.)

Reproduce: `hpcqc demo --all --jobs 6 --device cpu` (or `hpcqc demo <method>`), then `hpcqc demo --plot-only`.

### 3.5 Estimates before running, the standard dashboard, CNOT counts (2026-12-08 midday)

What was built and how it was checked:
- **`hpcqc estimate`.** Laptop and A100 time, memory, and the DLA overhead, per method, problem type and size.
  - Basis, in order of preference:
    1. measured wall-study runs at that size: the cumulative time after every round, read at the run's round limit
       (`reports/generated/walls_measured.json`, snapshot of `results/walls/*.jsonl`);
    2. interpolation between measured sizes;
    3. the fitted wall-study model above the largest finished size;
    4. P1 anchors for one-hot TSP.
  - DLA overhead: added seconds per run from the P1 pairs with and without the DLA, per method where measured and per
    class (fixed generator set or growing ADAPT set) otherwise. It is clipped to rounds × cap + 60 s, the most the
    default worker mode can add.
  - A100: RTX ÷ 6 on GPU-sized runs, an assumption. The DLA part gets no A100 speed-up, because it is CPU work.
  - Tables: `reports/generated/estimates.md` and `reports/generated/estimates_dla.md`.
  - `demo`, `learn` and `run` refuse a run estimated above `--max-time` (30 min for demo/learn, 1 h per run for run)
    or above the laptop memory, unless `--force`.
  - Tests: `tests/unit/test_estimate.py`. Every demo method has an estimate; times grow with size; the DLA is CPU-only on
    the A100; the guard stops one-hot TSP-6 FALQON (≫ 64 days).
- **First version rejected.** Fits extrapolated downwards and P1 DLA factors applied as multipliers gave times that
  fall with size (layerwise QAOA on MaxCut: 27 s at 8 qubits, 17 s at 12) and DLA ranges up to ×130 (random ADAPT on
  maxcut6: 34 min predicted, about 11 s measured in P1). Hence measured-first and additive DLA cost (P32).
- **`hpcqc figures`.** The thesis metric suite, following presentation v2, slide 11 (convergence, convergence cost,
  energy, circuit cost, feasibility, gradient variance, dim(DLA)) and slide 13 (saturation-vs-convergence timing).
  - It draws from flattened rows, so any number of result directories or CSVs combine into one dashboard per problem.
  - Each group is drawn as the median with the 25–75 % band over seeds or instances.
  - `steps.csv` and `runs.csv` are written next to each figure.
  - The demo figures are now the same dashboard.
- **CNOT count per step** (`src/hpcqc/core/circuit_cost.py`, column `cnots`). Every generator is decomposed into Pauli
  strings and each string is charged 2(w − 1) CNOTs (naive gadget, uncompiled upper bound).
  - Diagonals are decomposed by Walsh–Hadamard transform; antisymmetric and sparse generators band by band.
  - Checked: X0X1 → 2; MaxCut-6 H_C → 18 (9 edges); H2 single excitation → 8; double → 48.
  - Feasible-subspace TSP has no qubit circuit, so the count is None.

First observations from the dashboards (small demos; to be measured properly in E2):
- **dim g saturates before convergence.** random_adapt on maxcut6, 3 seeds: dim g stops growing at steps 12, 13
  and 9 (exact: 2046, and 4095 = dim su(64), the full algebra, twice); the target is reached at steps 23, 19 and 21
  (`results/demo/random_adapt/random_adapt.png`, panel j). On H4, tetris_adapt and qubit_adapt reach the target
  before their algebra stops growing (steps 8 / 11 and 14 / 23); NoVa-ADAPT after it (32 / 38)
  (`results/demo/compare_h4/dashboard.png`).
- **NoVa-ADAPT's metric rank stays at 10–12 while its parameters grow to 40** (H4). Most of its angles are
  redundant directions, consistent with never re-optimising old angles. ADAPT-VQE's rank stays equal to its
  parameter count to step 18.

Caveats:
- All of today's demo timings are inflated: the GPU has been hung since about 07:05, and 5 stuck P1 workers are
  still running (a CLI call now spends 25–60 s outside the run; random_adapt maxcut6 took 10–27 s instead of the 2 s
  measured in P1). The estimator is calibrated on the clean wall study, not on today's runs.
- The four Family 4 demos that ran into the 40 min timeout (gqe, conditional_gqe, dqas, quantumnas) used a few
  percent of one CPU; their adapters were probably blocked on the hung GPU. This says nothing about CPU speed.
  - The demo timeout used to leave the adapter grandchildren running as orphans (4 found and stopped). Each method
    now runs in its own process group, and the whole group is stopped on timeout.

Reproduce: `hpcqc estimate --refresh --table` and `hpcqc estimate --table --dla`; `hpcqc demo random_adapt --seeds 0,1,2`;
`hpcqc figures results/demo/adapt_vqe results/demo/qubit_adapt results/demo/nova_adapt results/demo/tetris_adapt
--out results/demo/compare_h4`.

### 3.6 Paper check of the methods without official code (2026-12-08 afternoon)

Status: all verdicts below were fixed the same evening; Section 3.7 has the fixes, the reruns and what the reruns found.

Method: each reimplemented method compared line by line with its paper. Before this check the code followed the
plan's one-line descriptions (taken from the review chapter) and web-search snippets; **no paper had been read in
full** (the first honest answer to "did you read the papers?" was no). Sources: the PDFs in `Thesis/Papers/`
(01–14) plus four papers not in that folder, fetched from arXiv: Dynamic-ADAPT-QAOA (2309.00047), AHWO
(2601.01516), FQA (2303.02917), QEB-ADAPT (2011.10540), FALQON-C (2406.08169; the local paper 14 is the follow-up
FALQON-IC). Text extracted with pypdf.

Verdicts: **match** = same rule; **minor** = same algorithm, a setting or stop rule differs; **differs** = the
selection, pruning or update rule is not the paper's; **bug** = the code does not do what its own docstring says.

| method | verdict | what the paper does (section) | what our code does |
|---|---|---|---|
| adapt_vqe | minor | stop when the *norm* of the pool gradient < ε (Grimsley Sec. "Algorithm", step 6); pool = **generalized** spin-complemented singles/doubles (all p,q,r,s, not only occupied→virtual), one parameter per spin-complement pair | stop on max\|g\| (spec 7); pool = occupied→virtual excitations, one parameter each (spec 6.5, pilot values depend on it) |
| adapt_qaoa | minor | pool keeps only strings that commute with F = ⊗X (even number of Y/Z): {X_i, ΣX} ∪ {XX, YY, ZZ, YZ, ZY}; stop on gradient norm; Nelder–Mead | spec pool of size 2n+2+9n(n−1)/2 includes the F-odd strings (their gradient is exactly 0, so the choice is the same but the selection budget is ≈ 2× too large); max\|g\|; BFGS |
| qubit_adapt | match | JW strings of the excitations, Z chains removed, odd #Y (Tang Sec. II) | same |
| qubit_minimal pool | missing | {V_j}_n = {Z_n{V}_{n−1}, iY_n, iY_{n−1}}, {V}_2 = {iZ_2Y_1, iY_2}; or {G_j}: iZ_{k+1}Y_k and iY_k (k ≠ 1) (App. B, C) | listed in the pool table but not built |
| qeb_adapt | minor | pool = **all** unique single and double qubit excitations, C(N,2)+3C(N,4) = 238 for H4; optional spin-complement partner with its own parameter; stop when the best ΔE < ε (n = 1 case) | occupied→virtual, spin-conserving QEs only (26 for H4); no spin complement; stop on max\|g\| |
| ceo_adapt | **bug** | OVP-CEO = QE₁ ± QE₂ for every 4-orbital set (opposite spin: 2 QEs → 2 CEOs; same spin: 3 QEs → 6) over *all* orbitals, plus all single QEs; the default CEO-ADAPT-VQE* takes the MVP-CEO whenever > 1 QE has a nonzero gradient (Sec. II B 4) | built from the occupied→virtual QEB doubles only: each 4-orbital set has one such QE, so **no CEO is ever formed and singles are dropped**. H4: `ceo_ovp` = the 18 QEB doubles, 0 CEOs, 0 singles; LiH-12q: 76 QEB doubles. ceo_adapt has been "QEB-doubles ADAPT" |
| tetris_adapt | match | add operators by descending \|g\| with disjoint support until none with nonzero gradient is left (Sec. II C, step 4′); qubit and QE pools; stop on gradient norm 1e-7 | same rule; default molecular pool is fermionic (support includes the JW Z chain) |
| geo_adapt | differs | score \|(F⁻¹g)_j\|, F_ij = Cov(O_i,O_j) (match); stop when ‖g̃‖_F = √(gᵀF⁻¹g) < ε; **skip the append if the same operator wins twice in a row**; inner optimiser = QNGD with fixed κ steps (Alg. 1) | regularised (F + 10⁻³I)⁻¹; stop on max\|ν\|; always appends; BFGS. `geo_adapt_diag` is our own variant |
| dynamic_adapt_qaoa | **differs** | pick A_p = argmax\|G_p(0;A)\| at ψ (no cost layer). If A_p is a Pauli string, split H = H₋ + H₊ (H₊ anticommutes with A_p), measure B = ⟨iA H₊⟩, C = ⟨A H₊²⟩, D = ⟨iA H₊³⟩; **drop the cost layer iff \|C\| ≤ δ₁ and B·D > δ₂** (γ* = 0 is a local minimum). Otherwise re-score at γ = ±γ̃ (γ̃ = 0.1) and take argmax of max(\|G(+γ̃)\|, \|G(−γ̃)\|) (Alg. 1, Eq. 16–18); stop on \|E_{p−1} − E_p\| < ε, they use P = 12 | compares the best gradient with a cost layer at γ₀ = 0.01 against the best without and takes the larger. Not the paper's criterion |
| ahwo_qaoa | **differs** | fixed-p QAOA whose mixer is a **growing sum** H_m ← H_m + M_j (plus ΣX on unconstrained qubits); M_j chosen by the resulting energy (Fig. 2: argmin ⟨ψ′\|M_i† H_c M_i\|ψ′⟩), not by a gradient; pool = sparse O(n) chain of Hamming Weight Operators from a prefix search (App. A); tested on portfolio and jet clustering (one linear constraint), **not on TSP** | ADAPT-QAOA layers (one new layer per step, gradient selection) with all 4-qubit rectangle exchanges (real part = Eq. 9 for the row/column constraints) **plus imaginary parts the paper does not have**. Our TSP version is an adaptation, not a reproduction |
| pect | differs | pruned parameters go to 0 (gate removed) — matches, so the old TODO is answered; prune **every** \|θ\| below a threshold H, with H halved if K > 1.1 N_p and doubled if K < 0.9 N_p (Alg. 1); regrow K slots per layer in proportion to the survivors (Eq. 1); start angles uniform in [0, 4π] (H⁽⁰⁾ = 0.01) | prune a fixed k_p smallest, regrow uniformly at random, start at 0 |
| quantum_dropout | minor | drop R = 50 % of the clauses, chosen from an "available subset" (clauses not violated by the low-lying local minima found by SA); same mask in all layers or different per layer | p_drop = 0.3 from all clauses; same/different masks match |
| vans | differs | per iteration: insert → rules 1–5 → optimise → rule 6 (remove gates whose removal raises the cost by less than a threshold) → Metropolis accept with exp(−β ΔC/C₀); rule 5 compiles ≥ 3 rotations into Rz Rx Rz; two-qubit gates placed preferably on weakly connected pairs (Sec. II, Alg. 1) | rules 1–4 match; rule 5 missing; rule 6 replaced by "tiny angle"; order optimise → simplify → optimise; greedy accept (only if E drops); uniform placement |
| pruned_adapt | differs | decision factor f_i = e^{−α i/N}/θ_i² over **all** operators (α ≈ 10); the max-f operator is removed if \|θ_j\| < τ = 0.1·mean(\|θ\| of the last N_L = 4); no re-optimisation, **no undo** (Eq. 2–5, Alg. 1) | τ matches; candidate = smallest \|θ\| among operators older than the last 4 (no position factor); undo if E rises > 1e-6 |
| ha_adapt | **differs** (placeholder) | per candidate a 1-D VQE against its sub-Hamiltonian H_i (terms sharing an orbital index) → θ*_i; **score \|h_i sin 2θ*_i\|** (h_i = the matching one-/two-electron integral); append with θ*_i as warm start; stop when ‖θ*‖ < 10⁻⁴; prune **all** operators with \|θ\| < tol that lie before the last operator with \|θ\| > tol, re-optimise, halve tol if E rose > 10⁻⁷ Ha (tol₀ = 5·10⁻⁴) (Sec. 3, Steps 1–7) | gradient selection; remove the one operator with the smallest E(θ_l→0) − E if below 0.1·max\|g\| |
| falqon | match | β₁ = 0, β_{k+1} = −⟨i[H_d,H_p]⟩, layer U_d(β)U_p (Magann Fig. 1) | same |
| fqa | **differs** | one driver: H_d = T (hopping, Hubbard) or H_d = H₁ (one-body part, molecules); start in the driver's ground state in the right sector; Δt ≤ 1/(4‖H_p‖‖H_d‖²); the multi-parameter form (App. B) splits T into 4 commuting groups with one β each | one β per pool operator (city swaps, fermionic excitations, exchange, X_i); start = HF / problem default. This is our own multi-driver generalisation |
| falqon_c | **differs** | circuit cost layer uses the **cost only**, e^{−iH_cΔt}; the feedback uses the Lyapunov operator L = H_c + Σ_j γ_j H_p^{(j)}: ζ_{k+1} = −K f(Δt⟨i[H_m, L]⟩), ζ₁ = ζ_init (Rahman 2024 Sec. 3, Eq. 13, 15) | plain FALQON on H_c + λ·penalty (penalty in the circuit as well as in the signal) |
| nova_adapt | differs | η_n = −γ ∂E/∂θ with a constant γ (runs: γ = 1 and 0.75), or the Newton step γ* = −(∂²E/∂η²)⁻¹, or the safe γ = 1/(4‖H‖‖A‖²) (Eq. 5–10) | default `exact_1d` (exact line minimum, not in the paper); `gradient_step` with η = 1 is the paper's constant-γ rule |

Not checked line by line: Family 4 (official codes run unchanged through adapters; only their settings are ours,
Section 5) and quantum dropout's tutorial port (checked against the paper only).

Consequences for results already in this file:
- Every number for **ceo_adapt**, **ha_adapt**, **dynamic_adapt_qaoa**, **fqa**, **falqon_c** and **ahwo_qaoa** so far
  describes our variant, not the paper's method (Sections 3.4, 3.5, 4.1 wall study, P1/P3/P4 where they appear).
- nova_adapt numbers are for the exact line search (stronger than the paper's rule).
- The adapt_vqe / qubit_adapt / tetris_adapt numbers stand (pool scope is a spec decision, see below).

Reproduce: the paper text is extracted with `python3 -c "import pypdf…"` into a scratch folder; the CEO count with
`from hpcqc.problems.molecules import ceo_pools; len(ceo_pools(8, 4))` (18, all named `q…`, none `ceo…`).

### 3.7 Fixing the methods to their papers, and what the reruns found (2026-12-08 evening)

Method: every method with a **bug**/**differs**/**minor** verdict in Section 3.6 was rewritten from the paper text
(sections and equations in each docstring). The previous rule stays available under its own name, so earlier
numbers can be reproduced. Then the demos of all 24 changed methods were rerun with the DLA on
(`hpcqc demo <list> --isolated --jobs 4 --fresh`), plus the fast and slow test suites.

**Name mapping (which name gives which rule):**

| name now | rule | earlier numbers in this file under the same name |
|---|---|---|
| `ceo_adapt` / `ceo_adapt_ovp` | CEO-ADAPT-VQE* (MVP when > 1 QE gradient ≠ 0) / OVP-CEOs only | were QEB-doubles ADAPT (bug) |
| `qeb_adapt` | pool `qeb_all` (238 QEs for H4) | pool of 26 occupied→virtual QEs |
| `geo_adapt` / `geo_adapt_bfgs` / `geo_adapt_spec` / `geo_adapt_diag` | paper (pinv, √(gᵀF⁻¹g) stop, skip repeat, QNGD) / same with BFGS / spec 7 (ridge 1e-3, max\|ν\| stop, BFGS) / spec 7 diagonal | `geo_adapt` = today's `geo_adapt_spec` |
| `pruned_adapt` / `pruned_adapt_spec` | paper / spec 7 rule | `pruned_adapt` = today's `pruned_adapt_spec` |
| `ha_adapt` / `ha_adapt_placeholder` | paper / earlier placeholder | `ha_adapt` = placeholder |
| `fqa` / `fqa_multi` / `fqa_pool` | paper single driver / App. B commuting groups / one β per pool operator | `fqa` = today's `fqa_pool` |
| `ahwo_qaoa` / `ahwo_adapt_qaoa` | paper (growing mixer sum) / ADAPT-QAOA with the Hamming-weight pool | `ahwo_qaoa` = today's `ahwo_adapt_qaoa` |
| `nova_adapt` / `nova_adapt_newton` / `nova_adapt_linesearch` | γ = 1 / Newton γ* / exact 1-D minimum | `nova_adapt` = line search |
| `falqon_c`, `dynamic_adapt_qaoa`, `pect`, `vans`, `quantum_dropout` | paper (no old variant kept) | earlier numbers describe the old rules |

The probe configs P1 and P4 now name `pruned_adapt_spec` and `geo_adapt_spec`: they are spec experiments, and their
JSONs (run under the old names) are the same rules. The wall study (Section 4.1, `scripts/bench/walls.py`) ran the
old rules for every method in the table above. Its walls for those methods have to be re-measured before they are
used for the paper methods.

**Demo results after the fixes** (default demo problem, seed 0):

| method | problem | result | before the fix |
|---|---|---|---|
| ceo_adapt | h4 | chemical accuracy at step 8, FCI (error 7e-10) | — (bug) |
| ceo_adapt_ovp / qeb_adapt / adapt_vqe | h4 | step 10 / 10 / 10 | |
| nova_adapt (γ = 1) / newton / linesearch | h4 | chemical accuracy at step 43 / 33 / 32 | line search 32 |
| dynamic_adapt_qaoa | maxcut6 | r 0.984 in 4 steps, **0 cost layers**, 4 parameters (adapt_qaoa: 8) | 8 parameters |
| geo_adapt (paper) | h4 / maxcut6 | step 15 (QNGD, later jumps) / **r 1.000, p_opt 0.99 at step 4** | maxcut6 r 0.984 |
| geo_adapt_bfgs | h4 / maxcut6 | step 10, FCI / r 0.928, stops "stalled" | |
| geo_adapt_spec | maxcut6 | r 0.970, runs to p_max = 40 (see item 2) | |
| pruned_adapt (paper) | h4 | chemical accuracy at step 10, stops on a cycle (error 1.44 mHa) | |
| ha_adapt (paper) | h4 | chemical accuracy at step 11, error 7e-11 | placeholder: step 10 |
| fqa (paper) | h4d, 2000 layers, Δt = 0.01 | error 0.331 Ha, monotone (slow) | |
| fqa_multi | hubbard2x2d, 1000 layers | error 1.1e-2 | |
| fqa_pool | tsp5f | p_opt 0.85, feasible 1 | |
| falqon_c (paper) | tsp4p, 200 layers | monotone, r 0.982, feasible 0.071, p_opt 0 | feasible 0.13 (H_c + λ·penalty in the circuit) |
| ahwo_qaoa (paper) | tsp4xy | feasible 1.000, p_opt 1.000 at step 2 | |
| pect (paper) | h4 | error 7.7e-3, stops on oscillation | 1.5e-2 |
| vans (paper / qvans) | tfim4 | error 1.3e-4 at step 4 | 5.1e-2 |
| quantum_dropout (paper) | maxcut6, p = 4 | r 0.857, p_opt 0.19 | r 0.923 (Bernoulli 0.3 over all clauses) |

**New findings from the fixes and the reruns:**

1. **Natural-gradient selection picks operators with zero gradient (Geo-ADAPT, MaxCut).** On maxcut6, both the
   spec rule ((F + 10⁻³I)⁻¹g) and the paper rule (pinv F · g) select Z_iZ_j operators whose gradient is exactly 0
   (|g| ≈ 1e-16) but whose |ν_j| is the largest in the pool (0.83–2.9). The off-diagonal metric entries carry the
   gradients of the other operators into ν_j. Appending one such operator cannot lower the energy to first order,
   because only the combined natural direction does. Consequences:
   - `geo_adapt_spec` appends Z1Z4 36 times with no energy change and never stops (max|ν| stays ≈ 0.9);
   - `geo_adapt_bfgs` deadlocks (item 2);
   - the paper rule with QNGD reached r = 1.000 in 4 steps before any such pick on this instance, which is luck of
     the path, not a property.
   This bears on H5 (geometric vs gradient selection) and must be visible in E2: log |g_j*| of the chosen operator
   together with |ν_j*|.
   Reproduce: `hpcqc demo geo_adapt_spec -vv`; `hpcqc demo geo_adapt_bfgs --problem maxcut6 -vv`, `geo:` lines
   (top: name, |ν|, |g|).
2. **The paper's skip-repeat rule needs a moving inner loop.** Sohail Alg. 1 skips the append when the same operator
   wins twice and optimises instead. With a converged BFGS that optimisation changes nothing, so the same operator
   wins forever. On maxcut6, `geo_adapt_bfgs` ran 33 identical "reoptimize" steps to p_max. Fix: stop with
   "stalled" when a re-optimisation left E unchanged (1e-10). The paper's 5-step QNGD inner loop does move the state.
3. **Pruned-ADAPT cycles without the paper's stop criteria.** The decision factor with no undo removed the newest
   operator and re-added it forever on H4, including a 2-cycle. Paper criteria 1 (newest |θ| ≈ 0) and 3 (the same
   operator removed and re-added), with 3 generalised to any repeated layer sequence, end it: H4 stops at chemical
   accuracy. Reproduce: `hpcqc demo pruned_adapt -vv`.
4. **Quantum dropout's compatible clause set is empty when too many excited states are used.** With the 10 lowest
   excited states, every clause of maxcut6 is violated by at least one of them, so nothing can be dropped. The
   default is 4 (two Z₂ pairs). The paper takes the states from a few SA runs, so its set size is not fixed.
   Reproduce: `DropoutPolicy._candidates` with `n_ex` = 4 / 10 on maxcut6/8/10.
5. **Geo-ADAPT QNGD diverges with a tiny pseudo-inverse cutoff.** With rcond 1e-10 the H4 energy rose to an
   error of 0.23 Ha after reaching chemical accuracy. rcond = 1e-6 removes the divergence; occasional jumps remain,
   in line with the paper's step-size sensitivity.
6. **Tang's minimal pool is "complete" in the transitive sense, not so(2ⁿ).** {Z_{k+1}Y_k, Y_k} (2n − 2
   operators) does not generate so(2ⁿ). Its completeness criterion is that the group acts transitively on the
   real unit sphere, i.e. the tangent space at a real state has rank 2ⁿ − 1. Test: `tests/unit/test_vans_rules.py` (n
   = 2, 3, 4).
7. **Dynamic-ADAPT-QAOA drops every cost layer on maxcut6.** The B/C/D test found γ* = 0 a local minimum at every
   step. The result is the same energy as ADAPT-QAOA with half the parameters (4 vs 8) and less budget (1640 vs
   2062 units).
8. **NoVa-ADAPT with the paper's γ = 1 needs more steps** on H4 (43) than the Newton step (33) or our exact line
   search (32). Earlier NoVa numbers in this file are for the line search.
9. **Real-coefficient generators in the exact DLA** (found by the reruns: AHWO's single cost terms c_k Z_k, and
   FQA's molecular H and driver H₁, were rejected as "not a small rational"). These were the first methods to put
   such operators in the circuit; earlier smoke tests ran with `--no-dla`.
   - Single Pauli terms are marked generic (the coefficient only rescales the generator).
   - The molecular H and H₁ use **value-keyed generic weights** (`PauliSum(by_value=True)`): the GF(p) weight is a
     function of |c| (rounded to 1e-10) and the draw, sign kept. Terms with equal coefficients (spin symmetry) keep
     equal weights in every generator. The linear relation H = H₁ + H₂ is not kept (a string's coefficient in H
     sums its one- and two-body parts), the usual limit of generic weights.
   - Check: H₂ with {H, H₁}: dim 5 (full), u(2) = 4 on the 2-state block, the same for draws 0, 1 and both.
10. **FALQON-C keeps a lower feasible probability than the penalty-in-the-circuit version** on tsp4p (0.071 vs
    0.13 after 200 layers). The Lyapunov feedback lowers E monotonically, but the cost-only circuit does not push
    the state into the feasible space within 200 layers at K = 1.

Reproduce all demos: `hpcqc demo ceo_adapt,ceo_adapt_ovp,qeb_adapt,falqon_c,nova_adapt,nova_adapt_newton,
nova_adapt_linesearch,dynamic_adapt_qaoa,pruned_adapt,pruned_adapt_spec,ha_adapt,ha_adapt_placeholder,fqa_multi,
fqa_pool,ahwo_qaoa,ahwo_adapt_qaoa,pect,vans,geo_adapt,geo_adapt_bfgs,geo_adapt_diag,geo_adapt_spec,quantum_dropout
--isolated --jobs 4 --fresh` and `hpcqc demo fqa --force` (≈ 35 s; the estimate says 34 min, too high).
Tests: `pytest -q -m "not slow"` 54 passed, 1 skipped; `pytest -q -m slow` 9 passed, and `test_N10_adapters[evqe]` failed: QUEASARS raises "terminated without having evaluated any population" at 500 evaluations, because population 10 × SPSA(33) exceeds the budget before the first generation is scored. Not caused by these fixes; the test now gives EVQE the demo budget of 2000 and passes. The `hpcqc demo` estimate for `fqa` on h4d (34 min, from the old pool-driver wall runs) is about 60× too high for the single-driver paper rule (32 s).

### 3.8 Probe P5: the city-vs-position pool effect on ten instances, and the ADAPT-QAOA stop threshold (2026-12-08 evening)

Question: does the pool effect of 3.1 (the city pool, with the smaller algebra, is cheaper than the position pool)
hold on more instances, and how much of it came from ADAPT-QAOA stopping at step 0 (3.1: max|g| < eps = 1e-3 at the
trial angle γ0 = 0.01)?

Setup:
- `configs/probe/p5_eps.yaml`: 288 runs on the feasible TSP, calibration seeds 1090–1099 (4 and 5 cities) and
  1090–1093 (6 cities), BFGS, DLA and metric rank off, 6 parallel jobs (2026-12-08, about 19:00, next to the stall
  job of 3.10).
- ADAPT-QAOA with three stop settings:
  - spec: eps 1e-3, γ0 0.01;
  - larger trial angle: eps 1e-3, γ0 0.1;
  - smaller threshold: eps 1e-5, γ0 0.01.
- Random ADAPT (3 seeds per instance) as the control without selection.
- Cost per instance: the budget at the first step that reaches the target (P(optimal tour) ≥ 0.5). For random
  ADAPT, the median over its 3 seeds.
- Paired comparison per instance: ratio = budget(pos) / budget(city), with a Wilcoxon signed-rank test on the log
  ratios. Exploratory: calibration seeds, no correction for multiple tests.

| method | cities | reached city / pos (of 10; 4 at 6 cities) | step-0 stops city / pos | median pos/city ratio [min, max] | city cheaper | Wilcoxon p |
|---|---|---|---|---|---|---|
| ADAPT-QAOA, spec | 4 | 7 / 6 | 3 / 4 | 1.05 [0.83, 1.10] | 4 of 5 | 0.63 |
| ADAPT-QAOA, spec | 5 | 8 / 7 | 2 / 3 | 1.68 [0.45, 3.89] | 4 of 7 | 0.38 |
| ADAPT-QAOA, spec | 6 | 4 / 4 | 0 / 0 | 1.17 [0.36, 1.35] | 3 of 4 | – |
| ADAPT-QAOA, γ0 0.1 | 4 | 9 / 9 | 1 / 1 | 1.05 [0.83, 1.10] | 6 of 8 | 0.71 |
| ADAPT-QAOA, γ0 0.1 | 5 | 10 / 10 | 0 / 0 | 1.47 [0.18, 3.89] | 6 of 10 | 0.63 |
| ADAPT-QAOA, γ0 0.1 | 6 | 4 / 4 | 0 / 0 | 1.17 [0.28, 1.35] | 3 of 4 | – |
| ADAPT-QAOA, eps 1e-5 | 4 | 10 / 10 | 0 / 0 | 1.05 [0.83, 1.12] | 7 of 9 | 0.55 |
| ADAPT-QAOA, eps 1e-5 | 5 | 10 / 10 | 0 / 0 | 1.28 [0.18, 3.89] | 5 of 10 | 0.70 |
| ADAPT-QAOA, eps 1e-5 | 6 | 4 / 4 | 0 / 0 | 1.17 [0.36, 1.35] | 3 of 4 | – |
| random ADAPT | 4 | 10 / 10 | 0 / 0 | 0.84 [0.22, 1.05] | 2 of 9 | 0.039 |
| random ADAPT | 5 | 10 / 10 | 0 / 0 | **2.11 [1.54, 8.83]** | **10 of 10** | **0.002** |
| random ADAPT | 6 | 4 / 4 | 0 / 0 | 2.01 [1.57, 4.03] | 4 of 4 | – |

On TSP-4, seed 1090 meets the target with the start state (both pools at budget 0); it is left out of the ratios.

Findings:
1. **The step-0 stops are a threshold artefact**, as 3.1 suspected. With the spec setting, 3–4 of 10 TSP-4 runs
   and 2–3 of 10 TSP-5 runs stopped at step 0, so only 6–8 instances reached the target. eps = 1e-5 removes every
   step-0 stop (10 of 10 reached at every size); γ0 = 0.1 leaves one per pool at TSP-4. The stall classification
   (3.10) shows that these runs stopped while a new cost + mixer layer still saw the gradient.
2. **Without selection the pool effect is strong.** Random ADAPT: the city pool is cheaper on 10 of 10 TSP-5
   instances (median ratio 2.11, p = 0.002) and on 4 of 4 TSP-6 instances (2.01). TSP-4 is the exception: there
   the position pool is cheaper (city cheaper on 2 of 9, median 0.84, p = 0.04).
3. **With gradient selection the effect mostly disappears.** ADAPT-QAOA with the threshold fixed: city cheaper on
   5–6 of 10 TSP-5 instances (median ratio 1.28–1.47, p = 0.6–0.7), ratio 1.05 at TSP-4, 3 of 4 at TSP-6 (median
   1.17).

→ The ADAPT-QAOA side of the pool signal in 3.1 (908 vs 2479 at TSP-5) rested on two instances, one of them the
step-0 artefact, and it does not hold on ten. What holds is narrower: **the pool's algebra predicts the cost of
growth without selection; gradient selection largely compensates for the larger pool.** This is the reading the
direction document kept as the fallback ("the algebra explains random growth, not gradient-selected growth"), now
on 10 instances per size.

→ The spec's absolute eps = 1e-3 is not usable on the TSP at γ0 = 0.01. eps = 1e-5, or a threshold relative to
the cost scale, is a decision for the author and the advisor (spec §7); see Section 6.

Reproduce: `hpcqc run configs/probe/p5_eps.yaml --jobs 6`, then `scripts/bench/p5_eps_summary.py` →
`reports/generated/p5_eps_summary.md`.

### 3.9 Probe P6: pool effect with and without selection on MaxCut and H4 (2026-12-08 evening)

Question: is "gradient selection compensates for the larger pool" (3.8, TSP) general?

Setup:
- `configs/probe/p6_selection.yaml`: 272 runs, eps 1e-5 (3.8), BFGS, DLA and metric rank off, 6 parallel jobs.
- Weighted 3-regular MaxCut, n = 6 and 8, calibration seeds 1090–1099. Pools: x_plus (single X plus ΣX),
  x_single (single X), multi_qubit (Zhu 2022).
- H4 at bond lengths 1.0, 1.5, 2.0 and 2.5 Å, fermionic vs qubit pool. Each bond length is one problem, not an
  independent random instance.
- ADAPT-QAOA / ADAPT-VQE (gradient selection) and random ADAPT (3 seeds per instance, median).
- Same cost and pairing as 3.8: ratio = budget(second pool) / budget(first pool), Wilcoxon on log ratios.

**Pool sizes differ outside the TSP.** The TSP pools are size-matched: city and position have 3 / 6 / 10 operators
at 4 / 5 / 6 cities, so there the algebra is the only difference. On MaxCut the larger algebra also comes with a
larger pool (x_single 6 / 8, x_plus 7 / 9, multi_qubit 149 / 270 at n = 6 / 8), and on H4 too (fermionic 26,
qubit 160). x_plus and x_single generate the same pool algebra (ΣX is the sum of the X_i); they differ only in
offering the global mixer as one operator.

| problem | selection | first pool | second pool | both reached | median ratio [min, max] | first cheaper | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| MaxCut-6 | random | x_plus | multi_qubit | 10 | 2.82 [1.53, 5.63] | 10 of 10 | 0.002 |
| MaxCut-6 | random | x_single | multi_qubit | 10 | 1.60 [0.72, 6.52] | 8 of 10 | 0.037 |
| MaxCut-6 | random | x_plus | x_single | 10 | 1.79 [0.68, 2.96] | 8 of 10 | 0.010 |
| MaxCut-8 | random | x_plus | multi_qubit | 7 | 2.61 [1.16, 7.96] | 7 of 7 | 0.016 |
| MaxCut-8 | random | x_single | multi_qubit | 7 | 2.18 [0.76, 6.89] | 5 of 7 | 0.078 |
| MaxCut-8 | random | x_plus | x_single | 10 | 1.68 [0.78, 2.18] | 9 of 10 | 0.014 |
| MaxCut-6 | gradient | x_plus | multi_qubit | 8 | **0.32** [0.18, 0.70] | 0 of 8 | 0.008 |
| MaxCut-6 | gradient | x_single | multi_qubit | 8 | **0.40** [0.22, 0.81] | 0 of 8 | 0.008 |
| MaxCut-6 | gradient | x_plus | x_single | 10 | 0.79 [0.41, 1.90] | 2 of 10 | 0.037 |
| MaxCut-8 | gradient | x_plus | multi_qubit | 9 | **0.45** [0.18, 1.28] | 2 of 9 | 0.020 |
| MaxCut-8 | gradient | x_single | multi_qubit | 9 | **0.35** [0.15, 1.02] | 2 of 9 | 0.020 |
| MaxCut-8 | gradient | x_plus | x_single | 10 | 1.36 [0.37, 3.10] | 6 of 10 | 0.32 |
| H4 | random | fermionic | qubit | 3 | 0.94 [0.91, 1.69] | 1 of 3 | – |
| H4 | gradient | fermionic | qubit | 3 | **4.74** [2.96, 7.27] | 3 of 3 | – |

Reached the target (gradient / random): MaxCut-6 multi_qubit 8 / 10 of 10, MaxCut-8 multi_qubit 9 / 7 of 10, all
x pools 10 of 10; H4 fermionic 3 / 4 of 4, qubit 4 / 3 of 4. Medians per pool:
`reports/generated/p6_selection_summary.md`.

Findings:
1. **Random growth: the smaller pool is cheaper on MaxCut**, as on the TSP. x_plus beats multi_qubit on 10 of 10
   (n = 6) and 7 of 7 (n = 8) instances, by a factor of about 2.7. On H4 there is no difference (3 bond lengths).
2. **Gradient selection reverses it on MaxCut.** The large multi_qubit pool is cheaper on 8 of 8 (n = 6) and 7 of
   9 (n = 8) instances, by a factor of 2–3, as Zhu et al. 2022 report for ADAPT-QAOA. On H4 the smaller fermionic
   pool is 4.7× cheaper (3 of 3), as in 3.1. On the TSP there is no difference (3.8).

→ With P5, the pattern across the three families:

| family | pools differ in | random growth | gradient selection |
|---|---|---|---|
| TSP (5, 6 cities) | algebra only | smaller algebra cheaper (14 of 14; at 4 cities the opposite, 2 of 9) | no consistent difference |
| MaxCut (6, 8) | algebra and pool size | smaller pool cheaper | larger pool cheaper |
| H4 | algebra and pool size | no difference | smaller pool cheaper |

→ **The pool's algebra predicts the cost of random growth (cleanly on the size-matched TSP pools), but not the
cost of gradient-selected growth: there the sign depends on the problem.** A pre-run pool score from the algebra
alone (the direction document's exploratory analysis) can therefore not rank pools for ADAPT-type methods; at most
for random or unselected growth. This also revises 3.1's "same direction in every family", which came from one
instance per family under gradient selection.

Reproduce: `hpcqc run configs/probe/p6_selection.yaml --jobs 6`, then `scripts/bench/p6_selection_summary.py`.

### 3.10 Why runs stop: stall classification and pool floors (2026-12-08/09)

Question: when an adaptive run stops before its target, is the cause the algebra (the state cannot reach the ground
state), the pool (no single operator sees the slope), the optimiser (a trap), or just the threshold?

Method (`src/hpcqc/diagnostics/stalls.py`, tests `tests/unit/test_stalls.py`):
- The final state is rebuilt from the run JSON.
- The Riemannian gradient over u(d) has squared norm 2 Var(H); this is unit-tested.
- Its shares are computed:
  - inside the reachable block (f_block);
  - inside the pool's algebra (f_alg);
  - on the best single pool operator (f_pool);
  - on the best new cost + mixer layer (f_layer).
- The pool floor (the lowest energy the pool can reach) comes from the exact block algebra over GF(p). It is exact
  when the algebra acts fully on the block, and a lower bound otherwise.
- Classes, in this order:
  - target;
  - eigenstate;
  - algebra (f_alg ≈ 0 at the floor);
  - trapped / stationary (f_alg ≈ 0 above the floor);
  - pool (f_alg > 0 but f_pool, f_layer ≈ 0);
  - visible (a pool direction still had slope).
- Runs: every pool-based run of P1, P3, P4 and P5 with d ≤ 1024. Floors: 117 problem × pool cases (TSP 4–6
  cities, ring6/8, MaxCut 6–10, H2/H4/LiH).
- `scripts/bench/stall_diagnostic.py --jobs 16 --time-cap 900`, 11.8 h on the laptop.

| why the run stopped | runs (of 518 classified; 46 skipped: 43 without a pool, 3 with d > 1024) |
|---|---|
| target reached | 473 |
| visible: stopped by the threshold or the step cap while a pool direction still had slope | 43: 37 by max\|g\| < ε (14 in P5, 14 in P4, 6 in P1, 3 in P3), 5 by p_max, 1 by an empty pool |
| pool wall | 2: ring8 with x_single (P3) and ring6 with x_single (P4, f_alg = 0.125, f_pool ≈ 1e-25) |
| algebra wall, trap or stationary point | 0 |

Pool floors:
- In all 117 cases the ground state lies in the reachable block.
- The algebra on the block is not full in 12 of them, so the floor there is only a lower bound:
  - h2 qubit (6); h4 fermionic (1582) and qubit (2016); ring6 x_single and x_plus (66);
  - LiH qubit and MaxCut 8/10 multi_qubit, where the closure was capped;
  - tsp5f city (79 of 143; 3.12 and the ideas document).

Findings:
1. **No run stopped at an algebra wall.** On these problems every pool's reachable block holds a ground state,
   and no stop came from the algebra.
2. **The 43 premature stops are threshold stops with a visible slope:** the absolute-ε artefact of 3.8, which the
   relative stop of 3.12 removes.
3. **Pool walls exist but are rare:** 2 of 518, both single-X pools on rings. These are the deep walls: on ring8 no
   pool operator or nested commutator up to depth 3 sees the slope; depth 4 sees 0.0039 of it, depth 10 all of it.
   → The algebra-window method (switch or extend the pool at a wall) has a narrow use case on these problems.

Reproduce: `scripts/bench/stall_diagnostic.py --runs results/probe/p3,results/probe/p4,results/probe/p1,results/probe/p5_eps
--jobs 16 --time-cap 900` → `reports/generated/stalls/{stalls.json,floors.json,stall_diagnostic.md}`.

### 3.11 The deep-circuit variance formula as a pre-run predictor of the pool effect; TSP-7 (2026-12-08/09)

Question:
- Random ADAPT drifts toward the deep random ensemble of its pool's group, where the gradient variance is fixed by
  the algebra (Ragone et al. 2024, Theorem 1; 3.2).
- Does Var_grad(city) / Var_grad(pos), computed exactly before any run, predict the measured budget ratio
  budget(pos) / budget(city) of random growth?

Method:
- `scripts/bench/p5_variance_prediction.py predict` (exact algebra, normalised mean gradient variance), then
  `compare` against P5 (4–6 cities) and P7b/P7c (7 cities, 10 instances, p_max 150).
- The prediction depends only on the algebra and the start state, so it is one value per size. Correlations within
  a size are meaningless; the script compares the predicted value with the median measured ratio per size. An
  earlier version printed a pooled Spearman ρ = 0.82; it was dropped as a size-step artefact.

| cities | instances | algebra city / pos | predicted | measured, random growth: median [IQR] | measured, gradient |
|---|---|---|---|---|---|
| 4 | 9 | 18 / 36 | 1.70 | 0.84 [0.82, 1.00] | 1.05 |
| 5 | 10 | 145 / 576 | 2.07 | **2.11** [1.84, 7.42] | 1.28 |
| 6 | 4 | 7199 / 14 400 | 1.98 | **2.01** [1.83, 4.03] | 1.17 |
| 7 | 10 | not computed | – | 0.87 [min 0.19, max 4.12]; city cheaper on 4 of 10, p = 0.70 | 0.85 (4 of 10) |

Findings:
1. **At 5 and 6 cities the formula predicts the random-growth ratio before any run** (2.07 vs 2.11; 1.98 vs 2.01).
2. **At 4 and 7 cities it fails.**
   - At 4 cities the problem has 3 tours and is too small for the deep regime.
   - At 7 cities the city pool is no longer cheaper (4 of 10). With p_max 150 every run reaches the target, so the
     runs are not censored. Why the effect disappears at 7 cities is open: random growth may reach the target
     before the circuit approaches the deep ensemble.

→ The pool claim narrows to: **the algebra predicts the cost of random growth at 5–6 cities**, not as a general
size law. Gradient selection shows no consistent pool effect at any size.

Reproduce:
- `p5_variance_prediction.py predict --cities 4,5 …` (and `--cities 6`), then
  `compare --pred reports/generated/varpred/pred_45.jsonl,pred_6a.jsonl,pred_6b.jsonl` →
  `reports/generated/varpred/compare_all.md`;
- TSP-7: `hpcqc run configs/probe/p7b_tsp7.yaml` and `p7c_tsp7.yaml`, then
  `p5_eps_summary.py --dir results/probe/p7b_tsp7,results/probe/p7c_tsp7` →
  `reports/generated/p7_tsp7_10inst_summary.md`.

### 3.12 A scale-free stop rule for ADAPT: the gradient factorises into convergence × visibility (probes P8, P8b; 2026-12-08 evening)

Question: why does the absolute threshold misbehave (3.8), and is there a stop rule that needs no tuning per
problem or per cost scale?

**Derivation** (exact; no fit):
1. Robertson's inequality gives |⟨[H, G]⟩| ≤ 2 ΔH ΔG ≤ 2 ΔH ‖G‖. The ADAPT gradient of a pool operator appended at
   θ = 0 is g_j = 2 Im⟨ψ|H G_j|ψ⟩ = i⟨[G_j, H]⟩, so

   |g_j| = 2 ΔH ‖G_j‖ s_j,  with s_j ∈ [0, 1].

   ΔH (the energy standard deviation) is a **convergence factor**: it is zero exactly at eigenstates. s_j is a
   **visibility factor**: the share of the largest possible slope that operator j sees. The usual rule max|g| < ε
   thresholds their product, in the units of H.
2. ADAPT-QAOA often starts in a state that is an eigenstate of every pool operator (G_j ψ0 = λ_j ψ0): the uniform
   tour superposition for the city and position pools, |+⟩ for the X pools. At the trial state e^{-iγ0 H} ψ0, with
   E = ⟨H⟩ at ψ0:
   - g_j = −2 γ0 ⟨(H − E)(G_j − λ_j)(H − E)⟩ + O(γ0²);
   - hence |g_j| ≤ 4 γ0 ΔH0² ‖G_j‖, and s_j ≤ 2 γ0 ΔH0 = 2 γ̃0.

   The absolute rule therefore stops at step 0 once ε is above about 4 γ0 ΔH0². That threshold is **quadratic in
   the cost scale**. On TSP-5, ΔH0 has a median of 0.30 (0.15–0.56 over the 10 instances), so at γ0 = 0.01 the bound
   is 3.6e-3 (range 0.9e-3–1.2e-2). The spec's ε = 1e-3 sits inside that range: these are the step-0 stops of 3.8.
   Checked on the P8b logs: the first-step visibility divided by γ̃0 is 0.5–1.7 for every pool whose start state is
   a pool eigenstate (bound 2). For multi_qubit, which contains Y_i and so does not fix |+⟩, the ratio is 18–30.

**Method** (in `AdaptPolicy`, `src/hpcqc/methods/grow/adapt.py`):
- **Shares.** s_j is computed from the gradients ADAPT already measures.
  - ΔH comes from ⟨H²⟩. For a cost Hamiltonian diagonal in the computational basis this is free (same samples as
    ⟨H⟩). Otherwise it costs one expectation per step, which is charged; H² has many more terms than H, so one
    unit is optimistic for molecules on hardware.
  - ‖G_j‖ comes from the generator kind, exact or an upper bound: `Generator.op_norm`, tested against dense
    matrices in `tests/unit/test_relative_stop.py`.
- **Stop rule** (`stop_rule: relative`):
  - "converged" if ΔH / ΔH0 < δ (`stop_delta`), with ΔH0 taken at the first selection;
  - "stalled" if max_j s_j < τ (`stop_tau`).
- **Scale-free units:**
  - `gamma0_unit: dH0`: the trial angle is γ0 = γ̃0 / ΔH0. γ̃0 = 0.02 equals Zhu 2022's γ0 = 0.01 on weighted
    MaxCut (median ΔH0 = 1.8).
  - `opt_unit: dH0`: cost angles are parametrised as γ̃ = γ ΔH0, and the inner optimiser minimises E / ΔH0, so
    BFGS's absolute gtol becomes relative.
  - Selection ties (exact symmetry ties such as T(1,2) and T(3,4) under tour reversal) are broken at 10 relative
    digits, not by rounding noise.
  - `cost_scale` multiplies the TSP distances for the test.
- **Defaults unchanged:** `stop_rule: abs`, `gamma0_unit: abs`, `opt_unit: H`.

**Setup:**
- **Runs.**
  - P8 (`configs/probe/p8_stoprule.yaml`, 308 runs): ADAPT-QAOA with γ0 = 0.01 in the units of H (Zhu 2022), and a
    variant that scales only the trial angle.
  - P8b (`configs/probe/p8b_stoprule.yaml`, 158 runs): the fully scale-free arm.
  - Problems: TSP 5 (10 seeds) and 6 (4 seeds) cities at cost scale 0.1, 1 and 10 with the city and position
    pools; weighted MaxCut 6 and 8 (10 seeds each); ring6 and ring8 with the x_single, x_plus and multi_qubit
    pools; H4 at 4 bond lengths with the fermionic and qubit pools (ADAPT-VQE, with and without E / ΔH0).
  - Calibration seeds; 12 parallel jobs.
- **Replay.** A stop rule does not change the trajectory before it fires, so every run goes to p_max with the
  stops disabled and logs max|g|, max s and ΔH at every selection. Every ε and every (δ, τ) is then replayed on
  the logs (`scripts/bench/p8_stoprule_replay.py`).
- **Reference point.** For each run, k_ref(ρ) is the first step that realises a share 1 − ρ of the run's own
  achievable energy gain (ρ = 1e-3 main, 1e-2 sensitivity). Measured per rule:
  - premature: the rule stops before k_ref;
  - overshoot: budget at the stop / budget at k_ref.
- **Revision note.** The first version of the replay used the first hit of the problem's own target as the
  reference. On the first 120 TSP-5 runs that reference proved degenerate: P(opt) ≥ 0.5 is met after a few layers
  while the energy keeps falling for 10–20 more. It was replaced before the full results were read; the script
  docstring records both versions.

| scale invariance (TSP, 28 instance × pool cases at cost scale 0.1 / 1 / 10) | same stop step at all three scales |
|---|---|
| published: ε = 1e-3, γ0 = 0.01 | 0 of 28 |
| published: ε = 1e-5, γ0 = 0.01 | 8 of 28 |
| relative stop (δ = τ = 0.01), units of H | 0 of 28 |
| relative stop, only the trial angle in units of ΔH0 | 2 of 28 |
| scale-free units, absolute ε = 1e-5 | 11 of 28 |
| **scale-free: relative stop + all units in ΔH0** (δ = τ = 0.01 / 0.03) | **24 / 28 of 28** |

| ρ = 1e-3; worst of the 7 families (TSP-5, TSP-6, MaxCut-6, MaxCut-8, ring6, ring8, H4) | premature | overshoot |
|---|---|---|
| published ε = 1e-3 | 62 % (H4) | 1.4 |
| published ε = 1e-4 | 33 % (TSP-5) | 1.6 |
| published ε = 1e-5 | 10 % (TSP-5) | 1.9 |
| published ε = 1e-6 | 0 % | 4.1 (MaxCut-6) |
| δ = 0.01, τ off, units of H | 3 % (MaxCut-8) | 1.9 |
| **δ = 0.01, τ off, scale-free** | **3 % (MaxCut-8)** | **1.4** |
| δ = 0.003, τ off, scale-free | 0 % | 1.7 |
| δ = 0.01, τ = 0.003, scale-free | 33 % (ring8) | 1.3 |
| δ = 0.01, τ = 0.01, scale-free | 67 % (rings; step-0 stops on ring8) | 1.2 |

Per family and threshold, and the ρ = 1e-2 tables: `reports/generated/p8_stoprule_replay.md`. At ρ = 1e-2
nothing passes the overshoot criterion on H4: 99 % of the gain comes early, and every rule then runs on to
chemical-accuracy depth (overshoot 4–8 for all rules).

Findings:
1. **Scale invariance needs all three units, and then holds.** With the trial angle, the cost-angle parametrisation
   and the inner objective in units of ΔH0, the stop step is the same at cost scale 0.1, 1 and 10 in 28 of 28 cases
   (δ = τ = 0.03) and 24 of 28 (0.01). The rest is floating-point: on one TSP-5 position-pool run the energies agree
   to 12 digits for 9 layers. At layer 10 BFGS needs about 175 iterations and differs by one, and after about 15
   layers the runs reach different local minima. In exact arithmetic the loop is invariant. The regression test
   checks 6 layers to 1e-10.
2. **The convergence factor alone is the better stop.** δ = 0.01 (τ off) works on all 7 families: worst-family
   premature 3 %, overshoot 1.4. ε = 1e-5 also passes the criterion on all 7 (10 % premature, all of them at step
   0 on TSP-5; overshoot 1.9). But no ε matches δ = 0.01 on both numbers: ε = 1e-6 removes the premature stops at
   4.1× overshoot. δ needs no unit, and the same values (0.003–0.01) work on every family. ε = 1e-5 works at the
   natural scales of these problems, but per derivation 2 it fails once the cost scale shrinks: at TSP cost scale
   0.1 the step-0 gradient bound drops 100-fold. Step-0 stops of the published rule, at cost scale 0.1 / 1 / 10:
   - ε = 1e-3: TSP-5 20 / 5 / 0 of 20 runs, TSP-6 8 / 0 / 0 of 8;
   - ε = 1e-5: TSP-5 5 / 0 / 0 of 20 runs (all of its premature stops), TSP-6 none.
3. **The visibility factor diagnoses, it should not stop.**
   - τ > 0 fires at pool walls that the run later gets past: the X pools on the rings (the deep walls of 3.10),
     the fermionic pool on H4 and x_plus on MaxCut-8. That matches the gradient troughs of Stadelmann et al. 2025.
   - With τ ≥ γ̃0 it also stops at step 0, as the bound in derivation 2 predicts: 67–100 % at τ = 0.03. With γ0 in
     the units of H (γ̃0 ≈ 0.003 on TSP-5), τ = 0.003 already stops 48 % of TSP-5 runs at step 0.
4. **At the stop the rule says why.** δ = τ = 0.01, scale-free arms:
   - TSP-5: city 30 of 30 converged; position 22 converged, 8 stalled.
   - TSP-6: position runs all hit p_max.
   - MaxCut-8 x_plus: 8 of 10 stalled.
   - Rings with X pools: stalled.
   - H4 fermionic: 2 stalled, 2 at p_max.

   A small s with a large ΔH ("the pool sees no slope, the state is not an eigenstate") is the cheap online signal
   the ideas document needs for the algebra window (switch or extend the pool at a wall). The stall classification
   of 3.10 is the expensive offline check of the same thing.

Novelty check (limited; read from the papers' HTML on arXiv; appendices and later sections not read):
- Nykänen et al., arXiv:2212.09719, Sec. III step 8, stops ADAPT on "the gradient norm of the operator pool **or
  the variance of the energy**". A variance-based stop is therefore not new. That paper does not relate the
  gradients to the variance, normalise them, or tell convergence from stalling.
- Stadelmann et al., arXiv:2512.25004, Sec. III.1, tell gradient troughs from convergence by measuring the
  gradient at other ansatz positions. They use absolute thresholds (5·10⁻⁷, no unit given) and no variance.
- Not found in these or in the searched abstracts: the factorisation |g_j| = 2 ΔH ‖G_j‖ s_j, the step-0 bound
  s ≤ 2 γ̃0 (and with it the explanation of the ε artefact), and a cost-scale-invariant ADAPT-QAOA loop. This is
  not a full literature search.

→ **For the E1/E2 ADAPT arms: stop on ΔH / ΔH0 < 0.01 and log s as the stop diagnosis.** This replaces the
spec's absolute ε. It is a decision for the author and the advisor (spec §7; Section 6).

Caveats:
- Calibration seeds only; 7 families, 466 runs. H4 is 4 bond lengths × 2 pools per arm.
- Exact simulation: under shot noise ΔH and s are estimates, and the δ test near 0.01 ΔH0 needs enough shots for
  ⟨H²⟩. Untested.
- The gain reference is each run's own best energy within p_max.

Reproduce: `hpcqc run configs/probe/p8_stoprule.yaml --jobs 10`; `hpcqc run configs/probe/p8b_stoprule.yaml --jobs
12`; `scripts/bench/p8_stoprule_replay.py` → `reports/generated/p8_stoprule_replay.{md,json}`; tests in
`tests/unit/test_relative_stop.py`.

### 3.13 The stop rule at larger sizes: MaxCut 10–14, LiH, H6 (probes P9, P9b; 2026-12-09 night)

Question: does ΔH / ΔH0 < 0.01 (3.12) keep working beyond the small problems?

Setup:
- `configs/probe/p9_sizes.yaml` (96 runs): weighted MaxCut n = 10, 12 (10 calibration seeds each) and LiH at bond
  lengths 1.0, 1.57, 2.0 and 2.5 Å.
- `configs/probe/p9b_sizes.yaml` (44 runs): MaxCut n = 14 and H6.
- The same design as P8: stops disabled, both criteria logged, every threshold replayed. Pools x_plus and
  multi_qubit for MaxCut, fermionic and qubit for the molecules. Published arm and fully scale-free arm.

| ρ = 1e-3, families MaxCut-10, -12, -14, LiH, H6 | worst premature | worst overshoot |
|---|---|---|
| published ε = 1e-3 | 5 % (MaxCut-10) | 1.2 |
| published ε = 1e-5 | 0 % | 1.4 |
| published ε = 1e-6 | 0 % | 1.6 |
| **δ = 0.01, τ off, scale-free** | 5 % (MaxCut-12, one run) | 1.4 |
| δ = 0.01, τ off, units of H | 0 % | 1.5 |

Findings:
1. **The relative stop works at every size tested.** With P8 it works on all 12 families: TSP 5–6, MaxCut 6–14,
   rings, H4, LiH and H6.
2. **Here the absolute ε works too**, as derivation 2 of 3.12 predicts. The step-0 threshold ≈ 4 γ0 ΔH0² is about
   0.25 on MaxCut-14 (ΔH0 ≈ 2.6), so every usual ε is far below it.

→ The relative rule's advantage is robustness, not a gain at natural scales: one setting that works on every
family and cost scale, including the small-scale problems where ε fails (TSP: 3.8, 3.12).

Reproduce: `hpcqc run configs/probe/p9_sizes.yaml --jobs 10`, then `p9b_sizes.yaml --jobs 16`, then
`scripts/bench/p8_stoprule_replay.py --dir results/probe/p9_sizes,results/probe/p9b_sizes --out
reports/generated/p9_sizes_replay.md`.

## 4. Simulation on the GPU

- **Statevector engine:** the same code runs on numpy or CuPy arrays.
  - Pauli sums use one fused CUDA kernel that recomputes indices and signs on the fly, so no per-term arrays
    are stored.
  - Adjoint energy + gradient, 40 Pauli rotations + weighted ZZ cost, GPU speed relative to the CPU:

    | qubits | 12 | 14 | 15 | 16 | 17 | 18 | 20 | 22 |
    |---|---|---|---|---|---|---|---|---|
    | GPU/CPU | 0.2× | 0.7× | 2.1× | 5.4× | 11× | 16× | 21× | 23× |

  - `auto` uses the GPU from 15 qubits.
  - The learning problems (4–12 qubits) are faster on the CPU. The GPU matters for penalty TSP at 16–25 qubits
    and for larger MaxCut.
- **Pitfall: BLAS threading.** Multithreaded `zdotc` (`np.vdot`) on vectors of 2^14 elements and more was up to
  **50× slower** when other runs shared the machine: 0.27 s instead of 0.0105 s per gradient at 14 qubits. Every
  hpcqc process now sets BLAS to one thread when it imports the package (`HPCQC_THREADS`).
- **Memory:** caching per-term index and sign arrays costs O(K·2^n). A molecular Hamiltonian with hundreds of
  terms at 20 qubits would need more than 10 GB, so the arrays are cached only while K·2^n ≤ 2^23.
- **Exact DLA:** stays on the CPU. Integer-exact GF(p) arithmetic needs FP64 or integer GEMMs, and the laptop GPU
  has weak FP64.

### 4.1 Wall study: where the laptop stops and an A100 is needed (`reports/generated/walls.md`, `reports/generated/walls/*.png`)

**Question (author, 2026-12-08):** run the methods on growing problems, find where they stop being feasible on the
laptop GPU, and infer the time for more qubits or rounds.

**Method.**
- `scripts/bench/walls.py`: four lanes run in parallel from 02:47 to the deadline at 06:50 (4 h budget).
  - MaxCut: weighted 3-regular graphs, n = 6, 8, …, 30, seed 1090 (calibration), 11 methods, pool `multi_qubit`.
  - Molecules (STO-3G): H2 4, H4 8, LiH(2e,5o) 10, H6 12, BeH2 14, H8 16 qubits; 11 methods.
  - TSP in the feasible subspace: 4–10 cities, d = (n−1)!, seed 1090; 5 methods.
  - Family 4: MaxCut 6–30 qubits, 6 official-code adapters, 2000 circuit evaluations each.
- Each method climbs its ladder until a run fails. Breadth first: every method's next size before anyone's
  size after that.
- Caps: 15 min per CPU run, 10 min per GPU run, then 2 min grace before a kill.
- ADAPT-type runs use p_max 200. FALQON/FQA use 2000 layers and stop at the target.
- Targets: MaxCut r ≥ 0.95; TSP p(best tour) ≥ 0.5; molecules |E − E_FCI| < 1.6 mHa.
- Device `auto`: GPU from 15 qubits; TSP from d ≥ 2^15 (9 cities).
- One GPU run at a time, through a fair lock (P13, P25). CPU runs shared the 22 cores with up to 8 other runs and
  the P2 probe, so **CPU times include contention**.
- Per run: one JSON, a partial JSON after every step, wall time per step, and peak RSS / GPU memory. Records in
  `results/walls/<lane>.jsonl`.
- Runs whose cap was shortened by the deadline are "cut by deadline", not walls. Two such runs: TETRIS MaxCut-18,
  cap 10 s.
- **Models** (`scripts/bench/walls_report.py`, decision P26):
  1. Size growth = time of the first K rounds against size, on one device.
     - log-linear if it grows at least as fast as d;
     - otherwise T = α + β·d (per-round overhead + amplitude work), which tends to the d growth;
     - if no growth was measured at all: "~" = T·d/d_last.
  2. Times the predicted rounds: linear in size over the finished runs; at least the rounds of an unfinished
     capped run; at most the round cap. The round model t_k ~ k^b is fitted per run.
  3. Anchored at the largest finished run. A run that hit its cap is a lower bound ("≥"), grown with the model.
  4. A100 = laptop time / 6 (memory-bandwidth ratio 1.6–2.0 TB/s vs 256 GB/s). **Assumed, not measured.**
     Memory: m = m0 + c·d fitted on GPU runs, giving the largest q for 8 GB and 80 GB.

**Results (laptop; full tables in `reports/generated/walls.md`).**

| lane / method | largest size finished (time) | target met at largest size | wall (first size not finished) | predicted size at 30 min / 24 h |
|---|---|---|---|---|
| MaxCut ADAPT-QAOA, dynamic, pruned | 18 q (41 s – 2 min) | 18 q, round 14, 9–10 s | none up to 18 (deadline) | ~22–23 / ~26–29 |
| MaxCut TETRIS | 16 q (3 min) | 18 q, round 5, 7 s | none (18 cut by deadline) | ~19 / ~25 |
| MaxCut Geo-ADAPT (full metric) | 12 q (9.5 min) | 12 q, round 131, 2 min | 14 q: 140 rounds in 15 min, est. 22 min | 14 / 17.5 |
| MaxCut Geo-ADAPT (diag) | 14 q (5 min) | 16 q, round 49, 95 s | 16 q: 93 rounds in 10 min | 17.7 / 22.7 |
| MaxCut random ADAPT | 12 q (35 s) | 12 q, 6 s | 14 q: 64 rounds in 15 min, est. ≥ 8.7 h | 14 / 15.6 |
| MaxCut FALQON (2000 layers) | 18 q (2 min) | 12 q only | none | ~22 / ~27 |
| molecules ADAPT-VQE, qubit-, CEO-ADAPT | 14 q BeH2 (11 s – 15 min) | 14 q, round 10, 10–30 s | 16 q H8: 118–145 rounds in 10 min, target not met | 16–18 / 21–24 |
| molecules QEB, TETRIS, HA, pruned (fermionic) | 10 q LiH (2 s) | 12 q H6, rounds 63–116, 2–5 min | 12 q H6: 108–176 rounds in 15 min (target met, stop rule not) | ~13 / ~17.5 |
| molecules FQA | 16 q H8 (9 min) | 16 q, round 208, 9 min | none | ~18 / ~23 |
| molecules NoVa-ADAPT — **invalid, angle-rule bug (Section 3.4 item 1); rerun pending** | 14 q (6 min) | never | 16 q | 17 / 23 |
| TSP ADAPT-QAOA city / pos, Geo-ADAPT city | 6 cities (12–46 s) | 7 cities, round 55–62, 38 s – 2 min | 7 cities: 140–148 rounds in 15 min | 7.6 / 8.6–9.6 |
| TSP QAOA layerwise | 8 cities (13 min) | 8 cities, round 35 | 9 cities: 10 rounds in 11 min, est. 11.5 h | 9.0 / 9.6 |
| TSP FALQON | 9 cities (7 min, 2000 layers) | 7 cities, layer 1601 | 10 cities: 1080 layers in 10 min | 10.6 / 11.6 |
| Family 4: EVQE, GQE, QuantumNAS | 12–14 q (2–5 min) | QuantumNAS 10 q; others never | none up to 14 (deadline) | 18–19 / 24 |
| Family 4: RL-QAS | 12 q (76 s) | never | 14 q killed at 12 min | 15.5 / 21 |
| Family 4: DQAS | 6 q (11 min) | 6 q | 8 q killed at 12 min | — |
| Family 4: Conditional-GQE | 10 q (4 min) | 10 q | 12 q: model limit (error) | — |

**Findings.**
1. **Most walls come from the stop rule, not from the size.**
   - The ADAPT stop rule (max|g| < ε or 200 rounds) keeps running long after the target is met.
   - TSP-7 ADAPT-QAOA met the target at 38–47 s (round 55–57) and then ran to the 15-min cap.
   - H6 (fermionic pools) met chemical accuracy at 2–5 min and ran to the cap.
   - Measured to the target, every Family 1–3 method is far from its wall at the sizes tested, except:
     - H8 (no ADAPT variant met the target in 10 min on the GPU);
     - Geo-ADAPT with the full metric;
     - TSP QAOA layerwise.
   - For E1, a stop-at-target or a budget stop decides the compute more than the hardware does.
2. **Difficulty is set by the instance, not only by the qubit count.**
   - H6 (12 q, stretched chain) needs 63–116 rounds; BeH2 (14 q) needs 10.
   - The molecule curves are therefore not monotone in qubits, and their extrapolations carry the rounds of the
     next molecule as the main unknown.
3. **The laptop GPU is not saturated up to 18 qubits.**
   - ADAPT-QAOA, FALQON, FQA and NoVa show no growth of the fixed-rounds time from 14 to 18 qubits on the GPU:
     per-round overheads (kernel launches, optimiser, Python) dominate.
   - Their extrapolations are scaled estimates ("~"), not fits.
   - Peak GPU memory: ≤ 0.5 GB for every MaxCut run at 18 qubits, ≤ 1.2 GB for the molecules at 16; only
     Geo-ADAPT-diag reached 3.5 GB (MaxCut, 16 qubits).
4. **Memory walls (8 GB laptop / 80 GB A100), from the fitted bytes per amplitude:**
   - plain statevector methods (QAOA, FALQON: 107–128 B/amp): 25–26 / 29 qubits;
   - methods that keep pool-applied states (`multi_qubit` pool: about 1.5 KB/amp): 22 / 25;
   - Geo-ADAPT full metric (M×d matrix of pool states: 67.5 KB/amp): **16 / 20**. This is the only method whose
     wall is memory before time.
5. **Rounds:**
   - Per-round time grows as k^b with b = 0–1.6 for most runs; TETRIS on MaxCut-16 has b = 2.2.
   - Doubling the rounds costs ×2–×9.
   - Random ADAPT on MaxCut-14 is an optimiser effect: from round ≈ 60, BFGS rounds take 20–30 s each, against
     0.3 s at 12 qubits.
6. **TSP in the feasible subspace grows factorially.**
   - Each city multiplies d by n − 1, so a 6× faster GPU buys less than one city.
   - Memory is not the limit: 10 cities = 3.6·10^5 amplitudes = 6 MB.
   - What limits it is rounds × pool size × the cost of H_M.
   - Beyond about 9 cities (layerwise) or 8 (ADAPT to the stop rule), an A100 does not help; the stop rule or the
     pool must change.
7. **Where an A100 is needed** (laptop prediction > 30 min per run, or memory > 8 GB). The A100 values below
   assume the 6× speed-up and 80 GB.

   | where | sizes | A100 effect |
   |---|---|---|
   | MaxCut, ADAPT-type to the stop rule | ≥ 20–22 qubits | ≈ +2.6 qubits at the same time |
   | MaxCut, Geo-ADAPT full metric | ≥ 16 qubits (memory) | memory wall moves to 20 |
   | molecules | H8 (16 q) and larger | 16-q runs ≈ 2–10 min instead of 10–60 min |
   | Family 4 adapters | ≥ 16 qubits | — |
   | TSP feasible | — | the A100 does not move the TSP walls (finding 6) |

   - The E1 calibration sizes (MaxCut 6–12, penalty TSP 3–5 cities, feasible TSP 4–6 cities) are all below every
     wall: E1 fits on the laptop (to be confirmed by P1).

**Evidence:** `results/walls/{maxcut,molecule,tsp,search}.jsonl` (179 records); per-run JSON and traces in
`results/walls/<lane>/<tag>/`; drivers' logs `results/walls/<lane>.driver2.log`; figures
`reports/generated/walls/<lane>_{time,rounds,memory}.{png,pdf}`; tables and fits `reports/generated/walls.{md,json}`.

**Reproduce:**
- Runs: `uv run --no-sync python scripts/bench/walls.py --lane <lane> --workers 3 --deadline "<time>"`, with 2
  workers for tsp and 1 for search.
- Report: `uv run --no-sync python scripts/bench/walls_report.py`.
- Hardware: RTX 4070 Laptop 8 GB (driver 597.01), 22 cores, 15 GB RAM, WSL2.
- Versions: numpy 2.3.1, scipy 1.16.0, cupy 14.2.0. The repo is at commit 38e31ce plus uncommitted `thesis` work.

**Caveats:**
- One instance per size (seed 1090); times vary across instances by the round count.
- CPU times include contention.
- The A100 factor is assumed.
- Ladders above 18 qubits (MaxCut) and 14 qubits (Family 4) were not reached in the 4 h budget, so those are
  extrapolations.

---

## 5. Family 4: what running the official codes took

Problems found in the published code (fixed in the adapter, never in the authors' files):

| method | problem | how the adapter handles it |
|---|---|---|
| CRLQAS (anonymous zip) | the `wandb_project` / `wandb_entity` assignments in `main.py` are redacted, which is a syntax error | completed in memory when the module is loaded |
| CRLQAS | `env.opt_ang_save` is read but never set | set before the first episode |
| TensorRL-QAS | `agent_test` logs `env.current_bond_distance`, which this environment never sets | set to the geometry label; it is used only in stats and file names |
| RL-QAS, CRLQAS, TensorRL-QAS | SciPy ≥ 1.16 replaced the Fortran COBYLA; the new one fails with "zero-size array" on their calls | `scipy<1.16` pinned |
| QuantumNAS | torchquantum 0.1.8 on PyPI pins `qiskit<1.0` | GitHub main at a pinned commit |
| GQE | the `cudaq-solvers` package on PyPI is an empty stub | `cudaq-solvers-cu12` |
| GQE | the Open MPI wheel segfaults | MPICH wheel |
| GQE | the exact-arch check rejects sm_89, although the sm_86 kernels run on it | accepted after a real CUDA matmul succeeds |
| GQE | CUDA-Q segfaults at interpreter exit | `os._exit` after `out.json` is written |
| EVQE | SPSA calibration gives NaN on a flat start | fixed SPSA steps |

Smoke runs: tfim4, or h2 for the chemistry codes; 2000 evaluations; `device: auto`.

| method | E | E0 | device | wall |
|---|---|---|---|---|
| RL-QAS (tfim4) | −3.225 | −3.427 | cuda | 28 s |
| RL-QAS (h2, earlier run) | reaches FCI (error 1.3e-7) | | | |
| TensorRL-QAS (h2) | −1.040185 (error 3e-5 Ha); harness re-evaluation of a second run −1.040187 | −1.040218 | cuda | 43 s |
| CRLQAS (h2) | stays at HF (−1.0197) with 2000 evaluations | −1.040218 | cuda | 30 s |
| DQAS (tfim4) | −3.367 | −3.427 | gpu | 438 s (includes first-run TF kernel JIT) |
| QuantumNAS (tfim4) | −3.118 | −3.427 | cuda | 76 s |
| EVQE (tfim4) | −3.291 | −3.427 | cpu (Aer GPU from 14 qubits) | 63 s |
| GQE (tfim4) | −3.069 | −3.427 | cuda | 254 s |
| Conditional-GQE / GQCO (maxcut6), `model.ckpt` | −2.560019 = exact optimum (r = 1.000, p_opt = 1.000); circuit dim g = 14 | −2.560019 | cuda | 93 s |
| Conditional-GQE / GQCO (maxcut6), `model_finetuned.ckpt` | −2.560019 = exact optimum; circuit dim g = 49 | −2.560019 | cuda | 83 s |

Conditional-GQE (2026-12-08): 2000 sampled circuits at temperature 2.0, seed 0, pretrained models from Zenodo
15858977 (downloaded by the author; sha256 `356e4131…5e1f94` for `model.ckpt`, `a3ad9689…401919` for
`model_finetuned.ckpt`). Both models return a circuit that prepares the optimal cut exactly, with no training
(offline cost 0, 2000 inference samples). The two circuits generate different algebras (dim 14 vs 49) for the same
final state, which is an example of the final dim g describing the circuit, not the solution. Command:
`hpcqc learn --problem maxcut6 --methods conditional_gqe --set budget_evals=2000 checkpoint=general|finetuned -v`;
raw output `reports/generated/bench/cgqe_maxcut6_{general,finetuned}.txt`, run JSONs `results/learn/cgqe/`.

Same-budget comparisons of these numbers are not meaningful yet: budgets and configurations are smoke-test
sizes. E0 = exact ground energy of the preset: tfim4 −3.42703, h2 −1.04022 (electronic part, offset excluded).

---

## 6. Open questions raised so far

- Does dim g (or the block algebra) say anything about convergence or trainability? **Answered** (3.1, 3.2):
  - for deep random circuits it fixes the variance exactly, together with the purities (22 of 22 QAOA-type
    cases);
  - for molecules the reachable block sets it, not the full dim g;
  - it predicts ADAPT's cost to target only weakly within one size (ρ = 0.32, n = 28), because ADAPT reaches its
    targets below L*.
- Do DLA-aware selection or stopping rules help? **Answered, no consistent gain** (3.3, P4). This rests on one
  instance per problem; a multi-seed test is still open.
- Is the exact DLA affordable in the loop at E1 scale? **Answered for the verdicts: no on MaxCut n ≥ 8.** It took
  177 of 224 core-hours in P1. Compute it in the worker or offline, only where E2 needs it (feasibility verdicts
  E1, E2 b). The P1 numbers without the DLA are still being completed.
- The ADAPT-QAOA stationary point on maxcut6 seed 9000 (Section 3).
- **ADAPT stop rule, a decision for the author and advisor (spec §7; 3.8, 3.12).** The spec's eps = 1e-3 at
  γ0 = 0.01 stops 20–40 % of TSP-4/5 runs at step 0 while a gradient is still visible. 3.12 derives why: at a pool
  eigenstate start, max|g| ≤ 4 γ0 ΔH0², which is quadratic in the cost scale. It also shows that a relative stop,
  ΔH / ΔH0 < 0.01, works on all 7 calibration families (worst premature 3 %, overshoot 1.4) and is cost-scale
  invariant. eps = 1e-5 also passes on all 7 at their natural scales but is worse on both numbers (10 % premature
  at step 0 on TSP-5, overshoot 1.9) and depends on the scale. The
  visibility factor s is a diagnosis, not a stop (it fires at walls that runs later pass). Open: behaviour under
  shot noise.
- Does the pool effect survive gradient selection? **On calibration instances, no** (3.8, 3.9). Random growth:
  the smaller pool is cheaper on the TSP (14 of 14 at 5–6 cities, size-matched pools) and MaxCut. Gradient
  selection: no difference on the TSP, the larger pool cheaper on MaxCut, the smaller cheaper on H4. E2 (d) on the
  frozen test set decides for the thesis. At 7 cities the random-growth effect is gone (4 of 10; 3.11): the claim holds at 5–6 cities only.

---

## 7. Decision log (decisions that came from a run, successful or failed)

Format: decision; the run that decided it; what was rejected; where it is in the code. "Not measured" marks a
choice made without a run of its own, which still needs one.

### 7.1 DLA computation

| # | decision | run evidence | rejected alternative | code |
|---|---|---|---|---|
| D1 | exact GF(p) arithmetic, never floating point | D1 maxcut6 {H_C, Z2Y3}: float 14, exact 13; pilot 575 vs 145 | float closure with a 1e-10 cut; `qml.lie_closure` | `src/hpcqc/dla/gfp.py` |
| D2 | bracket with the generators only, incrementally | D1: the legacy all-pairs, from-scratch closure times out at 8 qubits (h4, heis8); exact takes 0.06 s and 0.63 s | all pairs, recompute every step | `gfp.LieClosure`, `pauli.SentenceClosure` |
| D3 | unit Pauli strings: closure as a set of strings | heis8 / hea_pauli dim 16 256 in 0.63 s | matrices or sentences for strings | `pauli.string_closure` |
| D4 | batched reduction, about 512 rows per pass | profile heis8 exchange (8 gens, dim 3136): 96% in reductions of about 8 rows each (memory-bound); batching 145 s → 45 s | 8 to 32 rows per pass | `HPCQC_DLA_BATCH`, `ROWS_PER_REDUCTION` |
| D5 | **sparse** fully reduced echelon by default | measured basis density 0.06% (4.5 nnz/row of 8064); 45 s → 1.9 s for 8 generators; full D1 sequence 499 s dense (batch 512) vs **4.6 s** sparse (reports/generated/bench) | dense float64 rows with GEMMs | `src/hpcqc/dla/sparse_span.py` |
| D6 | dense fallback when nnz/row > 2% of the columns (and dim > 256) | not measured: the 2% threshold is a guess. Weighted MaxCut-6 QAOA switched to dense and both modes take 8.5–8.8 s | | `DENSE_SWITCH_FILL` (`HPCQC_DLA_DENSE_FILL`) |
| D7 | rejected: blocked dense elimination that updates the whole basis per 64-row panel | heis8 exchange 180 s, against 45 s for the per-row update (the basis is sparse, so most rows do not need an update) | kept with row-restricted updates: 47 s, same as before; used only in the dense fallback | `gfp.Span.add_many` |
| D8 | string-closure upper bound as the saturation stop and as the upper end of a timeout interval | weighted MaxCut-6 QAOA: bound 2046 = exact dim, about 100 s → 8.8 s; heis8 exchange bound 8064 vs dim 6307 (not tight there) | only problem-specific bounds | `SentenceClosure._update_upper` |
| D9 | matrix closures (feasible TSP, sectors) also sparse: CSR elements, exact integer brackets | TSP-6 feasible {H_C} + city pool, 120 s cap: dim 4117 (old, batch 32) → 6959 (dense, batch 256) → 7171 (sparse; 2.7 nnz/row of 14 400), idle machine, reports/generated/bench | dense d×d elements | `gfp.LieClosure(sparse=True)`, `_Gen.bracket_sparse` |
| D10 | DLA in a worker process for long runs; inline only where the algorithm needs the answer at once | P1: 11 inline runs did not finish in 2 h 50 min (MaxCut n = 10/12, one-hot TSP-5); MaxCut-8 ADAPT-QAOA 241 of 242 s was DLA | inline DLA everywhere | `diagnostics.dla.worker` in the YAML |
| D11 | P1 stopped at 121/132; a separate run without the DLA gives every arm's optimisation-only time | machine swapping (3 of 4 GB swap), 9 GB held by 8 workers | waiting for the stalled runs | `configs/probe/p1_nodla.yaml`, `probe.p1` |
| D12 | the exact DLA stays on the CPU on the laptop; the GPU kernel (R8) only for the A100, after approval | RTX 4070 FP64 rate is 1/64 of FP32; the sparse path (D5) is not a GEMM workload | GPU echelon on the laptop | (plan rule) |
| D14 | incremental closure of unit Pauli strings (`StringClosure`): a new generator is bracketed once with every existing string, then BFS against all generators | profile of test N5 (H4 qubit pool, 160 ADAPT steps): the from-scratch `string_closure` was called twice per step, 17 s in total | recompute the closure every step | `pauli.StringClosure`; tracker views `pauli` and `block` |
| D15 | incremental reachable-block algebra (`RestrictedSpan`): one GF(p) span per X-pattern; new strings only add their sign rows; rebuilt when the block changes or a generator is removed | same profile: `restricted_dim` recomputed each step with one-row dense reductions (609 k small GEMMs), 55 s; N5 test 60 s → **3.3 s**, all values unchanged (8064 / 64 / 2016) | recompute per step | `pauli.RestrictedSpan`, `tracker._block_update` |
| D16 | matrix closures use the sparse path only for d ≥ 64; the dense path below | A/B with `HPCQC_DLA_SPARSE=0/1`: TSP-5 (d = 24) dense 3.3 s vs sparse 5.4 s; test N3 6.0 s vs 9.2 s; TSP-6 (d = 120) sparse better (D9). The threshold 64 lies between the two measured sizes and is not tuned | sparse everywhere | `gfp.SPARSE_MIN_D` (`HPCQC_DLA_SPARSE_MIN_D`) |
| D17 | switch `HPCQC_DLA_SPARSE=0` forces the dense path everywhere | needed for A/B measurements and reproducibility of the pre-change numbers | — | `gfp.SPARSE_DEFAULT` |
| D13 | when counting DLA seconds in P1, a step whose DLA record is unchanged is not counted again | first P1 summary over-counted repeated records | summing every step's seconds | `probe.reduce_run` |
| D18 | **simulation model (author's decision, 2026-12-12):** exact, noiseless statevector simulation with exact operators; no noise model, no shot sampling, no Trotterised mixers in the simulation. Every simulated operator must have a real circuit; hardware qubit counts and compiled CNOT counts are reported analytically. | the results are the exact results of the ideal circuit at no extra cost; noise/shot simulation would multiply the run time without changing the algorithmic questions (RQ2/RQ3). Section 17 verifies the TSP tour encoding against its circuits | noise/shot simulation; Trotterised mixers | `docs/SIMULATION_MODEL.md` |
| D19 | the tour encoding runs on the GPU from 2^15 tour amplitudes (same rule as qubit problems) | measured, adapt_qaoa p_max 6, RTX 4070: 8 cities CPU 0.7 s / GPU 1.8 s; 9 cities 1.7 / 1.0 s; 10 cities 22.9 / 10.6 s | "always CPU" (wrong from 9 cities) | `gui/server._estimate_detail`, builder |

### 7.2 Statevector engine and devices

| # | decision | run evidence | rejected alternative | code |
|---|---|---|---|---|
| E1 | `auto` uses the GPU from d = 2^15 | benchmark (adjoint gradient, 40 rotations + weighted ZZ): GPU/CPU 0.2× (12 qubits), 0.7× (14), 2.1× (15), 5.4× (16), 16× (18), 23× (22) | 2^17, my guess before measuring | `sim/device.py` |
| E2 | discarded a failed benchmark | the first run showed the CPU 50× slower from 13 to 14 qubits; the cause was BLAS threading under load (E3), not the CPU itself | taking it at face value, which would have set the threshold at 14 | — |
| E3 | BLAS = 1 thread on `import hpcqc` (threadpoolctl) | `np.vdot` → multithreaded `zdotc`: 0.27 s vs 0.0105 s per gradient at 14 qubits with other jobs running (26–50×) | setting the thread count only in the CLI | `src/hpcqc/__init__.py` |
| E4 | per-term Pauli index/sign arrays cached only while K·2^n ≤ 2^23 | 20-qubit benchmark killed by out-of-memory (exit 137); K·2^n·24 B for molecules is more than 10 GB | always cache | `generators.PRECOMPUTE_MAX` |
| E5 | diagonal of a Pauli-Z sum built term by term | the K×2^n sign matrix (480 MB at 20 qubits, 60 terms) | vectorised outer construction | `PauliSum.__init__` |
| E6 | GPU Pauli sums: one fused kernel that recomputes indices and signs per element | memory O(d) instead of O(K d) (follows from E4) | moving the cached CPU arrays to the GPU | `sim/gpu.py` |
| E7 | GPU exponential of non-commuting sums: stepped Taylor series (tolerance 1e-15) | test N12: GPU = CPU to 1e-10 for every generator kind | dense eigendecomposition on the GPU | `gpu.taylor_expm` |
| E9 | metric rank (spec 8.2) from forward-mode tangent vectors, cached across steps while the circuit only grows and the old angles are unchanged | profile of test T12 (FALQON, 150 layers): 57 of 59 s in recomputing all derivative states each step (O(L²) per step, O(L³) per run); with the cache T12 takes under 3.4 s and the fast suite 38 s instead of 82 s. Test N1 (cached = recomputed, growing and after angle changes) | recompute per step | `numpy_sv.TangentCache`, `metric_rank_cached`; `policy` logging |
| E10 | rejected: skip the rank once it reaches 2(d−1) | FALQON states stay in a symmetry sector, so the rank saturates below 2(d−1) and the shortcut never fired (T12 still 56 s) | replaced by E9 | — |
| E8 | FALQON / feedback layers run through the device engine | FALQON applies thousands of layers; it was on the CPU only | — | `numpy_sv.feedback_step` |
| E11 | one shared `arange(d)` per dimension, and per-term index/sign caches built lazily on the first CPU use under a global budget (`HPCQC_PRECOMPUTE_MB`, default 1024); beyond it they are recomputed per application | wall study, first launch: every MaxCut run at 18 qubits was killed by the kernel OOM killer within 15 s (exit −9), and qaoa_layerwise at 16 qubits already had 2.4 GB RSS. Profile (maxcut16, qaoa_layerwise): RSS 138 MB → 1124 MB in `init_state`, i.e. the 1114-operator `multi_qubit` pool, each operator holding its own `arange(d)` (8 B/amplitude) and eagerly cached index + sign arrays (24 B/amplitude) → 32 B × d per operator. After the fix: adapt_qaoa at 18 qubits, 2 steps, 804 MB RSS (before: killed). Engine tests N1 and GPU test N12 pass unchanged (the arrays are identical; only when and whether they are stored changed) | per-operator caches (the old design: host RAM, not the GPU, was the wall at 18 qubits) | `generators.PauliSum._term`, `_basis` |
| E12 | molecular FCI from a sector-only Hamiltonian block, built term by term (K × \|sector\| entries) | H8 (16 qubits, 2912 terms) was killed by the OOM killer when building `H.sparse()` (K × 2^16 ≈ 1.9·10^8 entries, about 4 GB) only to cut out the 4900-state sector. The new block equals the old one to 1.1e-15 on H4 and LiH; H8 builds in 2.4 s at 300 MB RSS | full sparse matrix then slicing | `molecules.sector_block` |

### 7.3 Family 4 environments and adapters

| # | decision | run evidence | rejected alternative |
|---|---|---|---|
| A1 | CUDA torch 2.15 (cu132) from PyPI in every torch adapter | all adapters run with CUDA available; scipy stays at 1.15.3 | CPU-index wheels (the first setup) |
| A2 | `scipy<1.16` in the RL environment, re-pinned after quimb / qiskit | SciPy 1.17's COBYLA raises a zero-size max error on the RL codes' calls; the quimb install upgraded SciPy again | newer SciPy |
| A3 | GQE: `cudaq-solvers-cu12` + MPICH | the PyPI `cudaq-solvers` is an empty stub; the Open MPI wheel segfaults | Open MPI; the GPT fallback was not needed |
| A4 | GQE: keep the GPU visible; for CPU mode only torch is told there is no CUDA | `CUDA_VISIBLE_DEVICES=""` breaks the CUDA-Q import | hiding the GPU |
| A5 | GQE: accept sm_89 after a real CUDA matmul | CUDA-Q's arch check fails, although the sm_86 kernels run | CPU only |
| A6 | QuantumNAS: torchquantum from GitHub at a pinned commit | torchquantum 0.1.8 on PyPI pins qiskit<1.0, which conflicts with the rest | the PyPI version |
| A7 | EVQE: fixed SPSA steps (lr 0.05, perturbation 0.05) | SPSA calibration gives NaN on a flat start | calibrated SPSA |
| A8 | EVQE `auto`: Aer GPU from 14 qubits | not measured for Aer: the threshold is taken from E1 | — |
| A9 | neural-network adapters: `auto` = GPU when available | not measured yet: DQAS on the GPU took 438 s, including TensorFlow's first-run JIT for sm_89; a CPU timing for DQAS, QuantumNAS and RL-QAS is pending | — |
| A10 | RL adapters stop inside the episode at the budget | TensorRL: one episode used 12 995 evaluations for a budget of 2000 | stop only between episodes |
| A12 | adapters refuse start states that are neither a basis state nor \|+⟩^n | found by reading `adapter_base`: any start that was not a single basis state was sent as "plus", which is wrong for the one-hot ring-XY TSP (feasible superposition) | silently using \|+⟩^n | `adapter_base.start_spec` |
| A13 | Conditional-GQE (GQCO) only for diagonal Ising problems (tags `maxcut`, `onehot`), n ≤ the model's `num_qubit` | the code builds H = Σ_{i≤j} adj_ij Z_i Z_j; the published model was trained on such Hamiltonians up to 10 qubits | applying it to spin or molecular problems | `adapter_base.APPLIES` |
| A14 | GQCO environment exactly as the authors pin it (torch 2.1.0 cu118, qiskit 1.2.0, cuda-quantum 0.8.0, lightning 2.3.3, torch_geometric 2.5.3, transformers 4.42.1) + `setuptools<70` | without setuptools<70 the import fails (`pkg_resources` missing: lightning/torch 2.1 need it); with it, torch 2.1.0+cu118 sees the GPU | newer stack (risk of changed model loading) |
| A15 | GQCO pretrained checkpoint must be downloaded by hand | Zenodo answers 403 ("unusual traffic from your network") to this machine, both the API and the file URL; one attempt each, no retries | training our own model (the authors trained on the ABCI cluster) |
| A16 | the adapter tests (N10) are marked `slow` | they run every official code end to end (minutes each) and made the "fast" suite exceed 30 min | — |
| A17 | Conditional-GQE checkpoint selectable (`checkpoint: general` = `model.ckpt`, default; `finetuned` = `model_finetuned.ckpt`) | the authors' README: `model.ckpt` "for general purposes", the fine-tuned one "specifically for sparse graphs consisting of 10 nodes"; both solve maxcut6 exactly (Section 5) | only the general model | `adapter_base.EXTRA`, `adapters/conditional_gqe/run_adapter.py` |
| A11 | start-state conjugation U0 H U0 for codes that start at \|0…0⟩ | RL-QAS on h2 from HF reaches FCI (error 1.3e-7); the adapter energy equals the harness re-evaluation | changing the authors' environments |

### 7.4 Problems, probes and defaults

| # | decision | run evidence | rejected alternative |
|---|---|---|---|
| P1 | D1 uses each problem's own start state and pool: h2 with the qubit pool from HF | h2 with the exchange pool from HF makes 0 ADAPT steps (all gradients vanish); tfim4 / exchange also 0 steps | the seminar's \|+⟩^n everywhere |
| P2 | QAOA default `param_init: linear_ramp` | not measured: chosen from the literature (avoids the flat region near zero angles); to compare in `configs/static/qaoa_depth_sweep.yaml` | heuristic 0.01/0.01 (the seminar default) |
| P4 | pytest runs `-m 'not slow'` by default | the slow tests (LiH block dim 130 560, about 41 min; weighted MaxCut-6; adapters) were in the default run, which is why the "fast" suite timed out at 15 and 30 min | — |
| P5 | P1 is rerun completely with the current code; the v1 results are archived (`results/probe/archive/p1_v1_oldDLA`, `p1_nodla_v1_partial`, `probe_p1_v1.json`) | P1 v1 measured the old DLA closure (D5, D14, D15 not yet in place) and the O(L³) metric rank (E9), so its wall times overstate what E1 would cost now | extrapolating E1 from outdated code | `configs/probe/p1.yaml`, `p1_nodla.yaml` |
| P6 | P1 v2 runs with 6 parallel jobs; P3 runs alongside on 4 jobs (10 of 22 cores busy); P2 (pure timing) runs alone afterwards | P1 v1 with 8 jobs swapped (D11); P3 measures quality, dims and budget, not wall time. P1 wall times therefore include moderate contention, and the load average is in the logs | running everything in sequence (idle cores) or everything at once (contention, as in v1) | — |
| P7 | learning group F includes CRLQAS on the same four problems, and Conditional-GQE only on maxcut6 and tsp4p | not measured: completeness of the 25-method set; GQCO's domain (A13) | — | `configs/learn/group_F.yaml` |
| P8 | parallel runs (`--jobs > 1`) use non-daemonic processes, one per run, instead of `multiprocessing.Pool`; failures print and save their traceback (`<out>/errors.log`) | P3 run 1: 50 of 54 runs failed with "daemonic processes are not allowed to have children". Pool workers are daemonic and cannot start the DLA worker process. Every config with `dla.worker: true` and `--jobs > 1` was affected (P3, the learning groups); P1 runs its DLA inline and was not. The pool also hid the tracebacks. After the fix: 3 of 3 test runs pass with 2 jobs | `multiprocessing.Pool` | `runner._parallel` |
| P9 | P3 reports within-size (stratified) correlations next to the pooled ones | the pooled ρ(log dim, budget) = 0.91 falls to 0.32 within size; size drives both variables | pooled correlations only (the original P3 summary) | `probe.p3` → `correlations.within_size` |
| P10 | `load_runs` reads only run files (with `run_id` and `steps`) | the P3 summary crashed on `gradvar.json` in the same folder (KeyError 'steps') | — | `probe.load_runs` |
| P11 | wall study (Section 9): ladders of growing size per method, 30-min cap per run (the author's choice), ladder stops at the first run that does not finish; DLA and metric rank off (their walls are P2 / 4) | not measured beforehand; the cap is the author's | a fixed size grid for every method (wastes hours above the wall) | `scripts/bench/walls.py` |
| P12 | wall-study runs stop at the first step boundary after the cap (`budget.max_wall_s`, stop_reason `time_limit`) and are killed at cap + 600 s; every step is saved to `<run>.json.partial` | a single step can be longer than the cap at large n (one BFGS re-optimisation), and a killed run must still report its per-step times for the extrapolation | killing without partial output | `policy.grow`, `logger.RunLogger(partial=)` |
| P13 | GPU-sized wall runs (d ≥ 2^15, and every Family 4 adapter) hold a file lock, so one at a time uses the GPU; CPU-sized runs of the four lanes run concurrently (with P1 still running on 6 jobs) | GPU memory is one of the walls being measured, so it must not be shared; the CPU-sized runs take seconds to minutes, so contention changes them little (load average logged per run) | running all lanes in sequence (about 4× longer) | `walls.py uses_gpu` |
| P14 | wall study raises the step caps: `p_max` 200 for ADAPT-type and layerwise QAOA, FALQON / FQA 2000 layers with stop at target | the first launch stopped adapt_vqe on H6 at the default p_max = 40 before chemical accuracy, which measures the cap, not the wall | default caps | `walls.py with_caps` |
| P15 | run ids of molecule problems include the molecule name | the wall study's molecule ladder gave every molecule the same run id (`walls_molecule-molecule-…`), so each run overwrote the previous JSON; presets were not affected (their id is the preset name) | — | `runner.problem_id` |
| P16 | molecules H6 (12 qubits), BeH2 (14) and H8 (16), STO-3G, all orbitals, added for the size ladder; FCI by Lanczos (`eigsh`) when the N, S_z sector has more than 4000 states | H6: 918 terms, sector 400, pool 117 fermionic / 828 qubit; BeH2: 665 terms, sector 1225, pool 204 / 1488 (built in 3 s each) | — | `problems/molecules.GEOM` |
| P17 | H8 at 1.0 Å, not the H4 spacing 1.5 Å | at 1.5 Å PennyLane's built-in SCF does not reach the Hartree–Fock state: E(HF determinant) = −1.186 Ha while the lowest determinant in the sector is −3.087 Ha (FCI −3.995). At 1.0 Å the HF determinant is the lowest one (−4.1744; FCI −4.3076). H6 at 1.5 Å is consistent (−2.7502 both) | a broken start state | `molecules.GEOM["H8"]` |
| P18 | wall study within the author's 4-hour total budget (2026-12-08 03:15 → runs end 06:50, report by 07:15): breadth first (all methods at size s before size s+1), up to 3 concurrent CPU-sized runs per lane (tsp 2, search 1), cap 15 min for CPU-sized and 10 min for GPU-sized runs (a GPU run still holds the GPU alone), no run past the deadline; capped runs feed the extrapolation through their time per round | the author: "you have 4h time budget if you are running parallel, 30 mins was a single run utilising full gpu". With per-method ladders and 30-min caps, the first launch would have needed ≈ 20 h (≈ 33 method ladders × ≈ 40 min) | method-by-method ladders with 30-min caps (P11, replaced) | `walls.py main` |
| P19 | records from the first launch at ≥ 16 qubits (MaxCut, molecules) and the OOM kills were moved to `results/walls/archive_pre_memfix.jsonl` and rerun | they measured the per-operator caches of E11, not the methods | keeping them | — |
| P20 | P1 v2 with the inline DLA stopped at 117/132 after 4.3 h; the 15 missing runs are reported as unfinished (≥ 2.8 h) by the P1 summary; P1 without the DLA then started (6 jobs, concurrent with the wall study) | the last trace update of the remaining runs was 23:20 (TSP-6 seed 1091 pos-pool and MaxCut-12 runs); at 03:20 their processes (231–817 MB RSS) were still inside the inline exact closure. The summary's threshold for "unfinished" is 2 h 50 min (`P1_UNFINISHED_AFTER_S`), so waiting longer changes nothing in the table | waiting for them (blocks P1-without-DLA, P4 and P2 for an unknown time) | — |
| P21 | P1 without the DLA stopped at 64/132 at 03:48 and moved after the wall study (rerun with `--resume`); the wall study's search-lane records of DQAS and QuantumNAS at 6 qubits (killed at the 10-min cap) moved to `results/walls/archive_gpu_contention.jsonl` and rerun | nvidia-smi at 03:47: 7.7 GB of 8 GB GPU memory and 62 % utilisation held by the six P1 workers (one-hot penalty / ring-XY TSP with 16 and 25 qubits run on the GPU under `device: auto`), outside the wall study's GPU lock (P13). DQAS took 438 s alone earlier (Section 5) but was killed after 720 s here. Wall runs on the GPU must have it alone | letting both run (contaminates the GPU walls, risks GPU OOM) | — |
| P22 | Ragone check (Section 3.2): exact dim g from GF(p); a floating-point basis only for projections (purities, ad norms), with its size cross-checked against the exact dimension; ideals from the adjoint Casimir; su(d) formulas where the exact dimension shows a full u(d) block; sphere formula for so(N) molecular blocks, where Theorem 1 does not apply | validation: random u(4) = Haar formula exactly; su(2)⊕su(3) split and summed to 1e-15; TSP-4/5: 16 of 16 cases reach the prediction | `qml.lie_closure` or a float dimension (spec rule 10) | `diagnostics/lie_variance.py`, `scripts/bench/ragone_check.py` |
| P23 | P4 started at 04:03 alongside the wall study (4 jobs, CPU only: every P4 problem has d ≤ 256), with `budget.max_wall_s: 1800` per run | at 04:02 the wall study was in its GPU-sized runs (load average 2.1); P4 measures budget units, quality and layers, and its DLA seconds are a secondary column. The inline DLA cap is soft (Section 2.4; P1 runs stayed in the inline closure for > 4 h, P20), so a per-run wall limit is set | waiting for the wall study (≈ 3 h idle CPU) | `configs/probe/p4.yaml` |
| P24 | P2 split: ring, path, MaxCut and molecules run now, one process per family, in parallel with the wall study, cap 30 min / 3 GB per case; TSP (largest closures, GB-scale bases) runs after the wall study with 30 min / 10 GB. P2 options `--time-cap`, `--mem-cap` added; R1/R12 keep their 600 s cap | the author's 30-min-per-run window (P18) replaces the plan's 1 h laptop cap. A 10 GB case next to the wall runs (host RSS up to several GB at 20+ qubits) on a 15 GB machine risks the OOM kills of E11. A case that hits 3 GB is a recorded wall ("cap"), not a failure. Timing contamination: one wall-study process plus 4 single-thread P2 processes on 22 cores; the load average is logged | all of P2 alone after everything (≥ 3 h later); the plan's 1 h / 12 GB caps | `hpcqc probe p2 --families … --time-cap 1800 --mem-cap 3` |
| P25 | wall-study GPU lock made fair between lanes: a lane that needs the GPU registers its wait time (`results/walls/.gpu_wait/<lane>`); a worker takes the GPU only if no other lane has waited longer, and goes to the back of the queue after each GPU run. Drivers restarted at 04:16 (in-flight runs lost; finished runs kept) | the search lane (1 worker) got no GPU turn for 25 min (03:48–04:13) while the MaxCut and molecule lanes (3 workers each, non-blocking tries every 5 s) took the lock run after run; with about 2.5 h left the Family 4 ladder would have starved | first-come lock (P13) | `walls.py pick()` |
| P26 | wall-study report models (`walls_report.py`): (1) size growth fitted on the time of the first K rounds (not the total), on one device; (2) T = α + β·d when the fitted growth is slower than d, "~" scaled estimate when none is measured; (3) rounds needed from finished sizes, floored by the rounds of capped unfinished runs; (4) predictions anchored at the largest finished run, capped runs give lower bounds; (5) runs whose cap was shortened by the deadline are not walls; (6) time to target reported next to time to stop | the first fit (log total time vs size, last 3 finished) predicted times that *fall* with size for 6 methods (×0.1–×0.7 per step): it mixed the CPU→GPU switch at 15 qubits with round counts that differ by instance (H6 63–116 rounds vs BeH2 10). Predictions "12 q: 20 s" sat next to a measured 12-q run capped at 15 min | log-linear fit of total time | `scripts/bench/walls_report.py` |
| P27 | every registered method gets a small default demo problem and runs in its own process (`hpcqc demo`); verdict OK / RUNS / NO PROGRESS from the JSON, comparing with step 0 | the author needs to run and check each method alone; one hung or crashing method must not stop the rest (the first batch had 3 crashes and 4 timeouts) | only group configs with one shared figure per problem | `src/hpcqc/experiments/demo.py` |
| P28 | NoVa-ADAPT angle for G³ = G generators: exact degree-2 trig reconstruction (4 new energies) | coarse 5-point scan picked θ = 0 from HF and never moved on H4 (Section 3.4 item 1) | the 5-point scan; a gradient step (needs η) | `methods/feedback/nova.py` |
| P29 | VAns blocks and angles as in qvans `idinserter.py` (commit 6ee1139) | the old block could not entangle and zero angles stalled at a stationary point (Section 3.4 item 3) | Gaussian noise on the old block (tried: error 0.06, no block ever accepted) | `methods/grow/vans.py` |
| P30 | AHWO requires a feasible start (`feasible_start` tag; ring-XY one-hot encoding) | from the uniform state over all qubits, P(feasible) stayed at 0.012 forever (Section 3.4 item 4) | switching the start inside the policy (other code reads `problem.psi0`) | `problems/tsp.py`, `methods/grow/__init__.py` |
| P31 | the run JSON stays the only source; `hpcqc export` flattens any set of result directories to CSV, and `hpcqc plot` merges directories or CSVs into one figure (median and 25–75 % band per group, the plotted numbers saved as CSV) | the author wants to run E0–E3 in parallel pieces (laptop shards, A100 jobs) and combine them afterwards. Not measured: a design choice | a CSV per run as the primary output | `src/hpcqc/analysis/export.py`, `src/hpcqc/analysis/plot.py` |
| P32 | run-time estimates come from measured runs first (time to the run's own round limit at a measured size; interpolation between sizes; the fit only above the largest finished size); the DLA cost is additive (seconds per run, per method or generator-set class), clipped to rounds × cap + 60 s | the fit-everywhere version predicted times falling with size and DLA ranges up to ×130 (Section 3.5) | extrapolating the wall-study fit downwards; DLA as a multiplier | `src/hpcqc/experiments/estimate.py` |
| P33 | one standard dashboard (`hpcqc figures`) for every set of runs, drawn from flattened rows (so directories and CSVs combine): convergence, convergence cost, energy, CNOTs, parameters, feasibility, dim(DLA), metric rank, selection signal, measurements to target, saturation vs convergence, gradient variance when logged | the author's metric list (presentation v2, slides 11 and 13); the per-method six-panel demo figure could not combine runs. Not measured: a design choice | separate plot scripts per experiment | `src/hpcqc/analysis/figures.py` |
| P34 | circuit cost = naive Pauli-gadget CNOT count per step (2(w−1) per string), the same rule for every method | a compiled count would depend on the compiler and routing; the naive count is exact to compute and comparable. Not measured against a compiler | PennyLane decomposition per step (slow, compiler-dependent) | `src/hpcqc/core/circuit_cost.py` |
| P35 | every reimplemented method is compared with its paper before its numbers are used; verdicts and fixes are recorded in Section 3.6 | the paper check found 1 bug (CEO pool) and 6 methods whose rule is not the paper's (Section 3.6) | trusting the plan's one-line summaries | `reports/FINDINGS.md` 3.6 |
| P36 | paper methods take the paper's name; the previous rule stays as a named variant (`*_spec`, `*_placeholder`, `*_ovp`, `*_pool`, `ahwo_adapt_qaoa`, `nova_adapt_linesearch`); the probe configs P1/P4 name the spec variants | Section 3.6 found 13 methods off their papers; earlier P1/P4/demo numbers must stay reproducible | renaming the old rules away (loses reproducibility) or keeping the old names for the paper rules (misleading) | `src/hpcqc/methods/catalog.py` (was `methods/*/__init__.py`), `configs/probe/` |
| P37 | Geo-ADAPT with a converged inner optimiser stops ("stalled") when a repeated operator follows a re-optimisation that did not change E | `geo_adapt_bfgs` ran 33 identical steps on maxcut6 (Section 3.7 item 2) | picking the second-best operator (not the paper's rule) | `src/hpcqc/methods/grow/adapt.py` |
| P38 | Geo-ADAPT stop rule is a parameter: `geo_stop = nu` (paper √(gᵀF⁻¹g)), `max_nu` (spec 7), `grad` | the paper and the spec disagree; both are needed | one fixed rule | `src/hpcqc/methods/grow/adapt.py` |
| P39 | molecular H and H₁ enter the exact DLA with value-keyed generic weights | FQA puts them in the circuit; real integrals are not small rationals (Section 3.7 item 9) | independent generic weights per term (breaks the spin-symmetric equalities); rational approximations (break exactness) | `src/hpcqc/core/generators.py`, `src/hpcqc/problems/molecules.py` |
| P40 | Pruned-ADAPT stop criteria 1 and 3 with criterion 3 generalised to any repeated layer sequence | the paper rule without them cycles on H4 (Section 3.7 item 3) | the spec undo rule (not the paper's) | `src/hpcqc/methods/grow/rules/prune.py` |
| P46 | ADAPT has an optional scale-free mode: `stop_rule: relative` (stop when ΔH / ΔH0 < δ "converged" or max s_j < τ "stalled", s_j = \|g_j\| / (2 ΔH ‖G_j‖)), `gamma0_unit: dH0`, `opt_unit: dH0`; defaults keep the published rule | P8/P8b replay (Section 3.12): stop step identical across cost scale 0.1 / 1 / 10 in 28 of 28 TSP cases (published rule 0–8 of 28); δ = 0.01 works on 7 of 7 families (worst premature 3 %, overshoot 1.4); the best eps, 1e-5, also passes but at 10 % / 1.9 and only at natural scales | per-family tuned eps (3.8); a variance-only stop in the units of H (Nykänen 2023); τ as a stop (fires at walls that runs later pass) | `src/hpcqc/methods/grow/adapt.py`, `src/hpcqc/core/generators.py` (`op_norm`), `src/hpcqc/core/policy.py` (`obj_scale`) |
| P41 | quantum dropout uses the 4 lowest excited states for the compatible clause set | 10 states left no candidate clause on maxcut6 (Section 3.7 item 4) | SA runs as in the paper (non-deterministic set size) | `src/hpcqc/methods/grow/dropout.py` |
| P3 | TSP one-hot (n² qubits) keeps the leaking mixers as a documented negative control | test T8: p_valid ≈ 0.17 after the ring mixer | removing them |


### 7.5 Repository and tooling

| # | decision | run evidence | rejected alternative |
|---|---|---|---|
| P42 | `src/` layout with layers that import only downward (enforced by `tests/unit/test_architecture.py`); one method catalogue (`methods/catalog.py`); hand-written vs generated reports separated | 20 demos bit-identical before and after (Section 1.6, `scripts/bench/refactor_regression.py`); the move exposed a vacuous T5 test, now guarded | keeping the flat `hpcqc/` package with method metadata in four places |
| P43 | config errors are hard errors with suggestions, reported all at once; `--set` overrides; `hpcqc try` writes a config and uses the same runner as `hpcqc run` | not measured: a design choice. Before, a misspelt config key was silently replaced by its default (old `load_config` was a plain deep merge), and a misspelt problem field raised a TypeError only when its run started | warnings only; a separate learning code path |
| P44 | `-vv` teaching narration is generated from the step record and the rule docstrings (`experiments/teach.py`, `methods/explain.py`), not written per method | not measured: a design choice; every catalogue method is run with `-vv` in `tests/integration/test_every_method.py` | hand-written explanations per method (would drift from the code) |
| P45 | a browser GUI (`hpcqc gui`) as a thin front end: forms filled from the catalogue and schema, Validate/Run go through `validate`/`hpcqc run` (writing `configs/gui/<name>.yaml`), live view follows a per-run event file (`results/<name>/live/<run_id>.jsonl`, `output.events`, default on) | the author asked to configure, run and watch methods live, with CPU/GPU load, instead of the terminal. Checked: the live file carries the same step records as the run JSON (`tests/integration/test_gui.py`); headless-browser run of a 4-run MaxCut-10 experiment showed the steps advancing and statuses changing while it ran, no page errors; reachable from Windows at 127.0.0.1 | a separate GUI run loop (two code paths); a web framework / JS build (new dependencies); streaming from the runner over a socket (would miss terminal runs) |

---

## 8. How to reproduce the numbers in this file

Environment: `export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/hpcqc`, run from the repo root with
`uv run --no-sync python …`. Every benchmark script prints a header with the date, git commit (and whether
`src/hpcqc/` had uncommitted changes), package versions, hardware, load average and BLAS threads. The raw outputs are in
`reports/generated/bench/`.

| numbers | command | raw output |
|---|---|---|
| Section 4 / E1–E3 engine CPU vs GPU | `scripts/bench/engine_gpu_vs_cpu.py 10,12,13,14,15,16,17,18,20,22` | `reports/generated/bench/engine_gpu_vs_cpu.txt` |
| Section 2.3 / D4–D8 heis8 exchange | `scripts/bench/dla_heis8_exchange.py sparse`; `HPCQC_DLA_BATCH=512 … dense`; `HPCQC_DLA_BATCH=8 … dense 8` | `reports/generated/bench/dla_heis8_exchange_*.txt` |
| D8 weighted MaxCut-6 QAOA | `scripts/bench/dla_qaoa_closure.py maxcut6 600` | `reports/generated/bench/dla_qaoa_maxcut6.txt` |
| D9, D16 matrix closures | `scripts/bench/dla_matrix_closure.py tsp5f city 120`; `… tsp6f city 120` | `reports/generated/bench/dla_matrix_*.txt` |
| D1 benchmark | `hpcqc report d1` | `reports/generated/d1_dla_before_after.{json,md}` |
| P1 | `hpcqc probe p1 --jobs 6` (runs `configs/probe/p1.yaml` and `p1_nodla.yaml`) | `results/probe/p1*/`, `reports/generated/probe_p1.json` |
| Section 3.4 method demos | `hpcqc demo --all --jobs 6 --device cpu --timeout 600` (fixed methods: `--fresh`; Family 4: `--timeout 2400`) | `results/demo/*/`, `results/demo/SUMMARY.md` |
| Section 3.5 estimates and dashboards | `hpcqc estimate --refresh --table`; `hpcqc estimate --table --dla`; `hpcqc figures …` | `reports/generated/estimates*.md`, `reports/generated/walls_measured.json`, `results/demo/*/` |
| Section 4.1 wall study | `scripts/bench/walls.py --lane … --deadline …` then `scripts/bench/walls_report.py` | `results/walls/*.jsonl`, `reports/generated/walls.{md,json}`, `reports/generated/walls/*.png` |
| Section 3.8 / probe P5 | `hpcqc run configs/probe/p5_eps.yaml --jobs 6`; `scripts/bench/p5_eps_summary.py` | `results/probe/p5_eps/`, `reports/generated/p5_eps_summary.md` |
| Section 3.9 / probe P6 | `hpcqc run configs/probe/p6_selection.yaml --jobs 6`; `scripts/bench/p6_selection_summary.py` | `results/probe/p6_selection/`, `reports/generated/p6_selection_summary.md` |
| Section 3.12 / probes P8, P8b | `hpcqc run configs/probe/p8_stoprule.yaml --jobs 10`; `hpcqc run configs/probe/p8b_stoprule.yaml --jobs 12`; `scripts/bench/p8_stoprule_replay.py` | `results/probe/p8_stoprule/`, `reports/generated/p8_stoprule_replay.{md,json}` |
| Section 3.10 / stall classification | `scripts/bench/stall_diagnostic.py --runs results/probe/p3,results/probe/p4,results/probe/p1,results/probe/p5_eps --jobs 16 --time-cap 900` | `reports/generated/stalls/` |
| Section 3.11 / variance prediction, TSP-7 | `scripts/bench/p5_variance_prediction.py predict|compare`; `hpcqc run configs/probe/p7b_tsp7.yaml`, `p7c_tsp7.yaml`; `scripts/bench/p5_eps_summary.py --dir results/probe/p7b_tsp7,results/probe/p7c_tsp7` | `reports/generated/varpred/compare_all.md`, `reports/generated/p7_tsp7_10inst_summary.md` |
| Section 3.13 / probes P9, P9b | `hpcqc run configs/probe/p9_sizes.yaml`, `p9b_sizes.yaml`; `scripts/bench/p8_stoprule_replay.py --dir results/probe/p9_sizes,results/probe/p9b_sizes` | `reports/generated/p9_sizes_replay.md` |
| Section 1.6 refactor regression | `scripts/bench/refactor_regression.py --ref results/demo` | `reports/generated/bench/refactor_regression.txt` |
| tests quoted (N1, N3, N5, N12, T4, T12) | `pytest -q` (fast), `pytest -q -m slow` (slow) | — |

Caveats:
- Numbers measured before 2026-12-07 22:30 (Sections 2.3 and 4 first drafts) came from ad-hoc scratch
  scripts. The scripts above reproduce them; where a rerun differs, the `reports/generated/bench` value is the one to cite.
- The "dense, batch 8" run reproduces the old reduction size, but not the old per-row `Span.add_many` (which
  changed in D7), so it approximates the pre-change cost.

## 9. Thesis experiments on the frozen instances: E0 (2026-12-10)

Plan: `../experiments/EXPERIMENTS_SPEC.md` §10 E0. Pre-registration of what the spec leaves open:
`reports/thesis/PREREGISTRATION.md` (written before any test-seed run). Generated reports: `reports/thesis/`.
Instances: `data/instances/*.json`, frozen with SHA-256 hashes (test T16 rebuilds every non-molecule instance and
checks the hash; test seeds ≥ 2000, calibration seeds 1090–1099).

### 9.1 E0 (b) algebra census: every pilot value reproduced

Method: exact GF(p) closure (tracker rung RS: sparse elimination + known upper bounds + early stop), one forked
process per generator set, 1 h cap. Generic weights, so the TSP calibration instance (seed 1090) stands for every
instance of its size.

Evidence (`reports/thesis/e0_census.md`, `tables/res-e0-census.tex`):
- TSP 3–5 cities: all 19 pilot values of spec §8.1 reproduced (e.g. 5 cities: H_C+H_M = H_C+P_city = 145 with
  R-sectors 79 / 67; H_C + P_pos/P_adj/P_G = 576 = F²; P_G alone 276, P_pos alone 12). 6 cities: see 9.1b.
- Ring/path n = 4..12, unweighted and weighted, QAOA / P_X / P_X+: all 60 values equal the closed forms
  3n − 1 (unweighted ring QAOA), n² (unweighted path QAOA), 2n(2n − 1) (ring, every other set), n(2n − 1) (path).
- MaxCut n = 6, the two 3-regular graphs: QAOA {H_C, ΣX} = 2046 on the prism (= dim of the F-even part, saturated)
  but **1056 on K_3,3**; H_C + the first 8 ADAPT-QAOA operators: 510 (prism), 496 (K_3,3); H_C + the whole
  multi-qubit pool: 4095 = su(64) on both. The QAOA algebra depends on the graph, not only on n.
- Molecules, all nine geometries: the pool algebras do not depend on the geometry (no H in the set). H₄: fermionic
  pool 630 = so(36) on the 36-dim sector (saturated); qubit pool 8064 on 2⁸, 2016 = so(64) on its 64-state block.
  LiH (2e, 5o): fermionic 300 = so(25); qubit 130 560, block 256 states with 32 640 = so(256).

Reproduce: `python scripts/thesis/e0_census.py --cap 3600`.

### 9.2 E0 (d) calibration and what it changed

Method: `configs/thesis/e0_calibration.yaml` (1200 runs, seeds 1090–1099, every arm stops at the target, DLA off)
and `configs/thesis/e0_prune_calib.yaml` (300 runs, the pruning grid continued past the target to B). Rules in
`scripts/thesis/e0_calibrate.py`; result `reports/thesis/e0_calibration.md`.

Evidence and decisions:
- **B** (2 × the larger median cost to target): MaxCut n = 6/8/10/12: 4451 / 10714 / 19551 / 36635. Feasible TSP
  4/5/6: 222 / 4074 / 228321. ADAPT-QAOA is the binding arm on MaxCut (its 620-operator scan costs more than
  layerwise QAOA: median 9776 vs 3016 units at n = 10) and at 5–6 cities.
- **B per E1 row, not per TSP size.** Penalty QAOA at 4 cities needs a median of ≈ 59 000 units, ≈ 500 × the
  feasible-subspace arms (≈ 110). A shared B would censor the penalty arms by construction. Decision recorded in the
  pre-registration.
- **FALQON Δt:** MaxCut 0.02, feasible TSP 0.05. Penalty TSP: **no Δt of the grid is monotone on all instances**
  under the strict rule (each step E_{k+1} ≤ E_k + 1e-9). The violations at Δt = 0.01 are late wiggles of size
  < 5e-5 near the fixed point (O(Δt²) Trotter error); with a tolerance of 1e-3 of the achieved drop Δt = 0.01 passes
  (0/28 violations at the calibrated λ). Revised rule, recorded as revised.
- **Penalty λ:** 3 cities 6.0, 4 cities 2.0 (λ = 4, 8: fewer than half the instances reach the target in 60
  layers).
- **5-city qubit TSP (16 qubits), completed later the same day (Amendment A3):**
  - λ = 2.5 reaches the target on 3/10 instances; λ = 5 and λ = 10 reach it on 0/10.
  - All three medians are censored, so the λ tie was broken by the number of instances reached. This is a revision,
    made after seeing the data.
  - Ring-XY reaches the target on 0/10, so B = 2 × the largest finite penalty cost = 1 219 578.
  - In the first pass, 74 of the 76 failed runs failed on CuPy out-of-memory errors (20 GPU workers on 8 GB). The
    failed runs were rerun with 6 workers, and one CUDA illegal-address crash was rerun alone. B did not change between 9/10 and 10/10
    instances.
- **Pruning (m, κ): the rule is inert.** With target stops the runs end after 3–8 layers, before any operator is
  old enough. Continued to B, the spec rule removes 0.1–0.3 operators per run on MaxCut-8 and none on TSP-5, with
  identical quality and cost for all nine (m, κ) pairs: κ has no effect at all in this range. The tie rule gives the
  spec default (4, 0.1). Consequence for E1: the ADAPT + prune arm is expected to equal ADAPT-QAOA.
- The 4-city TSP target is nearly trivial: the H_M-QAOA median cost is 95 units (one or two layers).

Reproduce: `hpcqc run configs/thesis/e0_calibration.yaml --jobs 20 --force`; `hpcqc run
configs/thesis/e0_prune_calib.yaml --jobs 4 --force`; `python scripts/thesis/e0_calibrate.py`.

### 9.3 E0 (c) reproductions

Method: setups and reference values read from the PDFs (Zhu 2022 Sec. II B–C, Fig. 1–2, App. A–B; Magann 2022 main
text and Fig. 3; Grimsley 2019 Sec. III; Tang 2021 Sec. III A, Fig. 1–2; Vaquero-Sabater 2025 Sec. 4 and SI S10;
Sohail 2026 Sec. IV B, Fig. 2–3). Configs from `scripts/thesis/make_e0c_configs.py` and
`configs/thesis/e0c_molecules.yaml`, learning-range seeds. Verdicts with the tolerances written in
`scripts/thesis/e0_reproduce.py` before the analysis (two revisions are marked there and below).

Evidence (`reports/thesis/e0_reproductions.md`):
- **FALQON (Magann 2022): reproduced on every check.** All 5 / 19 connected cubic graphs at n = 8 / 10, 20 at
  n = 12. Δt_c (paper units) 0.040 / 0.030 / 0.030 vs 0.042 / 0.033 / 0.028; layers to r_A = 0.932 at Δt_c
  89 / 164 / 197 vs ≈ 90 / 150 / 210; to φ = 0.25: 29 / 78 / 124 vs ≈ 25 / 70 / 135. Our H_C is twice theirs, so
  our Δt is half of theirs for the same circuit.
- **ADAPT-QAOA (Zhu 2022): resource claims reproduced, depth and mixer statistics not.** Median layers to
  δE = 1e-3: 5 (paper ≈ 3), on the prism, K_3,3 and K_6 (20 weight draws each). CNOTs at the threshold 100 vs
  198–207 for QAOA (D = 3) and 160 vs 450 (D = 5): about half, as claimed. Parameters 10 vs 22–30. Not reproduced:
  the paper's ADAPT chooses ΣX in ≈ 25 % of the layers; ours never does (0 % with BFGS, 20 % with Nelder-Mead).
  The single-qubit pool is not a "modest improvement" over QAOA on K_3,3 and K_6 (worse after 15 layers).
  Nelder-Mead (the paper's optimiser) needs one more layer than BFGS.
- **ADAPT-VQE (Grimsley 2019, LiH full STO-3G, 12 qubits):** ADAPT(ε₂) chemically accurate at all four bond
  lengths; ADAPT(ε₁) has 2–5 parameters (< 10); ADAPT(ε₃) 21–23 parameters at 1.0 / 1.57 Å (< 46 = half of
  UCCSD). At 2.39 / 3.0 Å ‖g‖ never fell below 1e-3 within 60 operators.
- **qubit-ADAPT (Tang 2021, H₄ 1.5 Å): reproduced at 1e-6 Ha.** 30 parameters (paper ≈ 30); random orderings 47,
  59, 60, 71, 88 (paper 46–78); fermionic pool 19 (fewer, as in the paper). Revision: the first convergence level
  written, 1e-8, is below the BFGS floor (gtol 1e-5) of every run.
- **Pruned-ADAPT (Vaquero-Sabater 2025): not testable with our molecule builder.** The 3-21G main result needs a
  basis we do not build; the STO-3G check (SI Fig. S34, linear H₄ at 3.0 Å) hits a failed SCF (next item).
- **Geo-ADAPT (Sohail 2026, LiH 0.9 / 1.2 / 2.1 Å): not reproduced.** Operators to 1e-5 Ha: 33 / 30 / > 60 (Geo)
  vs 27 / 28 / 39 (ADAPT-VQE). The paper's ADAPT baseline uses 5 gradient-descent steps per iteration; ours
  re-optimises with BFGS, so the comparison is against a stronger baseline (documented deviation).

### 9.4 Finding: PennyLane's built-in SCF does not converge for stretched H₄; guard added

Method: Brillouin's theorem: at a converged RHF every single-excitation gradient at |HF⟩ vanishes. Computed
max |g_single| = max_j |2 Im⟨HF|H G_j|HF⟩| over the single excitations of the fermionic pool.
Evidence: H₄ at 2.5 / 3.0 Å: 0.23 / 0.07 Ha (E_HF − E_FCI = 1.14 / 1.25 Ha, vs 0.32 at 2.0 Å; the paper's PySCF
reference at 3.0 Å starts near 0.5 Ha). ADAPT then "reaches chemical accuracy" in 2 operators through
orbital-rotation singles. Every other geometry used: ≈ 1e-9 (H₂ 0.74; H₄ 0.75–1.5; LiH (2e, 5o) 1.2–3.2; LiH full
0.9–3.0; H₆, BeH₂, H₈), except **H₄ at 2.0 Å: 1.3e-5 Ha** (a frozen E2 (f) geometry; small against chemical
accuracy, recorded with every run as `brillouin_max_single_grad`). A first guard ("no determinant below the HF
one") was wrong and replaced: at stretched geometries broken-symmetry open-shell determinants legitimately lie below
RHF.
Decision: `problems/molecules.py` refuses a geometry with max |g_single| > 1e-3 Ha (`allow_bad_scf: true`
overrides).

### 9.5 E2 (d) fixed-depth gradient variance: city ≈ 2 × pos on TSP; fermionic > qubit on the block, mostly

Method: `scripts/thesis/e2_gradvar.py` (spec §8.3). S = 400 random-parameter circuits per (instance, pool, depth),
d ∈ {4, 16, 64} layers, derivative with respect to the middle mixer angle. Normalised by the squared
Hilbert–Schmidt norm of the differentiated generator on the space the state lives in (TSP: the feasible subspace;
molecules: the reachable block from |HF⟩, found by BFS; the full-space normalisation is reported too). TSP: the
frozen test instances at 4–6 cities, pools city, pos, H_M, adj, G_all; ratio city/pos per instance, then the
median with a bootstrap 95 % CI. Molecules: H₄ and LiH (2e, 5o) at the four frozen E2 (f) geometries.

Evidence (`reports/thesis/e2_gradvar.md`):
- **TSP, city/pos ratio at d = 64: 1.65 [1.58, 1.71] (4 cities), 1.96 [1.86, 2.25] (5), 1.97 [1.85, 2.09] (6).**
  The pilot expectation "≈ 2 ×" holds at 5–6 cities; at 4 cities it is smaller. At shallow depth the ratio is
  larger and grows with size: 1.87 / 2.34 / 3.22 at d = 4. Every CI excludes 1.
- The normalised variance falls by ≈ 1 order of magnitude per added city for every pool (4 → 6 cities:
  ≈ 4e-3 → ≈ 5e-5 for city at d = 64), so the pool effect is a factor 2 on top of an exponential decay in F.
- H_M (the sum of all swaps) has the largest variance at 5–6 cities; G_all and pos the smallest.
- **Molecules, block-normalised: fermionic > qubit in 23 of 24 (molecule, bond, depth) cells.** The exception is
  H₄ at 2.0 Å, d = 4 (1.07e-3 vs 1.68e-3). Examples at d = 64: H₄ 1.5 Å 5.8e-4 vs 3.1e-4; LiH 1.57 Å 9.3e-4 vs
  1.3e-4. The raw (unnormalised) variance is larger for the qubit pool everywhere, and with full-space
  normalisation the LiH order reverses (qubit > fermionic): the conclusion depends on the normaliser, so the
  block-normalised number is the one that matches spec §8.3, and the others are reported beside it.

Reproduce: `python scripts/thesis/e2_gradvar.py` (≈ 40 min on 20 cores).

## 10. E1 cross-family benchmark on the frozen test instances (2026-12-10)

Method: configs from `scripts/thesis/make_e1_configs.py` (pre-registered arms and B, `PREREGISTRATION.md`), test
seeds ≥ 2000, 10 instances per size. MaxCut n = 6, 8, 10, 12 (480 runs); feasible-subspace TSP 4, 5, 6 cities (600
runs); TSP-3 validation (200 runs). Every ADAPT-type arm runs without a stop rule to its budget B (stop rules are
replayed offline); layerwise QAOA with 3 init seeds, Random-ADAPT with 5 seeds (median over seeds per instance
first). Analysis `scripts/thesis/e1_analyze.py`: budget view (steps with cumulative budget ≤ B, best state so
far), anytime AUC of best-so-far quality (MaxCut r, TSP P_1%), cost to target (r ≥ 0.95 / P_1% ≥ 0.5) censored
at B; paired Wilcoxon over instances, Holm within each table, bootstrap CI of the median paired difference.

Evidence (`reports/thesis/e1_results.md`, per-run table `e1_runs.csv`):
- **Validation: all 200 TSP-3 runs end with feasibility 1 and r = 1** (every arm, both pools).
- **H1 holds: no arm is best on every metric.** FALQON has the best AUC in every MaxCut and TSP row, the best final
  quality at MaxCut n = 10, 12 and TSP 4–5, and the lowest cost to target everywhere (200–600 feedback units), but
  it uses all 2000 layers: 36 000–72 000 CNOTs on MaxCut (n = 6–12) vs 90–530 for ADAPT and QAOA. ADAPT-QAOA has the best
  quality at MaxCut n = 6, 8 (median r = 1.000 / 0.999); layerwise QAOA at TSP-6 (P_1% 0.99).
- **MaxCut, QAOA vs ADAPT-QAOA: no significant difference up to n = 10, QAOA ahead at n = 12.** AUC difference QAOA − ADAPT: −0.009 (n = 6, n.s.),
  +0.029 (n = 8, n.s.), +0.058 (n = 10, n.s.), **+0.082 [0.074, 0.116] at n = 12 (Holm p = 0.010)**; quality +0.034
  (p_Holm = 0.027); cost to target −2.0e4 units (p_Holm = 0.010). The cause is the selection charge: ADAPT scans
  its full multi-qubit pool (2n + 2 + 9n(n−1)/2 operators, 2 units each) every layer.
- **Feasible TSP, adaptive vs fixed swap mixer (H2 b): the fixed H_M mixer wins at 6 cities.** AUC ADAPT − QAOA H_M:
  city −0.21 [−0.39, −0.04], pos −0.36 [−0.47, −0.16] (Holm p = 0.049 each); cost to target +2.5e4 (city) and
  +7.0e4 (pos) units (Holm p = 0.018). At 5 cities no ADAPT − H_M difference survives Holm.
- **H3 (gradient vs random selection, equal B and pool): gradient wins on MaxCut by 0.14–0.17 AUC at every n**
  (Holm p = 0.008), at 5 cities with both pools (+0.09 city, +0.14 pos) and at 6 cities with pos (+0.07); city at 6
  cities +0.09, n.s.
- **Pruning is inert in E1:** ADAPT + prune equals ADAPT in every row (identical medians; at MaxCut-12 three
  instances differ by < 1e-9). Confirms the calibration (9.2).
- **Geo-ADAPT is worse than ADAPT on MaxCut** (diagonal metric: AUC −0.09 at every n, Holm p ≤ 0.01) **and not better
  on TSP** (full metric: AUC −0.20 / −0.36 vs H_M at 6 cities, same as ADAPT; 5 cities n.s.).
- **4-city row is degenerate by design of B.** B = 222 (2 × the median cost to target) leaves room for one ADAPT
  layer (≈ 110 units each); quality there is the one-layer value. Recorded as is, not changed after seeing data.
- **Spec stop rule (ε = 1e-3 on max|g|), replayed:** on MaxCut it stops 30–100 % of ADAPT runs and loses no
  quality; on 5-city TSP it stops 30 % and loses quality (median P_1% 0.46 vs 0.52 with city, 0.42 vs 0.64 with
  pos); at 6 cities it never fires within B. On Geo the score |ν| is not on the gradient scale and the rule never
  fires. Supports the scale-free stop-rule direction (FINDINGS 3.12–3.13).

Interpretation (to be weighed with the advisor): measured in the spec's cost units (one unit per expectation), the
feedback method FALQON is the cheapest to a target on every problem, at the price of circuits 100× deeper; the
gradient-selected ADAPT beats random growth but not a fixed mixer at the largest sizes, because the pool scan
dominates its cost.

Reproduce: `python scripts/thesis/make_e1_configs.py`; `hpcqc run configs/thesis/e1_{tsp3_validation,maxcut,
tsp_feasible}.yaml --jobs 8 --force`; `python scripts/thesis/e1_analyze.py`.

### 10.1 Qubit (one-hot) TSP row and H2 (a), completed later the same day

**Method.**
- `configs/thesis/e1_tsp_qubit.yaml`: penalty QAOA (3 init seeds), FALQON with penalty, and ring-XY QAOA (3 init
  seeds); 3, 4 and 5 cities = 4, 9 and 16 qubits; 10 instances each, the same instances as the feasible row; 210 runs.
  B and λ come from 9.2 and Amendment A3.
- The 5-city runs used the GPU with 2 workers and a 3 GB CuPy pool cap per worker. A first attempt with 6 workers
  crashed the WSL GPU driver and wrote no results.
- Analysis: `scripts/thesis/e1_analyze.py`, then `scripts/thesis/e1_h2a.py` (pre-registered H2 (a): instance = unit,
  paired Wilcoxon, Holm over four comparisons; a run that misses the target is censored at the qubit row's B, the
  worst case for the preserving arms).

**Evidence** (`reports/thesis/e1_results.md`, `e1_h2a.md`, figure `res-e1-tsp`):
- **H2 (a): mostly confirmed.** Constraint-preserving arms vs penalty QAOA, cost to target on the same instances:

  | Cities | Arm | Cost | Penalty QAOA cost | Instances cheaper | Holm p |
  |---|---|---|---|---|---|
  | 4 | ADAPT city | 116 | 74 872 | 10/10 | 0.008 |
  | 4 | H_M-QAOA | 95 | 74 872 | 10/10 | 0.008 |
  | 5 | H_M-QAOA | 1442 | 988 190 | 9/10 | 0.008 |
  | 5 | ADAPT city | 3068 | 988 190 | 6/10 | 0.11 (n.s.) |

  - ADAPT city at 5 cities is not significant because it reaches the target in only 60 % of its runs within its own
    small B (4074). Censoring those runs at 1.2 M makes them ties.
  - Feasibility: exactly 1 for the preserving arms; 0.998–0.999 for penalty QAOA at the end of its budget.
- **Inside the qubit row:**
  - Penalty QAOA is best on quality and AUC at 4 and 5 cities.
  - FALQON with penalty is close on AUC at 4 cities (−0.009, n.s.). It is worse at 5 cities (AUC −0.062, Holm 0.006;
    reached 10 % vs 50 %) and needs 120 000–336 000 CNOTs against 1920–10 416.
  - H1 holds again: no arm is best on every metric (the best cost at 4 cities is FALQON).
- **Ring-XY QAOA never leaves its feasible start** (60/60 runs at 4–5 cities keep the start energy to 1e-6).
  - At 3 cities this looks like a win: the 2 tours are mirror images, so the uniform start is already optimal.
  - At 4 and 5 cities, quality stays at 1/F (0.333 and 0.083).
  - Cause, checked directly: the mixer works, but every move leaks into penalised one-hot states. At β = 0.1,
    feasibility falls to 0.78 and E rises by 1.8 (λ = n). So β = 0 is a local minimum along every new layer, and
    BFGS returns to it even from random first angles (init seeds 1 and 2).
  - This is the spec T8 leak seen from the optimiser's side. It is a property of the arm, not a harness bug.

**Interpretation.** Encoding matters more than method on the TSP. On the same instances, the preserving
constructions reach the target 2–3 orders of magnitude cheaper than any penalty arm. Within each encoding, the
method ranking changes with size (H1).

**Reproduction.** `python scripts/thesis/make_e1_configs.py`; `CUPY_GPU_MEMORY_LIMIT=3221225472 hpcqc run
configs/thesis/e1_tsp_qubit.yaml --jobs 2 --set backend.device=gpu`; `python scripts/thesis/e1_analyze.py`;
`python scripts/thesis/e1_h2a.py`; `python scripts/thesis/figures.py res-e1-tsp tab-e1`.

## 11. E2 on the frozen instances (2026-12-10)

Analysis `scripts/thesis/e2_analyze.py` → `reports/thesis/e2_results.md`. Target tolerance: amendment A1 of the
pre-registration (P_1% = 0.5 by symmetry was computed as 0.4999999999; no effect on E1 or on B).

### 11.1 E2 (e) pool study (H6): scan cost decides, not algebra size; city ≈ pos

Method: gradient ADAPT-QAOA, no stop rule, the E1 budgets B; pools P_city, P_pos (from E1) and P_adj, P_G
(`configs/thesis/e2e_pools.yaml`, 60 runs), 10 test instances per size. Censored cost (cost to P_1% ≥ 0.5, set to
B if not reached), paired Wilcoxon over instances, Holm over the six pool pairs per size.

Evidence:
- Pool sizes (4 / 5 / 6 cities): city 3 / 6 / 10, pos 3 / 6 / 10, adj 2 / 3 / 4, G 9 / 36 / 100; the scan costs 2
  units per operator per layer.
- **P_G never reaches the target at 5 or 6 cities (0/10 each)**; city − G at 6 cities: −1.8e5 units
  [−2.0e5, −1.2e5] (Holm p = 0.023).
- **City vs pos: no significant difference at any size** (Holm p ≥ 0.125). At 6 cities city solves 9/10 vs pos
  6/10, median censored-cost difference −2.7e4 [−1.2e5, +4.2e3].
- **The algebra does not order the pools.** At 5 cities pos, adj and G generate the same algebra (576 = F²) and
  city a smaller one (145). Yet adj (3 operators) solves 7/10, pos and city 6/10, and G 0/10. What separates G
  is its 6–25× larger scan. Consistent with 3.8–3.9: the algebra predicts random growth, not gradient-selected
  growth.

### 11.2 E2 (f) VQE twin (H7): fermionic pool ahead in steps, not significant at n = 8; Geo fails with the qubit pool

Method: `configs/thesis/e2f_vqe.yaml` (96 runs). H₄ (0.75 / 1.0 / 1.5 / 2.0 Å) and LiH (2e, 5o; 1.2 / 1.57 / 2.4 /
3.2 Å); pools fermionic and qubit; ADAPT-VQE, Geo-ADAPT (full metric), ADAPT-VQE + prune, Random (3 seeds); 80
operators, no stop rule. Exact sector and reachable-block algebra per step. Paired fermionic − qubit comparison
of the steps to chemical accuracy (1.6 mHa; not reached = 81) over the 8 (molecule, bond) instances, Holm over
the 4 arms.

Evidence:
- **ADAPT-VQE steps to chemical accuracy, fermionic vs qubit:** H₄ 9 / 9 / 10 / 11 vs 9 / 10 / 14 / 19; LiH
  4 / 4 / 5 / 6 vs 4 / 4 / 8 / 8. Never more for fermionic, and the gap grows with the bond length. But only 5 of the
  8 pairs differ: median −1.5 [−4, 0], p = 0.063, Holm 0.19. **Not significant at this sample size.**
- **Leak of the qubit pool** (probability outside the (N, S_z) sector): ≤ 1e-3 near equilibrium, 0.021 at H₄
  1.5 Å, **0.22 at H₄ 2.0 Å**, 0.007 at LiH 3.2 Å. Chemical accuracy is still reached.
- **Geo-ADAPT with the qubit pool misses chemical accuracy at 3 of 8 geometries** (H₄ 1.5 and 2.0 Å, LiH 3.2 Å;
  final error up to 0.16 Ha). There it stalls in a small algebra (H₄ 2.0 Å: 32-state block, block algebra 15 vs
  496 for ADAPT). With the fermionic pool Geo equals ADAPT within 0–2 steps. Fermionic − qubit for Geo: Holm
  p = 0.031.
- **Algebras of the selected sets (exact):** fermionic ADAPT stays in a 20-state block with so(20) = 190 (H₄) and
  an 11-state block with so(11) = 55 (LiH), at every geometry. Qubit ADAPT reaches a 32-state block with 496
  (H₄) and 64 states with 2016 (LiH). Random growth saturates the whole pool algebra (630 / 300 fermionic; full
  8064 / 130 560 qubit) and needs 2–10× more operators.
- **Pruning** changes one run (H₄ 2.0 Å qubit: 2 removals, 18 parameters instead of 19); elsewhere identical.
- Block-normalised fixed-depth variance ratio fermionic / qubit at d = 64 (E2 d): 1.8–3.3 (H₄), 3.7–8.5 (LiH),
  largest at equilibrium.
- Check rank ≤ min(p, dim g_k): 0 violations in 96 runs.

Reproduce: `python scripts/thesis/make_e2_configs.py`; `hpcqc run configs/thesis/e2e_pools.yaml --jobs 8
--force`; `hpcqc run configs/thesis/e2f_vqe.yaml --jobs 8 --force`; `python scripts/thesis/e2_analyze.py`.

### 11.3 E2 (c) ring and path chains: the pilot expectations hold, and the larger algebra trains worse

Method: `configs/thesis/e2c_chains.yaml` (540 runs; ring and path n = 4…12; unweighted (1 graph each) and weighted
(5 weight draws each); layerwise QAOA, ADAPT-QAOA with P_X and P_X+, Geo-ADAPT (full metric) with P_X,
Random-ADAPT with P_X (5 seeds); p_max = 3n; exact dim g_k at every step; metric rank at every step).
Analysis: `scripts/thesis/e2_analyze.py` section (c).

Evidence (`reports/thesis/e2_results.md`):
- **Pilot expectations confirmed.**
  - On the unweighted ring, ADAPT with P_X+ reproduces QAOA exactly: algebra 3n − 1 (11, 17, 23, 29, 35) and the
    same layers to r ≥ 0.95 (2, 3, 4, 5, 6).
  - ADAPT with P_X grows to 2n(2n − 1) and saturates at exactly k* = n (4, 6, 8, 10, 12).
  - Unweighted path QAOA: n² (16 … 144).
- **The larger algebra trains worse.** The unweighted ring with P_X (algebra 2n(2n − 1), up to 552) never reaches
  r ≥ 0.95 within 3n layers at n ≥ 8; P_X+ and QAOA (algebra 3n − 1) reach it in n/2 layers. Same on the
  unweighted path at n ≥ 6 (P_X: full n(2n − 1), 0 % solved; QAOA: n², 100 % in ≤ 6 layers).
- **Weighted chains: QAOA's algebra is already the full bound at step 1, and QAOA is the best arm.** It solves 100 %
  of the weighted graphs at r ≥ 0.95 in 2–7 layers at every n. ADAPT P_X+ also solves 100 % but needs 4–15 layers.
  ADAPT P_X solves 0–100 % (0 % on the weighted 12-ring), Geo-full P_X 40–100 %, Random 12–80 %.
- **H5 on the chains (Geo-full P_X vs ADAPT P_X, paired over 60 graphs):**
  - k* does not differ (median 8 vs 9, Holm p = 0.23);
  - Geo ends in a smaller algebra (median final dim 84.5 vs 120; Holm p = 0.016);
  - layers to r ≥ 0.95 do not differ (14 vs 13.5, not reached = 3n + 1; p = 0.42).
- **Check rank ≤ min(p, dim g_k): 0 violations in 540 runs.**

Reproduce: `python scripts/thesis/make_e2_configs.py`; `hpcqc run configs/thesis/e2c_chains.yaml --jobs 8 --force`;
`python scripts/thesis/e2_analyze.py`.

## 12. Held-out test of the relative stop rule on the E1/E2 test runs (2026-12-10)

Pre-registered as amendment A2 (before the replay): replay of `scripts/bench/p8_stoprule_replay.py`, unchanged
except that the family regex now also matches `maxcut_graph3regular_n…` ids, on the 116 gradient-ADAPT runs of
E1 (MaxCut 6–12, TSP 4–6 with the city and pos pools) and E2 (f) (ADAPT-VQE, H₄ and LiH). The steps are cut at B.
Prediction: δ = 0.01 (τ off) works on every family and no single ε does.

Evidence (`reports/thesis/e1_stoprule_replay.md`; fire rates and the diagnosis below computed with the same
module):
- **The prediction is not confirmed as stated.**
  - At ρ = 1e-2, δ = 0.01 works on 8 of 9 families. It fails on H₄ by overshoot (7.6 ×): it fires in 1 of 8 runs
    within 80 operators.
  - ε = 1e-5 also works on 8 of 9 (H₄ overshoot 6.0) and ε = 3e-4 on 8 of 9.
  - At ρ = 1e-3, both δ ∈ {0.001, 0.003, 0.01} and ε ∈ {1e-6, 1e-5, 3e-5} work on all 9.
  - Unlike P8/P9, the E1 families have an ε window. P8's non-overlap came from the cost-scale ×0.1 / ×10 variants,
    which E1 does not contain.
- **The test is weak because B is tight.** Within B, δ = 0.01 fires in 0/20 TSP-4, 0/20 TSP-5, 0/20 TSP-6 runs and
  0–7 of 10 MaxCut runs. A rule that never fires "works" by ending at B.
- **New, and the main result: the factorisation tells stalls from convergence on held-out instances.**
  - ε = 1e-5 stops 17 MaxCut runs (n = 8, 10, 12).
  - 5 of them are converged: ΔH/ΔH0 = 0.000, max s = 0.2–0.5, r = 1.
  - 12 are stalls: ΔH/ΔH0 = 0.07–0.70, max s = 4e-7 – 1e-5, r = 0.87–0.99. **None of the 12 improves afterwards
    within B** (r at the end = r at the stop).
  - At n = 12, 7 of 10 instances stall. This is the mechanism behind ADAPT-QAOA falling behind layerwise QAOA at
    n = 12 (10): the gradient-selected circuit reaches a state where every pool gradient vanishes, far from an
    eigenstate.
  - The absolute rule stops at the same steps but cannot say which of the two happened; ΔH/ΔH0 and max s separate
    the two groups by more than four orders of magnitude in s.

Consequence: the method contribution should be framed as **stall detection** (a stop that reports "stalled at
ΔH/ΔH0 = 0.5" rather than "converged"), with δ as the convergence test. Claims about "no ε works" are restricted to
settings that vary the cost scale.

Reproduce: link the gradient-ADAPT JSONs of `results/thesis/e1_maxcut`, `e1_tsp_feasible` and `e2f_vqe` into one
directory; `python scripts/bench/p8_stoprule_replay.py --dir <dir> --out reports/thesis/e1_stoprule_replay.md`.

## 13. Exploratory: ADAPT-QAOA stalls on weighted MaxCut are strict local minima of "circuit + one layer" (2026-12-10)

Question (from 12): can a stall detected by the relative rule be escaped cheaply? Calibration seeds 1090–1099
only, so this is method development, not a test-set claim.

Method:
- New option `stall_escape: energy` in `AdaptPolicy` (off by default; `tests/unit/test_stall_escape.py` checks the
  formula against a brute-force θ scan).
- At a stall (max s < 1e-4 while ΔH/ΔH0 > 0.01), each involutory pool operator G = cP is scored by its exact 1-D
  energy drop at the trial state. E(φ) = E0 − A + A cos 2φ + B sin 2φ, with A from one extra expectation
  ⟨P ψ'|H|P ψ'⟩ and B from the gradient already measured. The drop is A + √(A² + B²). The operator is appended at
  the exact minimiser.
- Run: `configs/thesis/x1_stall_escape_calib.yaml`, ADAPT-QAOA with and without the escape on MaxCut n = 8, 10,
  12, 10 calibration instances each, E1 budgets, no stop rule (60 runs). Analysis: `scripts/thesis/x1_stall_escape.py`.
- Two stalled states rebuilt in-process:
  - one-layer scan over γ ∈ [−1.5, 1.5] × the exact best β for all 425 / 618 operators
    (`scripts/thesis/x1_stall_probe.py`);
  - Hessian of the stalled circuit, plus 20 BFGS starts with 3 extra random layers and perturbed angles
    (`scripts/thesis/x1_stall_hessian.py`).

Evidence:
- Stalls: 1/10 runs at n = 8, 5/10 at n = 10, 4/10 at n = 12 (r 0.88–0.98 at the stall, ΔH/ΔH0 0.03–0.64).
- **The escape never helps: the largest exact single-operator drop at any stall is 5e-11.** Final r and AUC are
  identical to the base arm on all 30 instances (differences < 1e-12); the extra expectations only cost budget.
- **No new layer helps either.** With the cost angle free (γ from −1.5 to 1.5) and the best angle for every pool
  operator, the best drop is ≤ 6e-12 at both rebuilt states. Since H = H_C commutes with the cost layer, this is a
  2-parameter test of every possible next ADAPT layer.
- **The stalled circuits are strict local minima:** ‖∇E‖ ≤ 8e-6, Hessian positive definite (smallest eigenvalue
  1.0 at n = 10 / seed 1093, 0.10 at n = 12 / seed 1097), 0 negative directions.
- **Escape needs joint multi-layer moves.** Three extra random layers with perturbed angles and BFGS: n = 10
  never leaves the stall in 20 starts; n = 12 reaches −6.017 from −5.701 (exact −7.670) in its best start.

Consequence: a stall of gradient ADAPT-QAOA is a genuine trap of the greedy one-operator growth, not a selection or
step-size problem. The relative rule's "stalled" label is therefore the right signal to stop or to hand over to a
different method (a multi-layer move, or a restart as layerwise QAOA). A one-operator remedy (energy sorting,
Dynamic-ADAPT-style cost re-scoring) cannot work at these points. Neither can a hand-over to FALQON on the selected
operators (`sat_stop: feedback`): its angles are β = −A_k = minus the same gradients, which vanish at the stall.
Candidate follow-up (not run): a two-operator lookahead.

## 14. E2(b): algebra profiles of the E1 runs saturate long before the target (2026-12-10)

**Method.** The exact dim g_k over GF(p), with generic weights, after every step of each E1 run on the frozen test
instances (640 runs):
- feasible TSP at 4–6 cities and weighted MaxCut-6;
- TSP 4–5 cities in the full feasible space, TSP 6 in the R+ sector (city pool only);
- k* = the first step at which the run reaches its final dimension;
- "saturated before target" = k* < the first step that meets the E1 target.

**Evidence** (`reports/thesis/e2_profiles.md`):
- **The algebra fills early on TSP.** Final dimension, median k* and median target step for the gradient arms:

  | Cities | Space | city pool: final dim | pos pool: final dim | Median k* | Median target step |
  |---|---|---|---|---|---|
  | 4 | full feasible | 18 | 36 | 2 | 1 |
  | 5 | full feasible | 145 | 576 = dim u(24) | 3 | 4–5 |
  | 6 | R+ sector | 3600 = dim u(60) | (not computed) | 4 | 15–16 |

  - On 5 and 6 cities the algebra is saturated before the target in 5/9 to 10/10 runs per arm. Random growth: 23/35,
    23/33 and 46/46.
  - At 6 cities, about 12 of the 16 steps to the target happen with dim g fixed. After step ~4, dim g holds no
    information about progress.
- **The city pool reaches the same algebra as fixed QAOA/FALQON** (H_C + H_M): 18, 145 and 3600. The pos pool reaches
  the full u(F) at 4–5 cities. This matches the pilot (FINDINGS 3.8).
- **H5 (Geo-ADAPT grows a smaller algebra) does not transfer to TSP.** Geo-ADAPT and ADAPT-QAOA end at the same
  dimension in every one of the 50 paired TSP runs. They pick identical operator sequences in only 15/50 pairs,
  and k* is equal in 44/50 (Geo smaller in 2). On rings Geo-ADAPT did end smaller (§11.3: 84.5
  vs 120). The ring effect is specific to that family.
- **MaxCut-6 is the opposite case:** the target is reached before saturation in every run (0/8 ADAPT, 0/3 Geo).
  - ADAPT-QAOA ends at 510–2046 (median 1023).
  - Geo-diag ends at 2046 in 8/10 runs.
  - Random growth exceeds 2046 in 13/50 runs (up to 2112), because some of its operators break the X^⊗n parity.
  - Fixed QAOA and FALQON stay at 2046 = 2·dim su(32), the two parity sectors.
- Random growth occasionally gets trapped in a subalgebra: 6/50 city-pool runs at 5 cities end at dim 36, and 1/50 at
  4 cities ends at 5.
- 0 rank violations (metric rank ≤ dim g) in all runs.

**Interpretation.** This supports the decision to demote per-step dim(DLA) logging (CLAUDE.md "current
direction"). On TSP the algebra is full after 2–4 steps, while convergence takes up to 16. A final dimension
separates the pools (city vs pos), but the trajectory says nothing about when a run will converge.

**Reproduction.** `python scripts/thesis/e2_profiles.py`. It reads `results/e1_*`, writes
`reports/thesis/e2_profiles.{md,json}`, and takes about 4 min with 4 workers.

**Addendum (same day).**
- **Pruning removed no operator** in any of the 60 `pruned_adapt_spec` runs profiled here (TSP 4–6, MaxCut-6). So the
  spec question "does pruning shrink the algebra?" has no test case in E1. This matches the "pruning is inert"
  result of §10.
- **On MaxCut-6 the metric rank of ADAPT-QAOA plateaus at about 12 from step 6, while p keeps growing** (median p = 22
  at step 11). Geo-diag stays at rank = p until its runs end at step 6. On TSP-5 with the city pool, rank = p
  throughout. Figure `res-e2-rank`.
- **Figures:**
  - `reports/thesis/figures/res-e2-dla-tsp`: P_1% is drawn in a stacked panel instead of the spec's second axis.
  - `res-e2-saturation` and `res-e2-rank`, from `python scripts/thesis/figures.py res-e2-dla-tsp res-e2-saturation
    res-e2-rank`.

## 15. Exploratory: a hard algebra cap on ADAPT-QAOA (method `adapt_dla_capped`, 2026-12-12)

**Question (author):** if the ansatz algebra is kept polynomial (dim g ≤ c·n²), does ADAPT still reach the
solution? This is the direct form of "keep dim g polynomial to avoid barren plateaus".

**Method.** New selection rule `select: dla_cap` (`methods/grow/rules/select.py: dla_cap_pick`). Candidates are
taken in order of |g|, and the first whose addition keeps the exact dim g ≤ cap is appended. The cap is
`dla_cap_abs` or `dla_cap_c · n^dla_cap_power`, with n = qubits (cities for the feasible TSP). Each test is an exact
GF(p) trial closure that stops just past the cap (`tracker.delta(..., limit=)`). The run stops with reason
"algebra cap" when no candidate with |g| ≥ eps fits. Defaults of every other method are unchanged.

**Evidence** (one instance: preset maxcut6, weighted 3-regular n = 6, seed 9000; multi_qubit pool; p_max 12;
target r ≥ 0.95):

| arm | cap | steps | final dim g | r | stop |
|---|---|---|---|---|---|
| adapt_qaoa (no cap) | – | 4 | 510 | 0.984 (target at step 4) | max\|g\| < 1e-3 |
| capped, c = 0.5 | 18 | 1 | 13 | 0.729 | algebra cap |
| capped, c = 1 | 36 | 2 | 25 | 0.825 | algebra cap |
| capped, c = 2 | 72 | 2 | 61 | 0.825 | algebra cap |
| capped, c = 4 | 144 | 2 | 61 | 0.825 | algebra cap |
| capped, c = 8 | 288 | 3 | 253 | 0.913 | algebra cap |

**Reading.** On this instance every operator that moves the energy further enlarges the algebra beyond the cap,
so a polynomial cap with c ≤ 8 ends the run below the target. The run that reaches the target needs dim g = 510
≈ 14·n². One instance at n = 6 cannot distinguish polynomial from exponential growth. The test needs a size ladder
(n = 6…12) with several seeds, compared with fixed-depth gradient variance, before anything is claimed.

**Reproduce:** `hpcqc try adapt_dla_capped --problem maxcut6 --set dla_cap_c=1 p_max=12 -v` (and c = 0.5, 2, 4, 8;
baseline `hpcqc try adapt_qaoa --problem maxcut6 --set p_max=12 -v`).

## 16. Rung R8: exact DLA closure on the GPU (2026-12-12, approved by the author)

**Method.** `src/hpcqc/dla/gpu.py`. The R1–R3/R6 closure is unchanged. Only the linear algebra is new: a fully
reduced echelon basis over GF(p2) is kept on the device, with p2 = 2 097 133 < 2^21. Candidates are reduced
with one modular GEMM per batch. The GEMMs run in float64 with K-blocks ≤ 2^11, so every partial sum stays
below 2^53 and is an exact integer; fmod is applied after each block. This is the standard delayed-reduction
technique of FFLAS-FFPACK (k(p−1)² < 2^53), and Berthomieu et al. 2023 give a GPU/cuBLAS version. Optional
modes:
- spin-flip / tour-reversal block structure (N = d²/2);
- an `fp32x9` limb mode, which refuses to run if its exactness self-test fails.

Use: `diagnostics.dla.backend: gpu` (GUI: Advanced → "on the GPU (R8)"). Validated against R1 with two draws and
two primes (`tests/unit/test_dla_r8.py`, `tests/integration/test_dla_r8_maxcut.py`). On maxcut6 the
`adapt_qaoa` per-step dims are identical to the CPU run (13, 61, 253, 510).

**Evidence** (RTX 4070 Laptop, calibration seeds, `reports/generated/bench/r8_gpu_dla.txt`):

| case | dim | R8 GPU | same algorithm, CPU numpy | note |
|---|---|---|---|---|
| weighted MaxCut-6 QAOA set | 2 046 | 4.3–4.8 s | – | = 2(32²−1), both seeds |
| weighted MaxCut-7 (ER) QAOA set | 8 190 | 23–28 s | 471 s | 2 draws × 2 primes agree |
| MaxCut-7 with Y mixer (no spin-flip block) | 16 383 | 157–209 s | – | = 128² − 1 |
| TSP-6 feasible, H_C + city pool | 7 199 | 48–55 s | 308 s | pilot needed ≈ 100 min single core |
| TSP-6 feasible, H_C + H_M | 7 199 | 27 s | – | |
| **weighted MaxCut-8 (3-regular) QAOA set** | **32 766** | **349 s** (6.3 GB device) | – | = 2(128²−1), saturated; at a 6 GB budget it stops at 29 622 (cap) |
| `fp32x9` mode, MaxCut-7 / TSP-6 | 8 190 / 7 199 | 107 / 119 s | – | slower than fp64 on this card; not useful here |

**Reading.** R8 is 10–20× faster than the same algorithm on the CPU. It moves the exact frontier for weighted
MaxCut from n = 7 to n = 8 on the laptop: 32 766 is the full so(256)-type bound of the two spin-flip blocks.
Section 3's statement that "MaxCut n ≥ 8 weighted is out of exact reach" holds only for the CPU path. n = 9
would need a 131 070-dim basis of length 2^16 (≈ 34 GB in float32), which is out of reach on 8 GB and possible
only on an A100-80GB. Decision D12 ("DLA stays on the CPU on the laptop") is superseded for the dense views.
The sparse/Pauli paths (D5) stay on the CPU.

**Caveat.** R8 needs the GPU memory to itself. A statevector run that has already filled the CuPy pool and an
R8 closure on the same card make each other fall back. On 2026-12-12 a 22-qubit lab run started while an R8
benchmark held the card, so it fell back to the CPU for its whole duration.

**Reproduce:** `uv run --no-sync python scripts/bench/r8_gpu_dla.py maxcut:7:1090 tspcity:6:1090` (sections A–G2:
the command line is in each block header of the output file).


## 17. The TSP tour encoding is an exact compression of a real circuit (2026-12-12)

**Question (author):** is simulating only the valid tours a trick, or the same as the quantum computer?

**Claim.** For the constraint-preserving operators of the tour encoding, the circuit on the fixed-start one-hot
register ((n−1)² qubits + 1 ancilla) never puts amplitude on an invalid bit string. Storing only the (n−1)! tour
amplitudes is then the same state vector without its zeros, so every reported number (energy, probabilities,
gradients, the optimiser path) equals that of the full circuit simulation. The claim covers the ideal (noiseless)
circuit only, like every number in this suite (D18).

**Circuits** (`problems/tsp_circuits.py`; gates h, cx, rz, rx; all-to-all connectivity, no routing):

| operator | circuit on the one-hot register | CNOTs | exact? |
|---|---|---|---|
| S(u,v) city swap, T(i,j) position swap | product of n−1 qubit SWAPs P (involution): exp(−iβP) = W·exp(−iβZ_anc)·W, W = H·controlled-P·H, ancilla in \|0⟩; CSWAP = CX·Toffoli(6 CX)·CX | 16(n−1) | yes |
| G(u,v,i,j) rectangle exchange | \|1100⟩↔\|0011⟩ on 4 wires = 8 commuting weight-4 Pauli strings, CNOT-ladder gadgets | 48 | yes |
| cost layer H_C (tour length, no penalty) | single-Z rotations + one ZZ rotation per (ordered city pair, neighbouring positions) | 2(n−1)(n−2)² | yes |
| H_M = Σ S(u,v) | the simulation applies exp(−iβH_M) exactly; the circuit given is one first-order Trotter step | 8(n−1)²(n−2) | **no** (reported as such) |

**Evidence** (`tests/unit/test_tsp_circuits.py`, `tests/unit/test_tsp.py`; all pass): every operator of the city,
position and rectangle pools and the cost layer, compiled and run gate by gate on the full register (3 and 4
cities: 5 and 10 qubits; spot check at 5 cities: 17 qubits), gives the compressed simulation's state (overlap
> 1 − 1e-9), returns the ancilla to |0⟩ and leaves no amplitude on invalid strings. The H_M circuit equals the
product of the city-swap exponentials. The CNOT counts follow the formulas. Runs now record `qubits_hw` and the
hardware CNOTs per step (TSP-5: 17 qubits; 136 CNOTs per ADAPT-QAOA layer = 72 cost + 64 swap). `T8`: the ring-XY
mixer is not constraint-preserving (17 % valid after one step from a valid tour), so it is simulated on all qubits.

**Not modelled** (stated, not hidden): noise and decoherence (on a device amplitude leaks to invalid strings),
finite shots, qubit connectivity/routing, state preparation of the uniform superposition of tours (not counted).

**Performance fix found on the way:** the tour tables were built with Python loops (10 cities: 63 s for the problem,
31 s per pool, twice per run). They are now computed by lexicographic ranking (3.8 s and 2.7 s), checked equal to
the definitions for 3–6 cities (`test_vectorised_tour_tables_equal_the_definitions`). With the setup out of the way
the GPU threshold was measured (D19).

**Reproduce:** `uv run --no-sync pytest -q tests/unit/test_tsp_circuits.py tests/unit/test_tsp.py`;
`hpcqc try adapt_qaoa --problem tsp5f --set p_max=3 -v` (JSON: `problem.qubits_hw`, `steps[].cnots`).

**Addendum (2026-12-13): whole runs, end to end.** Geo-ADAPT-QAOA runs in the tour encoding (cost layers + the
chosen swap operators, the run's own angles) were compiled to h/cx/rz/rx and run gate by gate on the full one-hot
register + ancilla, starting from the uniform superposition of tours:

| run | qubits | CNOTs | overlap with the tour simulation | probability outside valid tours |
|---|---|---|---|---|
| tsp4f, city pool, 3 layers | 10 | 216 | 1.000000000000 | 8.6e-31 |
| tsp4f, G_all pool, 6 layers | 10 | 432 | 1.000000000000 | 1.6e-30 |
| tsp5f, city pool, 4 layers | 17 | 544 | 1.000000000000 | 8.3e-31 |
| tsp5f, pos pool, 5 layers | 17 | 680 | 1.000000000000 | 1.5e-30 |
| tsp5f, G_all pool, 4 layers | 17 | 480 | 1.000000000000 | 7.9e-31 |

Constraint preservation is a property of the pool, not of the selection rule: every operator is diagonal (cost
layer) or the exponential of a permutation of valid tours, so any selection rule, order and angles keep the state
on valid tours (a Trotterised H_M too: each factor does). Not covered by the circuits: the preparation of the
uniform superposition of tours (`to_qasm` starts after it), routing, noise. Test:
`tests/unit/test_tsp_circuits.py::test_geo_adapt_qaoa_run_compiles_to_a_constraint_preserving_circuit`.

## 18. Same trajectories on another exact simulator: numpy engine vs PennyLane (2026-12-13)

**Question (author):** would a method run give the same results in Qiskit or PennyLane as in this suite, for
example Geo-ADAPT with the same seed?

**Method.** The same problem (maxcut6, seed 9000), pool, start, optimiser settings and seed, once on our numpy
engine and once on PennyLane `default.qubit` (state, energy and parameter gradients computed inside PennyLane,
autograd). Plus PennyLane's automatic differentiation of the full circuit for the selection scores.

**Evidence** (`tests/integration/test_cross_simulator.py`, 3 tests, pass):

| run | result |
|---|---|
| Geo-ADAPT, 8 steps (paper default: QNGD inner loop, 5 steps, η = 0.1) | same operators in the same order (Z2Y3, Z2Y4, Y0Z5, Z0Y1, X0X5, X1, Y0Y5, X1); energy differences 0 to 1e-13 for steps 1–5, 1e-8 for steps 6–8 |
| ADAPT-QAOA, 5 layers, BFGS | same operators; final energies equal within the tested 1e-6 |
| pool gradients after 3 layers (every 7th of the 149 operators) | 2 Im⟨ψ|HG|ψ⟩ = PennyLane autodiff within 1e-9 |

**Reading.** The simulator does not enter the result. What can differ between two correct exact simulators is
(i) the order of choices between candidates whose scores tie to rounding precision (here the closest pair,
Z2Y3 vs Y2Z3, differs by 2e-4, far above rounding), (ii) rounding amplified by the optimiser (1e-13 → 1e-8 over
8 QNGD steps here), and (iii) for random methods, the random number stream. The same instance, pool, start,
optimiser settings and seed reproduce a run; simulator wall time is not a result. Written up with the literature
on feasible-subspace simulation in `docs/SIMULATION_MODEL.md`.

**Reproduce:** `uv run --no-sync pytest -q tests/integration/test_cross_simulator.py`; or run any config with
`backend: {engine: pennylane, device: default.qubit}` and compare `steps[].chosen` and `steps[].E` with the numpy
run.

## 19. Exploratory: selection by visibility |g|/ΔG, and a 2-opt pool for the tour encoding (2026-12-13)

**Questions.** (a) Is a state-dependent visibility a better selection score than the plain gradient? Robertson
gives |g_j| ≤ 2ΔH·ΔG_j with ΔG_j = √F_jj (the diagonal of the Geo-ADAPT metric), so c_j = |g_j|/(2ΔH·ΔG_j) ∈ [0, 1]
is the energy slope per unit of state motion: the state-dependent form of the visibility s_j of 3.12 (which uses
‖G_j‖ ≥ ΔG_j). Method `adapt_visibility` (select `visibility`): argmax |g_j|/ΔG_j, everything else as ADAPT-QAOA
(BFGS, max|g| stop); 1 extra unit per candidate, as Geo-ADAPT diag. Our rule, not from a paper.
(b) Do 2-opt moves help as a TSP pool? Pool `two_opt`: V(i,j) reverses the tour between positions i and j
(1 ≤ i < j ≤ n−1, the full reversal = symmetry R left out); exact tour permutation, compiled as the product of the
position swaps T(i+q, j−q): 16(n−1)⌊(j−i+1)/2⌋ CNOTs.

**Evidence** (learning seeds; medians over the runs that reached the target; target r ≥ 0.95; `p_max` 20):

| problem | method | reached | steps | budget | CNOTs | final r | final p_opt | choice = argmax\|g\| |
|---|---|---|---|---|---|---|---|---|
| MaxCut-8 w (5) | adapt_qaoa | 5/5 | 7 | 6 435 | 182 | 0.997 | 0.900 | – |
| | adapt_visibility | 5/5 | 12 | 19 942 | 308 | 0.982 | 0.780 | 51 % |
| | geo_adapt_bfgs | 0/5 | – | – | – | 0.856 | 0.188 | – |
| MaxCut-10 w (5) | adapt_qaoa | 3/5 | 7 | 8 286 | 224 | 0.963 | 0.600 | – |
| | adapt_visibility | 4/5 | 16 | 43 192 | 501 | 0.968 | 0.461 | 58 % |
| | geo_adapt_bfgs | 1/5 | 7 | 2.6 M | 224 | 0.869 | 0.234 | – |
| TSP-6 tours (5) | adapt_qaoa [city] | 3/5 | 13 | 24 595 | 3 120 | 0.970 | 0.602 | – |
| | adapt_qaoa [pos] | 3/5 | 17 | 53 825 | 4 080 | 0.957 | 0.479 | – |
| | adapt_qaoa [two_opt] | 4/5 | 16 | 45 584 | 3 800 | 0.961 | 0.574 | – |
| | adapt_visibility [city] | 5/5 | 15 | 39 271 | 3 600 | 0.972 | 0.760 | 90 % |
| | adapt_visibility [two_opt] | 3/5 | 15 | 42 580 | 3 840 | 0.960 | 0.532 | 89 % |
| | geo_adapt_bfgs [city] | 4/5 | 10 | 18 820 | 2 520 | 0.968 | 0.686 | – |
| | geo_adapt_bfgs [two_opt] | 4/5 | 16 | 54 352 | 4 240 | 0.958 | 0.535 | – |

**Reading.**
- Visibility is **worse than the plain gradient on MaxCut**: 1.7–2.3× the steps and CNOTs to the target, 3–5× the
  budget. Dividing by ΔG rewards operators that barely move the state: at the first step it picks sumX (c ≈ 1.0,
  ΔG ≈ 0.06; the trial state is close to an eigenstate of every X-type operator) over the operator with the largest
  gradient. On TSP-6 it agrees with the gradient 90 % of the time and is not worse (5/5 reached with the city pool),
  but 5 instances cannot separate the rules. Conclusion: the normalisation by the spread belongs in the **stop rule**
  (3.12), not in the selection; the selection should keep the motion (|g| = 2ΔH·ΔG_j·c_j).
- **2-opt is not better than city swaps** under ADAPT-QAOA on TSP-6 (16 vs 13 steps, 3 800 vs 3 120 CNOTs to the
  target, one more instance reached); each 2-opt move costs up to ⌊(n−1)/2⌋ position swaps on hardware.
- Geo-ADAPT with BFGS: poor on MaxCut (as with QNGD, FINDINGS 11.2/14), best steps and CNOTs on TSP-6 with the city
  pool. Exploratory, 5 instances: no claim of significance; E1 decides.

**Tests.** `tests/unit/test_visibility.py` (score = |g|/ΔG, Robertson bound c ≤ 1, eigenstate operators score 0);
`tests/unit/test_tsp_circuits.py::test_two_opt_pool_is_the_2opt_moves_and_compiles_exactly` (definition, count,
V(i,i+1) = T(i,i+1), gate-by-gate on 17 qubits, CNOT formula).

**Reproduce:** `uv run --no-sync hpcqc run configs/learn/visibility_maxcut.yaml --jobs 8`;
`uv run --no-sync hpcqc run configs/learn/tsp_pools_2opt.yaml --jobs 8`.

## 20. Harder problems for the GUI and E-runs: molecule correlation and the TSP memory wall (2026-12-14)

**Question.** Which larger or harder problems can be offered as presets on the laptop (author: "MaxCut up to 20,
TSP up to 12 cities, harder molecules")?

**Molecules: method.** For each geometry: correlation energy E_HF − E_FCI, and the weight of the HF determinant in
the exact ground state of the N, S_z sector (|⟨HF|ψ_FCI⟩|²; near 1 = weakly correlated, below about 0.6 = strongly
correlated, i.e. growth from HF needs many operators), plus the SCF check of 9.4. STO-3G, PennyLane built-in SCF.

| molecule | bond (Å) | qubits | E_corr (mHa) | HF weight | SCF check | offered as |
|---|---|---|---|---|---|---|
| H₄ chain | 2.0 | 8 | 322 | 0.48 | 1.3e-5 (ok) | `h4_stretched` |
| H₄ chain | 2.25 | 8 | 919 | 0.05 | 0.40 (fails) | – |
| H₄ square | 1.5 | 8 | 328 | **0.000** | ok | – (see below) |
| H₆ chain | 1.75 / 1.9 | 12 | 357 / 430 | 0.46 / **0.37** | ok | `h6_stretched` (1.9) |
| H₆ chain | 2.0 | 12 | 1865 | 0.00 | 0.45 (fails) | – |
| LiH (2e, 5o) | 3.0 | 10 | 88 | 0.72 | ok | `lih_stretched` |
| BeH₂ | 2.5 | 14 | 189 | 0.54 | ok | `beh2_stretched` |
| H₈ chain | 1.25 | 16 | 209 | 0.73 | ok | `h8_stretched` |
| H₂O | 0.96 / 1.5 | 14 | 50 / 169 | 0.97 / 0.81 | ok | `h2o`, `h2o_stretched` |
| H₂O | 1.75 / 2.0 | 14 | 769 / 1418 | 0.26 / 0.01 | fails | – |
| N₂ CAS(6e, 6o) | 1.1 | 12 | 127 | 0.93 | ok | `n2` |
| N₂ CAS(6e, 6o) | 1.3 / 1.6 | 12 | 694 / 568 | **0.001** | gradient exactly 0 | – |

For comparison, the existing presets: H₂ 0.99, LiH 0.98, BeH₂ 0.97, H₈ (1.0 Å) 0.87, H₄ (1.5 Å) 0.75, H₆ (1.5 Å) 0.64.

**Reading.**
- The SCF check alone is not enough. For square H₄ and for N₂ CAS(6, 6) at 1.3–1.6 Å it passes (for N₂ the
  single-excitation gradients are exactly 0, by symmetry), but the HF determinant has weight ≈ 0 in the lowest state
  of the N, S_z sector. Either the SCF converged to a determinant of another spatial symmetry, or the lowest state of
  the sector is not the one the HF state connects to. Growth from that HF state with symmetry-conserving excitations
  cannot reach it, so these geometries are not offered. The SCF guard of 9.4 is kept as is. An HF-weight check
  is now logged with every molecule (`HF_weight`, `E_corr` in the problem meta) but does not refuse.
- The stretched presets keep the SCF converged (≤ 1.6e-9 Ha, H₄ 2.0 Å: 1.3e-5 as in 9.4) and lower the HF weight to
  0.37–0.81. The GUI marks HF weight < 0.6 as "hard".

**TSP memory wall.** The tour space stores (n−1)! tours, a permutation table per pool operator, and the swap mixer
H_M as a sparse matrix with C(n−1, 2) entries per row. The peak memory to build it, measured:

| cities | tours | peak RSS |
|---|---|---|
| 9 | 40 320 | 0.15 GB |
| 10 | 362 880 | 0.92 GB |
| 11 | 3 628 800 | > 7.4 GB after 64 s, still building (stopped by the guard script) |
| 12 | 39 916 800 | ≈ 90 GB extrapolated |

Fix (same day): the tour table is now an int8 array built directly in lexicographic order (no Python tuple list),
the rank and length computations run in blocks, and H_M is built only when a fixed-mixer method applies it (pool
methods never do), directly in CSR form. Outputs are identical for 4–9 cities (tour order, ranks, lengths, every
pool table, H_M, G_all, labels, one-hot embedding: 74 of 74 fields). Peak memory after the fix: 10 cities 0.20 GB
(was 0.92), 11 cities 1.61 GB with the 45-operator city pool (build 2.7 s, pool 49 s).

Decision: the presets go up to 10 cities (`tsp7f`–`tsp10f`); 11–12 cities are left to the A100 nodes (author).
`problems/tsp.py` refuses a tour space that needs more than 80 % of the free RAM (500 bytes per tour = problem plus
one pool, measured; 12 cities ≈ 19 GB), with a message, instead of letting WSL run out of memory
(`HPCQC_TSP_MEMORY_OK=1` skips the check); the estimator uses the same model. A 12-city ADAPT run is still estimated
at months of CPU time (linear in the 40 M tours).

DLA on large tour spaces: the tracker turned every generator into a dense F × F matrix (9 cities: 13–26 GB per
generator). It now skips dim g above 5 040 tours (8 cities; status "skipped" with the reason,
`HPCQC_DLA_FEASIBLE_MAX_D` changes the limit); the exact closure does not finish there anyway. MaxCut up to 20 qubits builds
in under a second (pool of 1 752 operators: 1.7 GB peak); the exact dim(DLA) does not finish there.

**Reproduce:** `cd scripts/bench && uv run --no-sync --project ../.. python molecule_hardness.py`;
TSP: `python -c "from hpcqc.problems import make_problem; make_problem({'type': 'tsp', 'cities': 10})"` under
`/usr/bin/time -v`.

## 21. Where the exact DLA should run: CPU or GPU (2026-12-16)

**Question (author):** should dim(DLA) start on the CPU and move to the GPU, or run on the GPU by default?

**Method.** The same operator sequences through both engines (`AlgebraTracker`, backend auto = CPU at that time, against
gpu = rung R8), 40 s per step, at most 100 s per case, RTX 4070 Laptop. Molecule sequences are the operators that the runs
in `results/learn_ceo_geo` selected; the others are {H_C, mixer}. One measurement per case.

| case | view | CPU | GPU | result |
|---|---|---|---|---|
| H4, CEO-ADAPT, 22 operators | sector, d = 36 | 2.3 s | 2.8 s | 310, both |
| LiH, CEO-ADAPT, 10 operators | sector | 0.2 s | 0.3 s | 85, both |
| H6, Geo-ADAPT | sector, d = 400 | 30 operators in 111 s: 9 914, exact | stops at the 11th: card full at 517 rows | CPU only |
| weighted MaxCut-6, QAOA set | full, d = 64 | 21.9 s | 2.0 s | 2 046, both |
| weighted MaxCut-8, QAOA set (time cap) | d = 256 | ≥ 1 626 in 56 s | ≥ 7 881 in 45 s | lower bounds |
| TSP-5, QAOA set | feasible | 0.1 s | 0.4 s | 145, both |
| Heisenberg-6, {H, mixer} | full, d = 64 | 15.3 s | 1.4 s | 1 053, both |

**Reading.** Neither is best everywhere. Dense algebras are about 10× faster on the GPU; small ones are not, and the
molecular sectors are sparse: the CPU keeps only nonzero entries, the GPU code whole d² rows.

**Decision.** `backend: auto` starts on the CPU and moves to the GPU after 3 s in one step if d ≤ 256 and the card is
free (docs/dla.md). With it MaxCut-6 takes 8.6–10.2 s and Heisenberg-6 4.6–5.1 s, the 3 s on the CPU included; the
dimensions are the same.

**Not tested:** whether a sparse GPU closure would pay off for molecules.
