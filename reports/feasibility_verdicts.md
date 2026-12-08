### 7. Verdicts per experiment (spec Section 10)

Written by hand from Sections 2–6b and FINDINGS. Status 2026-12-08 morning. Two items are marked **(pending)**:
P1 without the DLA is being completed, and P2 for the TSP family is still to run; their numbers will be filled in
when they finish.

| exp | verdict | what to cut or change | laptop / A100 |
|---|---|---|---|
| E0 (a) tests | **go** | — | laptop |
| E0 (b) algebra census | **go, with exact rungs R5/RS and sectors** | MaxCut n = 6 QAOA closes only with R12+ (R1 times out at 600 s; 2046 in 23 s with R12). Ring/path reach n = 20 in seconds (R5). Molecules: block and sector values exact up to LiH (10 q). TSP 6 cities: full city closure 7199, position pool 14 400 (P3) **(pending: P2 TSP walls per rung)** | laptop |
| E0 (c) reproduction | **go** | Conditional GQE runs with both published checkpoints, but only up to 10 qubits (the model's domain); E1 optional (2) is limited to n ≤ 10 | laptop |
| E0 (d) calibration | **go** | — | laptop |
| E1 core | **go, with the DLA off in the runs** | inline exact DLA = 177 of 224 core-hours (MaxCut block, P1 with DLA). Without it: ≈ 41 core-hours, ≈ 11 laptop hours with 20 jobs **(pending: final numbers from P1 without DLA)**. Compute dim g after the runs from the logged generator sets, only where E2 (b) needs it. Random-ADAPT on MaxCut n ≥ 10 is an outlier (> 2.8 h with DLA; optimiser-bound rounds, wall study finding 5): cap its rounds or its BFGS iterations | laptop |
| E1 stop rule | **change** | the ADAPT stop rule (max\|g\| < ε or p_max) runs long after the target is met (wall study finding 1: TSP-7 target at 40 s, stop at > 15 min). Add stop-at-target or a budget stop, with the budget B from E0 (d) | — |
| E2 (a) census | **go** | as E0 (b) | laptop |
| E2 (b) profiles | **go** for TSP 4, 5 cities and MaxCut 6; **6 cities via the sector** **(pending P2 TSP)** | offline DLA, not inline | laptop |
| E2 (c) ring/path | **go** | closures are polynomial and exact to n = 20 in < 3 s (R5) | laptop |
| E2 (d) variance | **go, and extend** | Ragone et al. Theorem 1 matches the measured variances in all 22 QAOA-type cases (FINDINGS 3.2): report the predicted variance from purities and dim g next to the measured one. Measure at depth ≥ L* (2–256 layers, depends on the pool) | laptop |
| E2 (e) pool study | **go** | — | laptop |
| E2 (f) VQE twin | **go, reading changed** | the full-space dim g does not predict the variance for H4 (qubit pool 12.8× larger algebra, almost equal variance); the reachable block does (sphere formula, N = 36 vs 64). Log the block size and block algebra as the main algebraic quantity | laptop |
| exploratory: algebra-aware selection | **keep as exploratory only** | P4: no consistent gain; the symmetry filter can empty the pool (TSP position pool, H4 qubit pool); DLA selection ≈ 100× slower on MaxCut-6 | laptop |
| E3 (a) TSP 7, 8 cities | **7 cities go, 8 cities only with stop-at-target** | ADAPT-type at 7 cities: target at 38 s – 2 min, stop rule > 15 min per run; 8 cities predicted ≥ 77 min (ADAPT-QAOA) to ≥ 2.5 h (Geo-ADAPT) to the stop rule. Layerwise QAOA: 13 min at 8 cities, ≥ 11 h at 9 | laptop; an A100 does not help (factorial growth) |
| E3 (b) MaxCut 16, 20 | **move to the laptop** | ADAPT-QAOA family finishes 18 q in ≤ 2 min on the laptop GPU (target in ≈ 10 s); 20 q predicted ≈ 3–6 min | laptop GPU |
| E3 (b) penalty TSP 6 cities (25 q) | **A100, or laptop for QAOA/FALQON only** | memory 2^25 × ≈ 128 B/amp ≈ 4.3 GB fits 8 GB for plain QAOA/FALQON; pool-based methods (≈ 1.5 KB/amp) need 50 GB → A100 80 GB | A100 for pools |
| E3 (c) hardware | not assessed | — | — |

### 8. Which direction the data supports (plan Section 7)

| direction | evidence | verdict |
|---|---|---|
| **A** keep the current design | E1 fits the laptop once the DLA is computed offline (P1); exact dims are tractable where E2 needs them (TSP 4–6 via sectors, MaxCut 6, ring/path to 20, molecular blocks) | **supported, with the DLA moved out of the run loop** |
| **B** the algebra the state sees | H4: the reachable block (N = 36 / 64) predicts the variance, the full dim g (630 / 8064) does not (FINDINGS 3.2); Theorem 1 needs the purities of ρ and O, i.e. what the state and the cost see | **supported** |
| **C** depth-aware descriptors | P3: dim g vs steps to target ρ = 0.91 pooled, but 0.32 within one size (n = 28, not significant); final metric rank vs quality ρ = −0.86. Ragone: the dim g–variance link holds only beyond L* = 2–256 layers, while ADAPT meets its targets at steps 0–9 | **partly supported**: use as the reading of the dim g results (dim g is a deep-circuit quantity), not as a separate thesis line |
| **D** algebra-aware ADAPT | P4: no consistent gain (0.69–0.81 savings on H4 qubit and ring6, 1.43–1.55 losses on H4 fermionic, λ = −1 fails); classical DLA cost ≈ 100× | **not supported** as a method contribution |
| **E** constraint-preserving adaptive mixers (TSP) | city vs position pool: ≈ 2× variance, fewer steps to target, dim ratio 2–4 (P3, FINDINGS 3.2); feasible-subspace runs are cheap to 7 cities | **supported** as the main application, sizes 4–7 cities |
| **F** simulability frontier | ring/path closures stay polynomial (2n(2n−1), exact to n = 20 in seconds); their variance stays O(1) (0.545 / 0.533 at n = 6 / 8) | **possible side result**, not a main line |

**Recommendation: A + B, with E as the application**, using C to read the dim g results:
- keep E1/E2 as specified, with the DLA computed offline, stop-at-target added, and the reachable block logged
  next to dim g;
- report the Ragone prediction next to every variance measurement;
- keep D as the exploratory section the spec already has.
