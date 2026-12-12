# Direction doc: update v3 (2026-12-10)

The living direction doc could not be opened from this session (access denied), so this file holds the update
for copying in. Every number comes from `reports/FINDINGS.md` sections 9–13. Each claim names its section.

## What the E0–E2 runs changed

| Question | Before | Now (evidence) |
|---|---|---|
| E1 backbone: does one budget give a usable ranking across families? | expected | **Yes (H1 holds, §10).** On MaxCut, FALQON has the best AUC per cost but needs 36k–72k CNOTs, against 90–530 for the pool methods. QAOA beats ADAPT at MaxCut-12 (AUC +0.082, Holm 0.010). |
| Does gradient selection beat random selection? (H3) | expected | **Yes on MaxCut**, by 0.14–0.17 in AUC (§10). Pruning has no effect, and Geo-ADAPT does worse. |
| Does the pool's algebra order the pools? (H6) | spec hypothesis | **No (§11.1).** The city and pos pools perform about the same. G_all never solves 5- or 6-city instances, and its scans cost 6–25× more. |
| Fermionic vs qubit pool (H7) | spec hypothesis | **Fermionic needs ≤ the qubit pool's steps, but n.s.** (median −1.5 steps, Holm 0.19). The qubit pool leaks up to 0.22 out of the sector (§11.2). |
| Does a larger algebra train worse? (rings/paths) | pilot | **Confirmed (§11.3).** Geo-ADAPT ends at a smaller algebra (84.5 vs 120, Holm 0.016), with k* n.s. There were 0 rank violations. |
| Gradient variance vs the pool | pilot ≈2× | **Confirmed.** The city/pos ratio is 1.65–1.97 at d = 64 and 1.87–3.22 at d = 4. The fermionic pool beats the qubit pool on the block in 23 of 24 cells (§9.5). |
| Relative stop rule on held-out data (pre-registered A2) | prediction δ = 0.01 better than ε | **Not confirmed as stated (§12).** Both rules work on 8 of 9 families, and the tight budget B makes the test weak. The split ΔH·‖G‖·s still separates 12 stalls from 5 convergences on MaxCut. |
| Can a stalled ADAPT-QAOA escape cheaply? (exploratory) | idea | **Not with one more operator or one layer (§13).** The drop is ≤ 6e-12 and the Hessian is positive definite. Three random extra layers escape at n = 12 only. A FALQON hand-over cannot work, because β = −gradient. |

## Recommended direction (unchanged in kind, sharper in scope)

1. **Backbone: E1 cross-family benchmark.** It works and gives significant, reportable orderings. Still to come:
   the penalty-TSP row, after the calibration rerun (OOM failures, see STATUS).
2. **Method contribution: the scale-free stop rule.** The held-out test did not separate it from ε. Present it as
   a diagnostic that tells "converged" from "stalled" (§12, the factorisation), not as a better stopping rule.
   The stall study (§13) adds that the stalls are real local minima of the grown circuit, not saddle points.
3. **Algebra results: mostly negative, reported as such.** The algebra size does not rank the pools under gradient
   selection (H6). It does predict the cost of random growth and the gradient variance (§9.5), and a larger algebra
   trains worse on rings (§11.3).
4. **Still to come:** the E2(b) TSP profiles and saturation (rerunning after a bug fix), and the figures
   res-e2-saturation, res-e2-dla-tsp and res-e2-rank.

## Decisions for the advisor

- Whether the stop-rule contribution is framed as a diagnostic (recommended) or needs a new held-out test with a
  looser B.
- Whether §13 (stalls as true local minima, escape only by adding several layers) deserves its own short section.
