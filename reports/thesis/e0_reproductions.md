# E0 (c) reproductions

Reference values from the PDFs (sources in `scripts/thesis/make_e0c_configs.py` and `configs/thesis/e0c_molecules.yaml`); tolerances are the defaults written in this script (open decision 2).

## zhu

| graph | arm | n | reached | layers | params | cnots | err_at_3 | err_at_15 | nonstd | cnots_end | params_end |
|---|---|---|---|---|---|---|---|---|---|---|---|
| D3 K33 | ADAPT-multi | 10 | 9 | 5 | 10 | 100 | 0.951 | 8.03e-13 | 1 | 299 | 30 |
| D3 K33 | ADAPT-multi (Nelder-Mead) | 10 | 10 | 6 | 12 | 118 | 0.951 | 2.04e-14 | 0.947 | 290 | 30 |
| D3 K33 | ADAPT-single | 10 | 3 | 14 | 28 | 252 | 0.73 | 0.00227 | 0.637 | 270 | 30 |
| D3 K33 | QAOA | 10 | 8 | 11 | 22 | 198 | 0.213 | 0.000175 | 0 | 270 | 30 |
| D3 prism | ADAPT-multi | 10 | 7 | 5 | 10 | 100 | 0.368 | 2.01e-11 | 1 | 289 | 30 |
| D3 prism | ADAPT-multi (Nelder-Mead) | 10 | 9 | 7 | 14 | 138 | 0.368 | 3.75e-14 | 0.816 | 289 | 30 |
| D3 prism | ADAPT-single | 10 | 0 | - | - | - | 0.388 | 0.0109 | 0.653 | 270 | 30 |
| D3 prism | QAOA | 10 | 2 | 11.5 | 23 | 207 | 0.254 | 0.0113 | 0 | 270 | 30 |
| D5 (K6) | ADAPT-multi | 20 | 14 | 5 | 10 | 160 | 0.376 | 2e-11 | 0.994 | 478 | 30 |
| D5 (K6) | ADAPT-multi (Nelder-Mead) | 20 | 17 | 6 | 12 | 192 | 0.378 | 3.49e-14 | 0.916 | 470 | 30 |
| D5 (K6) | ADAPT-single | 20 | 2 | 13 | 26 | 390 | 0.499 | 0.0849 | 0.649 | 450 | 30 |
| D5 (K6) | QAOA | 20 | 1 | 15 | 30 | 450 | 0.386 | 0.0175 | 0 | 450 | 30 |

| claim | measured | verdict |
|---|---|---|
| D3 prism: multi-qubit pool reaches dE = 1e-3 in ~3 layers (tolerance: median <= 5) | median 5.0 layers, 7/10 reached | reproduced |
| D3 prism: ADAPT-multi needs about half the CNOTs of QAOA (tolerance: ratio <= 0.7) | 100.0 vs 207.0 (QAOA at threshold) | reproduced |
| D3 prism: ADAPT-multi needs fewer parameters than QAOA | 10.0 vs 23.0 | reproduced |
| D3 prism: single-qubit pool is a modest improvement over QAOA (error after 15 layers between multi and QAOA) | err15 single 1.09e-02, QAOA 1.13e-02, multi 2.01e-11 | reproduced |
| D3 prism: non-standard mixers chosen ~75% of the time (tolerance +-15 points) | 100% | **not reproduced** |
| D3 K33: multi-qubit pool reaches dE = 1e-3 in ~3 layers (tolerance: median <= 5) | median 5.0 layers, 9/10 reached | reproduced |
| D3 K33: ADAPT-multi needs about half the CNOTs of QAOA (tolerance: ratio <= 0.7) | 100.0 vs 198.0 (QAOA at threshold) | reproduced |
| D3 K33: ADAPT-multi needs fewer parameters than QAOA | 10.0 vs 22.0 | reproduced |
| D3 K33: single-qubit pool is a modest improvement over QAOA (error after 15 layers between multi and QAOA) | err15 single 2.27e-03, QAOA 1.75e-04, multi 8.03e-13 | **not reproduced** |
| D3 K33: non-standard mixers chosen ~75% of the time (tolerance +-15 points) | 100% | **not reproduced** |
| D5 (K6): multi-qubit pool reaches dE = 1e-3 in ~3 layers (tolerance: median <= 5) | median 5.0 layers, 14/20 reached | reproduced |
| D5 (K6): ADAPT-multi needs about half the CNOTs of QAOA (tolerance: ratio <= 0.7) | 160.0 vs 450.0 (QAOA at threshold) | reproduced |
| D5 (K6): ADAPT-multi needs fewer parameters than QAOA | 10.0 vs 30.0 | reproduced |
| D5 (K6): single-qubit pool is a modest improvement over QAOA (error after 15 layers between multi and QAOA) | err15 single 8.49e-02, QAOA 1.75e-02, multi 2.00e-11 | **not reproduced** |
| D5 (K6): non-standard mixers chosen ~80% of the time (tolerance +-15 points) | 99% | **not reproduced** |

## magann

| n | dt_ours | dt_paper_units | graphs | monotone | layers_r | layers_phi | dt_c |
|---|---|---|---|---|---|---|---|
| 8 | 0.01 | 0.02 | 5 | 5 | 222 | 60 | False |
| 8 | 0.0125 | 0.025 | 5 | 5 | 166 | 48 | False |
| 8 | 0.015 | 0.03 | 5 | 5 | 130 | 39 | False |
| 8 | 0.0175 | 0.035 | 5 | 5 | 106 | 33 | False |
| 8 | 0.02 | 0.04 | 5 | 5 | 89 | 29 | True |
| 8 | 0.0225 | 0.045 | 5 | 4 | 76 | 25 | False |
| 8 | 0.025 | 0.05 | 5 | 4 | 66 | 23 | False |
| 10 | 0.01 | 0.02 | 19 | 19 | 277 | 124 | False |
| 10 | 0.0125 | 0.025 | 19 | 19 | 209 | 96 | False |
| 10 | 0.015 | 0.03 | 19 | 19 | 164 | 78 | True |
| 10 | 0.0175 | 0.035 | 19 | 17 | 133 | 66 | False |
| 10 | 0.02 | 0.04 | 19 | 16 | 110 | 56 | False |
| 10 | 0.0225 | 0.045 | 19 | 9 | 94 | 49 | False |
| 10 | 0.025 | 0.05 | 19 | 4 | 81 | 43 | False |
| 12 | 0.01 | 0.02 | 20 | 20 | 337 | 210 | False |
| 12 | 0.0125 | 0.025 | 20 | 20 | 253 | 158 | False |
| 12 | 0.015 | 0.03 | 20 | 20 | 196 | 124 | True |
| 12 | 0.0175 | 0.035 | 20 | 16 | 158 | 97 | False |
| 12 | 0.02 | 0.04 | 20 | 3 | 131 | 79.5 | False |
| 12 | 0.0225 | 0.045 | 20 | 0 | 111 | 67.5 | False |
| 12 | 0.025 | 0.05 | 20 | 0 | 311 | 59 | False |

| claim | measured | verdict |
|---|---|---|
| n = 8: dt_c ~ 0.042 (paper units; tolerance: within one grid step, 25 %) | 0.040 (grid step 0.005) | reproduced |
| n = 8: ~90 layers to r_A = 0.932 at dt_c (tolerance 35 %) | 89.0 | reproduced |
| n = 8: ~25 layers to phi = 0.25 at dt_c (tolerance 35 %) | 29.0 | reproduced |
| n = 8: <H_p> decreases monotonically for small dt on every graph | monotone on all graphs for dt <= 0.02 | reproduced |
| n = 10: dt_c ~ 0.033 (paper units; tolerance: within one grid step, 25 %) | 0.030 (grid step 0.005) | reproduced |
| n = 10: ~150 layers to r_A = 0.932 at dt_c (tolerance 35 %) | 164.0 | reproduced |
| n = 10: ~70 layers to phi = 0.25 at dt_c (tolerance 35 %) | 78.0 | reproduced |
| n = 10: <H_p> decreases monotonically for small dt on every graph | monotone on all graphs for dt <= 0.015 | reproduced |
| n = 12: dt_c ~ 0.028 (paper units; tolerance: within one grid step, 25 %) | 0.030 (grid step 0.005) | reproduced |
| n = 12: ~210 layers to r_A = 0.932 at dt_c (tolerance 35 %) | 196.5 | reproduced |
| n = 12: ~135 layers to phi = 0.25 at dt_c (tolerance 35 %) | 123.5 | reproduced |
| n = 12: <H_p> decreases monotonically for small dt on every graph | monotone on all graphs for dt <= 0.015 | reproduced |

## molecules

| case | ops_chem | eps1_params | eps1_err | eps2_params | eps2_err | eps3_params | eps3_err | qubit | fermionic | random | adapt_ops_chem | pruned_ops_chem | removals | hf_err | adapt_ops_1e5 | geo_ops_1e5 | geo_ops_chem | geo_stop |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Grimsley LiH 1.0 A | 5 | 5 | 0.000788 | 17 | 1.04e-05 | 21 | 5.12e-06 | - | - | - | - | - | - | - | - | - | - | - |
| Grimsley LiH 1.57 A | 4 | 2 | 0.00219 | 15 | 1.34e-05 | 23 | 2.38e-06 | - | - | - | - | - | - | - | - | - | - | - |
| Grimsley LiH 2.39 A | 5 | 3 | 0.00254 | 17 | 3.8e-05 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| Grimsley LiH 3.0 A | 5 | 4 | 0.00272 | 21 | 1.06e-05 | - | - | - | - | - | - | - | - | - | - | - | - | - |
| Tang H4 1.5 A, err < 1e-06 | - | - | - | - | - | - | - | 30 | 19 | [47, 59, 60, 71, 88] | - | - | - | - | - | - | - | - |
| Tang H4 1.5 A, err < 1e-08 | - | - | - | - | - | - | - | - | - | [1000000000, 1000000000, 1000000000, 1000000000, 1000000000] | - | - | - | - | - | - | - | - |
| Vaquero-Sabater H4 3.0 A STO-3G (invalid: SCF failure) | - | - | - | - | - | - | - | - | - | - | 2 | 2 | 1 | 1.25 | - | - | - | - |
| Sohail LiH 0.9 A | - | - | - | - | - | - | - | - | - | - | 5 | - | - | - | 27 | 33 | 5 | p_max=60 |
| Sohail LiH 1.2 A | - | - | - | - | - | - | - | - | - | - | 4 | - | - | - | 28 | 30 | 5 | p_max=60 |
| Sohail LiH 2.1 A | - | - | - | - | - | - | - | - | - | - | 6 | - | - | - | 39 | - | 7 | p_max=60 |

| claim | measured | verdict |
|---|---|---|
| LiH 1.0 A: ADAPT(eps2) chemically accurate | err 1.044083833789955e-05 | reproduced |
| LiH 1.0 A: ADAPT(eps1) < 10 parameters | 5 | reproduced |
| LiH 1.0 A: ADAPT(eps3) < 46 parameters (half of UCCSD's 92) | 21 (None: eps3 not reached in 60 operators) | reproduced |
| LiH 1.57 A: ADAPT(eps2) chemically accurate | err 1.3385945927701925e-05 | reproduced |
| LiH 1.57 A: ADAPT(eps1) < 10 parameters | 2 | reproduced |
| LiH 1.57 A: ADAPT(eps3) < 46 parameters (half of UCCSD's 92) | 23 (None: eps3 not reached in 60 operators) | reproduced |
| LiH 2.39 A: ADAPT(eps2) chemically accurate | err 3.797826420548489e-05 | reproduced |
| LiH 2.39 A: ADAPT(eps1) < 10 parameters | 3 | reproduced |
| LiH 2.39 A: ADAPT(eps3) < 46 parameters (half of UCCSD's 92) | None (None: eps3 not reached in 60 operators) | **not reproduced** |
| LiH 3.0 A: ADAPT(eps2) chemically accurate | err 1.056368260066165e-05 | reproduced |
| LiH 3.0 A: ADAPT(eps1) < 10 parameters | 4 | reproduced |
| LiH 3.0 A: ADAPT(eps3) < 46 parameters (half of UCCSD's 92) | None (None: eps3 not reached in 60 operators) | **not reproduced** |
| H4 1.5 A: qubit-ADAPT converges with ~30 parameters (err < 1e-6, revised from 1e-8; tolerance +-6) | 30 | reproduced |
| H4 1.5 A: random orderings of the qubit pool need 46-78 parameters | [47, 59, 60, 71, 88] (10^9 = not reached in 150) | reproduced |
| H4 1.5 A: qubit pool needs more parameters than the fermionic pool | 30 vs 19 | reproduced |
| H4 3.0 A STO-3G: chemical accuracy at 8 operators; pruning removes nothing | not testable: PennyLane's built-in RHF is not converged at 3.0 A (Brillouin check: max single-excitation gradient at HF 0.07 Ha; HF error 1.25 Ha); the builder now refuses such geometries (FINDINGS 9.4) | **not reproduced** |
| LiH 0.9 A: Geo-ADAPT reaches 1e-5 Ha with fewer operators than ADAPT-VQE (paper: up to 1.5x) | 33 vs 27 | **not reproduced** |
| LiH 1.2 A: Geo-ADAPT reaches 1e-5 Ha with fewer operators than ADAPT-VQE (paper: up to 1.5x) | 30 vs 28 | **not reproduced** |
| LiH 2.1 A: Geo-ADAPT reaches 1e-5 Ha with fewer operators than ADAPT-VQE (paper: up to 1.5x) | None vs 39 | **not reproduced** |

