# Stall classification and pool floors

Generated 2026-12-09 07:00 by scripts/bench/stall_diagnostic.py (definitions: src/hpcqc/diagnostics/stalls.py).

## A. Why the runs stopped

518 runs classified, 46 skipped.

| wall | runs |
|---|---|
| target | 473 |
| visible | 43 |
| pool | 2 |

| run | stop reason | wall | var_rel | f_alg | f_pool | f_layer | block | algebra on block | full | floor - E0 | E - floor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p3-ring_n8-adapt_qaoa[poolx_single]-bfgs-s0 | max|g| < 0.001 | **pool** | 0.0156 | - | 2.45e-13 | 1.65e-12 | 128 | - | no | -7.11e-15 | 2 |
| p4-ring6-adapt_sat_feedback[poolx_single]-bfgs-s0 | p_max=18 | **pool** | 0.035 | 0.125 | 1.2e-25 | 8.15e-25 | 32 | 66 | no | 4.44e-15 | 2.24 |
| p1-maxcut_n10_seed1090_weightedTrue-adapt_qaoa[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 5.49e-08 | - | 3.25e-05 | 9.74e-06 | 1024 | - | no | -2.04e-14 | 1.58e-05 |
| p1-maxcut_n10_seed1090_weightedTrue-geo_adapt_diag[poolmulti_qubit]-bfgs-s0 | max|nu| < 0.001 | **target** | 4.73e-13 | - | - | - | 1024 | - | no | -2.04e-14 | 4.39e-11 |
| p1-maxcut_n10_seed1090_weightedTrue-pruned_adapt[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 5.49e-08 | - | 3.25e-05 | 9.74e-06 | 1024 | - | no | -2.04e-14 | 1.58e-05 |
| p1-maxcut_n10_seed1091_weightedTrue-adapt_qaoa[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000323 | - | 1.53e-14 | 5.4e-14 | 1024 | - | no | 4.44e-15 | 0.22 |
| p1-maxcut_n10_seed1091_weightedTrue-geo_adapt_diag[poolmulti_qubit]-bfgs-s0 | p_max=40 | **target** | 0.000657 | - | 4.72e-06 | 1.89e-05 | 1024 | - | no | 4.44e-15 | 0.194 |
| p1-maxcut_n10_seed1091_weightedTrue-pruned_adapt[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000323 | - | 1.53e-14 | 5.4e-14 | 1024 | - | no | 4.44e-15 | 0.22 |
| p1-maxcut_n6_seed1090_weightedTrue-adapt_qaoa[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 5.29e-13 | - | - | - | 64 | 4095 | yes | -4.88e-15 | 2.7e-11 |
| p1-maxcut_n6_seed1090_weightedTrue-geo_adapt_diag[poolmulti_qubit]-bfgs-s0 | max|nu| < 0.001 | **target** | 9.77e-08 | 1 | 6.26e-05 | 6.55e-05 | 64 | 4095 | yes | -4.88e-15 | 2.13e-06 |
| p1-maxcut_n6_seed1090_weightedTrue-pruned_adapt[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 5.29e-13 | - | - | - | 64 | 4095 | yes | -4.88e-15 | 2.7e-11 |
| p1-maxcut_n6_seed1090_weightedTrue-random_adapt[poolmulti_qubit]-bfgs-s0 | p_max=40 | **target** | 7.94e-07 | 1 | 0.00233 | 0.0141 | 64 | 4095 | yes | -4.88e-15 | 1.7e-05 |
| p1-maxcut_n6_seed1091_weightedTrue-adapt_qaoa[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 6.18e-14 | - | - | - | 64 | 4095 | yes | -2.22e-15 | 2.33e-12 |
| p1-maxcut_n6_seed1091_weightedTrue-geo_adapt_diag[poolmulti_qubit]-bfgs-s0 | max|nu| < 0.001 | **target** | 1.38e-12 | - | - | - | 64 | 4095 | yes | -2.22e-15 | 2.08e-11 |
| p1-maxcut_n6_seed1091_weightedTrue-pruned_adapt[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 6.18e-14 | - | - | - | 64 | 4095 | yes | -2.22e-15 | 2.33e-12 |
| p1-maxcut_n6_seed1091_weightedTrue-random_adapt[poolmulti_qubit]-bfgs-s0 | p_max=40 | **target** | 0.00209 | 1 | 0.00258 | 0.013 | 64 | 4095 | yes | -2.22e-15 | 0.0352 |
| p1-maxcut_n8_seed1090_weightedTrue-adapt_qaoa[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 9.57e-13 | - | - | - | 256 | - | no | -1.78e-15 | 0.0172 |
| p1-maxcut_n8_seed1090_weightedTrue-geo_adapt_diag[poolmulti_qubit]-bfgs-s0 | max|nu| < 0.001 | **target** | 9.12e-13 | - | - | - | 256 | - | no | -1.78e-15 | 4.11e-11 |
| p1-maxcut_n8_seed1090_weightedTrue-pruned_adapt[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 9.63e-13 | - | - | - | 256 | - | no | -1.78e-15 | 0.0172 |
| p1-maxcut_n8_seed1090_weightedTrue-random_adapt[poolmulti_qubit]-bfgs-s0 | p_max=40 | **target** | 0.000869 | - | 0.000932 | 0.000443 | 256 | - | no | -1.78e-15 | 0.0495 |
| p1-maxcut_n8_seed1091_weightedTrue-adapt_qaoa[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 3.69e-13 | - | - | - | 256 | - | no | -1.42e-14 | 1.84e-11 |
| p1-maxcut_n8_seed1091_weightedTrue-geo_adapt_diag[poolmulti_qubit]-bfgs-s0 | p_max=40 | **target** | 0.000867 | - | 1.12e-05 | 8.11e-06 | 256 | - | no | -1.42e-14 | 0.0187 |
| p1-maxcut_n8_seed1091_weightedTrue-pruned_adapt[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 3.69e-13 | - | - | - | 256 | - | no | -1.42e-14 | 1.84e-11 |
| p1-maxcut_n8_seed1091_weightedTrue-random_adapt[poolmulti_qubit]-bfgs-s0 | p_max=40 | **target** | 1.44e-09 | - | 0.000425 | 0.00134 | 256 | - | no | -1.42e-14 | 2.3e-08 |
| p1-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.63e-14 | - | - | - | 3 | 9 | yes | 0 | 8.79e-14 |
| p1-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000279 | 1 | 0.000209 | 0.000347 | 6 | 36 | yes | 0 | 0.00919 |
| p1-tsp_cities4_encodingfeasible_seed1090-geo_adapt[poolcity]-bfgs-s0 | max|nu| < 0.001 | **target** | 1.63e-14 | - | - | - | 3 | 9 | yes | 0 | 8.79e-14 |
| p1-tsp_cities4_encodingfeasible_seed1090-geo_adapt[poolpos]-bfgs-s0 | max|nu| < 0.001 | **target** | 0.000268 | 1 | 2.83e-05 | 0.000309 | 6 | 36 | yes | 0 | 0.00898 |
| p1-tsp_cities4_encodingfeasible_seed1090-pruned_adapt[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.63e-14 | - | - | - | 3 | 9 | yes | 0 | 8.79e-14 |
| p1-tsp_cities4_encodingfeasible_seed1090-pruned_adapt[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000279 | 1 | 0.000209 | 0.000347 | 6 | 36 | yes | 0 | 0.00919 |
| p1-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 7.64e-12 | - | - | - | 3 | 9 | yes | 0 | 4.24e-11 |
| p1-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 2.23e-10 | 1 | 0.0609 | 0.000126 | 6 | 36 | yes | 0 | 1.05e-09 |
| p1-tsp_cities4_encodingfeasible_seed1091-geo_adapt[poolcity]-bfgs-s0 | max|nu| < 0.001 | **target** | 1.46e-11 | - | - | - | 3 | 9 | yes | 0 | 6.2e-12 |
| p1-tsp_cities4_encodingfeasible_seed1091-geo_adapt[poolpos]-bfgs-s0 | max|nu| < 0.001 | **target** | 4.11e-10 | 1 | 0.0898 | 0.175 | 6 | 36 | yes | 4.44e-16 | 1.46e-10 |
| p1-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.44e-09 | 1 | 0.0337 | 0.488 | 3 | 9 | yes | 0 | 6.47e-10 |
| p1-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 7.04e-11 | - | - | - | 6 | 36 | yes | 4.44e-16 | 3.25e-11 |
| p1-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.97e-08 | 0.543 | 0.00266 | 0.0258 | 12 | 79 | no | -8.88e-16 | 2.3e-05 |
| p1-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.98e-05 | 1 | 1.71e-05 | 0.00103 | 24 | 576 | yes | -4.44e-16 | 0.000121 |
| p1-tsp_cities5_encodingfeasible_seed1090-geo_adapt[poolcity]-bfgs-s0 | max|nu| < 0.001 | **target** | 2.91e-06 | 0.655 | 0.00609 | 0.0252 | 12 | 79 | no | -8.88e-16 | 4.77e-05 |
| p1-tsp_cities5_encodingfeasible_seed1090-geo_adapt[poolpos]-bfgs-s0 | max|nu| < 0.001 | **target** | 7.21e-05 | 1 | 0.000434 | 0.000103 | 24 | 576 | yes | -4.44e-16 | 0.000119 |
| p1-tsp_cities5_encodingfeasible_seed1090-pruned_adapt[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.97e-08 | 0.543 | 0.00266 | 0.0258 | 12 | 79 | no | -8.88e-16 | 2.3e-05 |
| p1-tsp_cities5_encodingfeasible_seed1090-pruned_adapt[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.98e-05 | 1 | 1.71e-05 | 0.00103 | 24 | 576 | yes | -4.44e-16 | 0.000121 |
| p1-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 4.4e-08 | 0.5 | 8.32e-05 | 0.0023 | 12 | 79 | no | -8.88e-16 | 2.16e-05 |
| p1-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 9.11e-07 | 1 | 3.59e-06 | 7.72e-05 | 24 | 576 | yes | -4.44e-16 | 4.65e-06 |
| p1-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.52e-07 | 0.562 | 0.0139 | 0.056 | 12 | 79 | no | 4.44e-16 | 9.34e-07 |
| p1-tsp_cities5_encodingfeasible_seed1091-geo_adapt[poolcity]-bfgs-s0 | max|nu| < 0.001 | **target** | 2.29e-06 | 0.638 | 0.0108 | 0.0166 | 12 | 79 | no | 4.44e-16 | 5.99e-06 |
| p1-tsp_cities5_encodingfeasible_seed1091-geo_adapt[poolpos]-bfgs-s0 | max|nu| < 0.001 | **target** | 5.06e-05 | 1 | 0.000258 | 0.00174 | 24 | 576 | yes | -1.33e-15 | 0.00033 |
| p1-tsp_cities5_encodingfeasible_seed1091-pruned_adapt[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.52e-07 | 0.562 | 0.0139 | 0.056 | 12 | 79 | no | 4.44e-16 | 9.34e-07 |
| p1-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.23e-08 | 0.506 | 0.000168 | 0.0717 | 12 | 79 | no | 4.44e-16 | 7.64e-08 |
| p1-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 4.97e-08 | 1 | 6.88e-05 | 0.0114 | 24 | 576 | yes | -1.33e-15 | 9.7e-08 |
| p1-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000218 | 1 | 6.7e-06 | 1.77e-05 | 60 | 3600 | yes | -4.44e-16 | 0.000553 |
| p1-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00181 | - | 1.41e-05 | 2.05e-05 | 120 | - | no | -1.78e-15 | 0.0054 |
| p1-tsp_cities6_encodingfeasible_seed1090-geo_adapt[poolcity]-bfgs-s0 | max|nu| < 0.001 | **target** | 4.99e-05 | 1 | 2.6e-05 | 0.00018 | 60 | 3600 | yes | -4.44e-16 | 0.000176 |
| p1-tsp_cities6_encodingfeasible_seed1090-geo_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00275 | - | 1.94e-05 | 0.000162 | 120 | - | no | -1.78e-15 | 0.00895 |
| p1-tsp_cities6_encodingfeasible_seed1090-pruned_adapt[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000218 | 1 | 6.7e-06 | 1.77e-05 | 60 | 3600 | yes | -4.44e-16 | 0.000553 |
| p1-tsp_cities6_encodingfeasible_seed1090-pruned_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00186 | - | 3.13e-06 | 8.33e-06 | 120 | - | no | -1.78e-15 | 0.00544 |
| p1-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 3.45e-06 | 1 | 0.000606 | 0.000566 | 60 | 3600 | yes | -4.44e-16 | 3.79e-05 |
| p1-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00591 | - | 3.06e-05 | 0.000156 | 120 | - | no | -1.78e-15 | 0.0191 |
| p1-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 8.03e-05 | 1 | 4.29e-05 | 0.000137 | 60 | 3600 | yes | 0 | 0.00111 |
| p1-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000463 | - | 2.42e-06 | 6.34e-05 | 120 | - | no | -1.33e-15 | 0.0102 |
| p1-tsp_cities6_encodingfeasible_seed1091-geo_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.55e-05 | 1 | 0.000278 | 0.000368 | 60 | 3600 | yes | 0 | 0.000112 |
| p1-tsp_cities6_encodingfeasible_seed1091-geo_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00104 | - | 1.35e-05 | 2.99e-05 | 120 | - | no | -1.33e-15 | 0.0132 |
| p1-tsp_cities6_encodingfeasible_seed1091-pruned_adapt[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 8.03e-05 | 1 | 4.29e-05 | 0.000137 | 60 | 3600 | yes | 0 | 0.00111 |
| p1-tsp_cities6_encodingfeasible_seed1091-pruned_adapt[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000463 | - | 2.42e-06 | 6.34e-05 | 120 | - | no | -1.33e-15 | 0.0102 |
| p1-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 3.37e-05 | 1 | 0.00151 | 0.000599 | 60 | 3600 | yes | 0 | 0.000141 |
| p1-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.000958 | - | 1.61e-05 | 9.08e-05 | 120 | - | no | -1.33e-15 | 0.0115 |
| p3-h4-adapt_vqe[poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0105 | - | 36 | 630 | yes | 2.44e-15 | 7.55e-07 |
| p3-h4-adapt_vqe[poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 1.53e-08 | 1 | 0.00024 | - | 64 | 2016 | no | 1.33e-15 | 1.44e-07 |
| p3-ring_n6-adapt_qaoa[poolx_plus]-bfgs-s0 | max|g| < 0.001 | **target** | 4.93e-16 | - | - | - | 32 | 66 | no | 4.44e-15 | 1.07e-14 |
| p3-ring_n6-adapt_qaoa[poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.46e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 8.79e-13 |
| p3-ring_n8-adapt_qaoa[poolx_plus]-bfgs-s0 | max|g| < 0.001 | **target** | 6.3e-14 | - | - | - | 128 | - | no | -1.07e-14 | 4.04e-12 |
| p3-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.63e-14 | - | - | - | 3 | 9 | yes | 0 | 8.79e-14 |
| p3-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000279 | 1 | 0.000209 | 0.000347 | 6 | 36 | yes | 0 | 0.00919 |
| p3-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 7.64e-12 | - | - | - | 3 | 9 | yes | 0 | 4.24e-11 |
| p3-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 7.15e-13 | - | - | - | 3 | 9 | yes | 0 | 2.45e-12 |
| p3-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 3.06e-14 | - | - | - | 3 | 9 | yes | 0 | 8.44e-14 |
| p3-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 2.23e-10 | 1 | 0.0609 | 0.000126 | 6 | 36 | yes | 0 | 1.05e-09 |
| p3-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 1.27e-10 | 1 | 0.0255 | 0.061 | 6 | 36 | yes | 0 | 2.05e-09 |
| p3-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.26e-08 | 1 | 0.00123 | 0.0167 | 6 | 36 | yes | 0 | 2.8e-07 |
| p3-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.44e-09 | 1 | 0.0337 | 0.488 | 3 | 9 | yes | 0 | 6.47e-10 |
| p3-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 2.98e-12 | - | - | - | 3 | 9 | yes | 0 | 1.42e-12 |
| p3-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.5e-11 | - | - | - | 3 | 9 | yes | 0 | 7.34e-12 |
| p3-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 7.04e-11 | - | - | - | 6 | 36 | yes | 4.44e-16 | 3.25e-11 |
| p3-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 3.76e-10 | 1 | 0.0311 | 0.309 | 6 | 36 | yes | 4.44e-16 | 1.49e-10 |
| p3-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.98e-10 | 1 | 0.00191 | 0.0871 | 6 | 36 | yes | 4.44e-16 | 8.97e-11 |
| p3-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.97e-08 | 0.543 | 0.00266 | 0.0258 | 12 | 79 | no | -8.88e-16 | 2.3e-05 |
| p3-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.98e-05 | 1 | 1.71e-05 | 0.00103 | 24 | 576 | yes | -4.44e-16 | 0.000121 |
| p3-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 4.4e-08 | 0.5 | 8.32e-05 | 0.0023 | 12 | 79 | no | -8.88e-16 | 2.16e-05 |
| p3-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.67e-08 | 0.655 | 0.000412 | 0.00536 | 12 | 79 | no | -8.88e-16 | 7.08e-06 |
| p3-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.48e-08 | 0.521 | 0.000268 | 0.0414 | 12 | 79 | no | -8.88e-16 | 6.91e-08 |
| p3-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 9.11e-07 | 1 | 3.59e-06 | 7.72e-05 | 24 | 576 | yes | -4.44e-16 | 4.65e-06 |
| p3-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 2.96e-07 | 1 | 7e-06 | 0.00021 | 24 | 576 | yes | -4.44e-16 | 1.73e-06 |
| p3-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 2.75e-07 | 1 | 1.9e-06 | 0.00104 | 24 | 576 | yes | -4.44e-16 | 9.58e-06 |
| p3-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.52e-07 | 0.562 | 0.0139 | 0.056 | 12 | 79 | no | 4.44e-16 | 9.34e-07 |
| p3-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.23e-08 | 0.506 | 0.000168 | 0.0717 | 12 | 79 | no | 4.44e-16 | 7.64e-08 |
| p3-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.1e-07 | 0.668 | 9.43e-05 | 0.0245 | 12 | 79 | no | 4.44e-16 | 7.2e-07 |
| p3-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 3.66e-08 | 0.87 | 0.000133 | 0.0217 | 12 | 79 | no | 4.44e-16 | 2.99e-08 |
| p3-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 4.97e-08 | 1 | 6.88e-05 | 0.0114 | 24 | 576 | yes | -1.33e-15 | 9.7e-08 |
| p3-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 7.54e-08 | 1 | 8.48e-06 | 0.00127 | 24 | 576 | yes | -1.33e-15 | 4.41e-07 |
| p3-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 7.01e-08 | 1 | 1.37e-05 | 0.0016 | 24 | 576 | yes | -1.33e-15 | 2.67e-07 |
| p3-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000218 | 1 | 6.7e-06 | 1.77e-05 | 60 | 3600 | yes | -4.44e-16 | 0.000553 |
| p3-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00181 | - | 1.41e-05 | 2.05e-05 | 120 | - | no | -1.78e-15 | 0.0054 |
| p3-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 3.45e-06 | 1 | 0.000606 | 0.000566 | 60 | 3600 | yes | -4.44e-16 | 3.79e-05 |
| p3-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 5.77e-06 | 1 | 0.000127 | 3.04e-05 | 60 | 3600 | yes | -4.44e-16 | 4.96e-05 |
| p3-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 6.29e-06 | 1 | 0.000409 | 0.000456 | 60 | 3600 | yes | -4.44e-16 | 5.76e-05 |
| p3-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00591 | - | 3.06e-05 | 0.000156 | 120 | - | no | -1.78e-15 | 0.0191 |
| p3-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 0.00306 | - | 2.86e-05 | 5.72e-05 | 120 | - | no | -1.78e-15 | 0.00848 |
| p3-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 0.00582 | - | 7.14e-05 | 0.000161 | 120 | - | no | -1.78e-15 | 0.018 |
| p3-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 8.03e-05 | 1 | 4.29e-05 | 0.000137 | 60 | 3600 | yes | 0 | 0.00111 |
| p3-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000463 | - | 2.42e-06 | 6.34e-05 | 120 | - | no | -1.33e-15 | 0.0102 |
| p3-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 3.37e-05 | 1 | 0.00151 | 0.000599 | 60 | 3600 | yes | 0 | 0.000141 |
| p3-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.08e-05 | 1 | 4.82e-05 | 0.000369 | 60 | 3600 | yes | 0 | 7.38e-05 |
| p3-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.36e-05 | 1 | 0.00051 | 0.00323 | 60 | 3600 | yes | 0 | 8.59e-05 |
| p3-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.000958 | - | 1.61e-05 | 9.08e-05 | 120 | - | no | -1.33e-15 | 0.0115 |
| p3-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 0.000748 | - | 3.84e-05 | 2.46e-05 | 120 | - | no | -1.33e-15 | 0.0119 |
| p3-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 0.000873 | - | 1.58e-05 | 0.000208 | 120 | - | no | -1.33e-15 | 0.0152 |
| p4-h4-adapt_algebra_aware[dla_lambda0.1_poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0105 | 0 | 36 | 1582 | no | 2.44e-15 | 7.55e-07 |
| p4-h4-adapt_algebra_aware[dla_lambda0.1_poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 6.87e-09 | 1 | 0.0127 | 0 | 64 | 4095 | yes | 1.33e-15 | 1.15e-07 |
| p4-h4-adapt_algebra_aware[dla_lambda1.0_poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 2.55e-12 | - | - | - | 36 | 1582 | no | 2.44e-15 | 4.62e-11 |
| p4-h4-adapt_algebra_aware[dla_lambda1.0_poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 4.62e-08 | 1 | 0.0137 | 0 | 64 | 4095 | yes | 1.33e-15 | 9.17e-07 |
| p4-h4-adapt_algebra_aware[dla_lambda10.0_poolfermionic]-bfgs-s0 | p_max=40 | **target** | 0.000138 | 1 | 0.000179 | 0 | 36 | 1582 | no | 2.44e-15 | 0.00145 |
| p4-h4-adapt_algebra_aware[dla_lambda10.0_poolqubit]-bfgs-s0 | p_max=80 | **target** | 7.06e-06 | 1 | 0.00347 | 0 | 64 | 4095 | yes | 1.33e-15 | 6.82e-05 |
| p4-h4-adapt_dla_weight[dla_c-0.5_poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0106 | 0 | 36 | 1582 | no | 2.44e-15 | 7.55e-07 |
| p4-h4-adapt_dla_weight[dla_c-0.5_poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 9.86e-10 | 1 | 0.000152 | 0 | 64 | 4095 | yes | 1.33e-15 | 9.06e-09 |
| p4-h4-adapt_dla_weight[dla_c0.5_poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.7e-08 | 1 | 0.0106 | 0 | 36 | 1582 | no | 2.44e-15 | 7.66e-07 |
| p4-h4-adapt_dla_weight[dla_c0.5_poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 2.3e-09 | 1 | 0.000122 | 0 | 64 | 4095 | yes | 1.33e-15 | 2.47e-08 |
| p4-h4-adapt_dla_weight[dla_c1.0_poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 2.26e-11 | - | - | - | 36 | 1582 | no | 2.44e-15 | 2.72e-10 |
| p4-h4-adapt_dla_weight[dla_c1.0_poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 7.91e-10 | 1 | 0.000494 | 0 | 64 | 4095 | yes | 1.33e-15 | 7.9e-09 |
| p4-h4-adapt_sat_feedback[poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0105 | 0 | 36 | 1582 | no | 2.44e-15 | 7.55e-07 |
| p4-h4-adapt_sat_feedback[poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 1.53e-08 | 1 | 0.00024 | 0 | 64 | 4095 | yes | 1.33e-15 | 1.44e-07 |
| p4-h4-adapt_sat_reuse[poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0105 | 0 | 36 | 1582 | no | 2.44e-15 | 7.55e-07 |
| p4-h4-adapt_sat_reuse[poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 1.53e-08 | 1 | 0.00024 | 0 | 64 | 4095 | yes | 1.33e-15 | 1.44e-07 |
| p4-h4-adapt_symfilter[poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0105 | - | 36 | 630 | yes | 2.44e-15 | 7.55e-07 |
| p4-h4-adapt_vqe[poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0105 | - | 36 | 630 | yes | 2.44e-15 | 7.55e-07 |
| p4-h4-adapt_vqe[poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 1.53e-08 | 1 | 0.00024 | - | 64 | 2016 | no | 1.33e-15 | 1.44e-07 |
| p4-h4-algebraic_prune[poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0105 | 0 | 36 | 1582 | no | 2.44e-15 | 7.55e-07 |
| p4-h4-algebraic_prune[poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 2.84e-08 | 1 | 0.00206 | 0 | 64 | 4095 | yes | 1.33e-15 | 2.75e-07 |
| p4-h4-pruned_adapt[poolfermionic]-bfgs-s0 | error < 1e-06 | **target** | 4.61e-08 | 1 | 0.0105 | 0 | 36 | 1582 | no | 2.44e-15 | 7.55e-07 |
| p4-h4-pruned_adapt[poolqubit]-bfgs-s0 | error < 1e-06 | **target** | 2.84e-08 | 1 | 0.00206 | 0 | 64 | 4095 | yes | 1.33e-15 | 2.75e-07 |
| p4-maxcut6-adapt_algebra_aware[dla_lambda-1.0_poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_algebra_aware[dla_lambda0.1_poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 4.57e-12 | 1.14e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_algebra_aware[dla_lambda1.0_poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 4.57e-12 | 1.14e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_algebra_aware[dla_lambda10.0_poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 4.57e-12 | 1.14e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_dla_weight[dla_c-0.5_poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 4.57e-12 | 1.14e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_dla_weight[dla_c0.5_poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_dla_weight[dla_c1.0_poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_qaoa[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_sat_feedback[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_sat_reuse[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-adapt_symfilter[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-algebraic_prune[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-maxcut6-pruned_adapt[poolmulti_qubit]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000242 | 1 | 1.5e-11 | 2.75e-11 | 64 | 4095 | yes | -8.88e-16 | 0.103 |
| p4-ring6-adapt_algebra_aware[dla_lambda0.1_poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.46e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 8.79e-13 |
| p4-ring6-adapt_algebra_aware[dla_lambda1.0_poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.46e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 8.79e-13 |
| p4-ring6-adapt_algebra_aware[dla_lambda10.0_poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 8.88e-15 | - | - | - | 32 | 66 | no | 4.44e-15 | 3.18e-13 |
| p4-ring6-adapt_dla_weight[dla_c-0.5_poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.46e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 8.79e-13 |
| p4-ring6-adapt_dla_weight[dla_c0.5_poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.46e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 8.79e-13 |
| p4-ring6-adapt_dla_weight[dla_c1.0_poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 8.19e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 2.94e-12 |
| p4-ring6-adapt_qaoa[poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.46e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 8.79e-13 |
| p4-ring6-adapt_sat_reuse[poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 5.33e-15 | - | - | - | 32 | 66 | no | 4.44e-15 | 1.87e-13 |
| p4-ring6-adapt_symfilter[poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.46e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 8.79e-13 |
| p4-ring6-algebraic_prune[poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.46e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 8.79e-13 |
| p4-ring6-pruned_adapt[poolx_single]-bfgs-s0 | max|g| < 0.001 | **target** | 2.23e-14 | - | - | - | 32 | 66 | no | 4.44e-15 | 7.97e-13 |
| p4-tsp4f-adapt_algebra_aware[dla_lambda-1.0_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_algebra_aware[dla_lambda-1.0_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.000722 | 1 | 0.16 | 3.64e-05 | 6 | 36 | yes | 0 | 0.0136 |
| p4-tsp4f-adapt_algebra_aware[dla_lambda0.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_algebra_aware[dla_lambda0.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_algebra_aware[dla_lambda1.0_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_algebra_aware[dla_lambda1.0_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_algebra_aware[dla_lambda10.0_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_algebra_aware[dla_lambda10.0_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_dla_weight[dla_c-0.5_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_dla_weight[dla_c-0.5_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_dla_weight[dla_c0.5_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_dla_weight[dla_c0.5_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_dla_weight[dla_c1.0_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_dla_weight[dla_c1.0_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_sat_feedback[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_sat_feedback[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_sat_reuse[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-adapt_sat_reuse[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-adapt_symfilter[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-algebraic_prune[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-algebraic_prune[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp4f-pruned_adapt[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.45e-13 | - | - | - | 3 | 9 | yes | 4.44e-16 | 1.51e-12 |
| p4-tsp4f-pruned_adapt[poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.0011 | 1 | 0.000137 | 0.0014 | 6 | 36 | yes | 0 | 0.0191 |
| p4-tsp5f-adapt_algebra_aware[dla_lambda-1.0_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-adapt_algebra_aware[dla_lambda0.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-adapt_algebra_aware[dla_lambda1.0_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-adapt_algebra_aware[dla_lambda10.0_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-adapt_dla_weight[dla_c-0.5_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-adapt_dla_weight[dla_c0.5_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 6.55e-11 | - | - | - | 12 | 79 | no | 0 | 1.09e-10 |
| p4-tsp5f-adapt_dla_weight[dla_c1.0_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 6.55e-11 | - | - | - | 12 | 79 | no | 0 | 1.09e-10 |
| p4-tsp5f-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-adapt_sat_feedback[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-adapt_sat_reuse[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-adapt_symfilter[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-algebraic_prune[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p4-tsp5f-pruned_adapt[poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.82e-07 | 0.602 | 0.00233 | 0.00952 | 12 | 79 | no | 0 | 5.19e-07 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.63e-14 | - | - | - | 3 | 9 | yes | 0 | 8.79e-14 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000279 | 1 | 0.000209 | 0.000347 | 6 | 36 | yes | 0 | 0.00919 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.63e-14 | - | - | - | 3 | 9 | yes | 0 | 8.79e-14 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000279 | 1 | 0.000209 | 0.000347 | 6 | 36 | yes | 0 | 0.00919 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.63e-14 | - | - | - | 3 | 9 | yes | 0 | 8.79e-14 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 5.42e-09 | 1 | 0.00123 | 0.0396 | 6 | 36 | yes | 0 | 9.36e-08 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 7.64e-12 | - | - | - | 3 | 9 | yes | 0 | 4.24e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 7.15e-13 | - | - | - | 3 | 9 | yes | 0 | 2.45e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 3.06e-14 | - | - | - | 3 | 9 | yes | 0 | 8.44e-14 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 2.23e-10 | 1 | 0.0609 | 0.000126 | 6 | 36 | yes | 0 | 1.05e-09 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 1.27e-10 | 1 | 0.0255 | 0.061 | 6 | 36 | yes | 0 | 2.05e-09 |
| p5_eps-tsp_cities4_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.26e-08 | 1 | 0.00123 | 0.0167 | 6 | 36 | yes | 0 | 2.8e-07 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.46e-11 | - | - | - | 3 | 9 | yes | 0 | 6.2e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 4.11e-10 | 1 | 0.0898 | 0.175 | 6 | 36 | yes | 4.44e-16 | 1.46e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.46e-11 | - | - | - | 3 | 9 | yes | 0 | 6.2e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.11e-10 | 1 | 0.0898 | 0.175 | 6 | 36 | yes | 4.44e-16 | 1.46e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.44e-09 | 1 | 0.0337 | 0.488 | 3 | 9 | yes | 0 | 6.47e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 2.98e-12 | - | - | - | 3 | 9 | yes | 0 | 1.42e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.5e-11 | - | - | - | 3 | 9 | yes | 0 | 7.34e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 7.04e-11 | - | - | - | 6 | 36 | yes | 4.44e-16 | 3.25e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 3.76e-10 | 1 | 0.0311 | 0.309 | 6 | 36 | yes | 4.44e-16 | 1.49e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.98e-10 | 1 | 0.00191 | 0.0871 | 6 | 36 | yes | 4.44e-16 | 8.97e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 2.13e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 1.51e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 4.18e-10 | 1 | 0.000696 | 0.384 | 6 | 36 | yes | -4.44e-16 | 3.3e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 2.13e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 1.51e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 4.18e-10 | 1 | 0.000696 | 0.383 | 6 | 36 | yes | -4.44e-16 | 3.3e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 2.13e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 1.51e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.18e-10 | 1 | 0.000696 | 0.384 | 6 | 36 | yes | -4.44e-16 | 3.3e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 2.48e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 1.44e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.63e-10 | 1 | 0.0925 | 0.735 | 3 | 9 | yes | -4.44e-16 | 2e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 2.61e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 1.55e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 7.29e-12 | - | - | - | 6 | 36 | yes | -4.44e-16 | 7.29e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 8.37e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 9.07e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 5.77e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 5.96e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 4.18e-14 | - | - | - | 3 | 9 | yes | 0 | 3.42e-14 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 3.81e-05 | 1 | 0.0026 | 0.0552 | 6 | 36 | yes | -4.44e-16 | 9.12e-05 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 4.18e-14 | - | - | - | 3 | 9 | yes | 0 | 3.42e-14 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 3.81e-05 | 1 | 0.0026 | 0.0552 | 6 | 36 | yes | -4.44e-16 | 9.12e-05 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.18e-14 | - | - | - | 3 | 9 | yes | 0 | 3.42e-14 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.12e-10 | 1 | 0.0809 | 0.00817 | 6 | 36 | yes | -4.44e-16 | 3e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 2.86e-12 | - | - | - | 3 | 9 | yes | 0 | 7.79e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 2.45e-11 | - | - | - | 3 | 9 | yes | 0 | 2.08e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 6e-11 | - | - | - | 3 | 9 | yes | 0 | 1.37e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 7.76e-12 | - | - | - | 6 | 36 | yes | -4.44e-16 | 1.18e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 1.36e-10 | 1 | 0.114 | 0.00211 | 6 | 36 | yes | -4.44e-16 | 3.17e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 4.35e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 7.86e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.43e-11 | - | - | - | 3 | 9 | yes | 0 | 6.36e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 7.58e-11 | - | - | - | 6 | 36 | yes | 0 | 1.3e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.43e-11 | - | - | - | 3 | 9 | yes | 0 | 6.36e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 6.52e-09 | 1 | 0.00901 | 0.0964 | 6 | 36 | yes | 0 | 2.5e-08 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.43e-11 | - | - | - | 3 | 9 | yes | 0 | 6.36e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 7.58e-11 | - | - | - | 6 | 36 | yes | 0 | 1.3e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.78e-13 | - | - | - | 3 | 9 | yes | 0 | 3.77e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.49e-11 | - | - | - | 3 | 9 | yes | 0 | 1.85e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.43e-11 | - | - | - | 3 | 9 | yes | 0 | 6.36e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 2.13e-11 | - | - | - | 6 | 36 | yes | 0 | 8.22e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 2.78e-10 | 1 | 0.00991 | 0.0403 | 6 | 36 | yes | 0 | 2.43e-09 |
| p5_eps-tsp_cities4_encodingfeasible_seed1094-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.59e-09 | 1 | 0.00304 | 0.0457 | 6 | 36 | yes | 0 | 1.95e-08 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.4e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 2.27e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 4.43e-05 | 1 | 5.88e-06 | 0.00521 | 6 | 36 | yes | -8.88e-16 | 0.000119 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.4e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 2.27e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.42e-05 | 1 | 1.21e-06 | 0.00479 | 6 | 36 | yes | -8.88e-16 | 0.00012 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 4.44e-12 | - | - | - | 3 | 9 | yes | -4.44e-16 | 6.38e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 4.15e-11 | - | - | - | 3 | 9 | yes | -4.44e-16 | 2.8e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.01e-10 | 1 | 0.406 | 0.374 | 3 | 9 | yes | -4.44e-16 | 3.78e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 1.47e-10 | 1 | 0.0395 | 0.0915 | 6 | 36 | yes | -8.88e-16 | 8.23e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 5.92e-10 | 1 | 0.0292 | 0.205 | 6 | 36 | yes | -8.88e-16 | 7.69e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 3.27e-11 | - | - | - | 6 | 36 | yes | -8.88e-16 | 3.46e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.07e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 2.79e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.29e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 8.41e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.07e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 2.79e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.29e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 8.41e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 3.07e-13 | - | - | - | 3 | 9 | yes | -4.44e-16 | 2.79e-13 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 5.29e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 8.41e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 8.15e-12 | - | - | - | 3 | 9 | yes | -4.44e-16 | 7.09e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.94e-12 | - | - | - | 3 | 9 | yes | -4.44e-16 | 1.37e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.66e-12 | - | - | - | 3 | 9 | yes | -4.44e-16 | 2.1e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 4e-10 | 1 | 0.0351 | 0.118 | 6 | 36 | yes | -4.44e-16 | 3.43e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 8.98e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 8.86e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1096-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 4.34e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 4.95e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 2.61e-10 | 1 | 0.24 | 0.257 | 3 | 9 | yes | 0 | 3.01e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 0.0015 | 1 | 3.79e-07 | 1.18e-05 | 6 | 36 | yes | 0 | 0.000171 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 2.29e-10 | 1 | 0.41 | 0.191 | 3 | 9 | yes | 0 | 2.75e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 2.06e-09 | 1 | 0.142 | 0.497 | 3 | 9 | yes | 0 | 2.28e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.9e-09 | 1 | 0.0371 | 0.82 | 3 | 9 | yes | 0 | 2.06e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00154 | 1 | 4.34e-07 | 0.00024 | 6 | 36 | yes | 0 | 0.000176 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 1.75e-09 | 1 | 0.0637 | 0.0592 | 6 | 36 | yes | 0 | 1.91e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 0.00153 | 1 | 1.38e-07 | 0.000124 | 6 | 36 | yes | 0 | 0.000174 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 6.59e-12 | - | - | - | 3 | 9 | yes | -4.44e-16 | 5.48e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 4e-10 | 1 | 0.0139 | 0.0371 | 6 | 36 | yes | -4.44e-16 | 2.95e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 6.59e-12 | - | - | - | 3 | 9 | yes | -4.44e-16 | 5.48e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 4e-10 | 1 | 0.0139 | 0.0371 | 6 | 36 | yes | -4.44e-16 | 2.95e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 6.59e-12 | - | - | - | 3 | 9 | yes | -4.44e-16 | 5.48e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 4e-10 | 1 | 0.0139 | 0.0371 | 6 | 36 | yes | -4.44e-16 | 2.95e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.29e-11 | - | - | - | 3 | 9 | yes | -4.44e-16 | 9.31e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 3.79e-11 | - | - | - | 3 | 9 | yes | -4.44e-16 | 2.81e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.21e-10 | 1 | 0.307 | 0.211 | 3 | 9 | yes | -4.44e-16 | 8.23e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 9.99e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 6.17e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 6.37e-12 | - | - | - | 6 | 36 | yes | -4.44e-16 | 3.29e-12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1098-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.62e-10 | 1 | 0.0543 | 0.129 | 6 | 36 | yes | -4.44e-16 | 1.11e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.28e-09 | 1 | 0.246 | 0.623 | 3 | 9 | yes | 0 | 5.2e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.28e-09 | 1 | 0.246 | 0.623 | 3 | 9 | yes | 0 | 5.2e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 8.84e-06 | 1 | 0.0145 | 0.0918 | 6 | 36 | yes | -4.44e-16 | 6.64e-06 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 7.79e-10 | 1 | 0.0153 | 0.966 | 3 | 9 | yes | 0 | 3.16e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 8.6e-10 | 1 | 0.0117 | 0.213 | 6 | 36 | yes | -4.44e-16 | 4.56e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 8.11e-10 | 1 | 0.00204 | 0.987 | 3 | 9 | yes | 0 | 3.29e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 3.38e-10 | 1 | 0.118 | 0.413 | 3 | 9 | yes | 0 | 2.07e-10 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 2.69e-11 | - | - | - | 3 | 9 | yes | 0 | 1.73e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 3.32e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 1.65e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 6.92e-11 | - | - | - | 6 | 36 | yes | -4.44e-16 | 3.25e-11 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 9.94e-10 | 1 | 0.0255 | 0.175 | 6 | 36 | yes | -4.44e-16 | 5.85e-10 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.97e-08 | 0.543 | 0.00266 | 0.0258 | 12 | 79 | no | -8.88e-16 | 2.3e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.98e-05 | 1 | 1.71e-05 | 0.00103 | 24 | 576 | yes | -4.44e-16 | 0.000121 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.74e-05 | 0.517 | 0.00303 | 0.0654 | 12 | 79 | no | -8.88e-16 | 0.000134 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.97e-05 | 1 | 1.72e-05 | 0.00104 | 24 | 576 | yes | -4.44e-16 | 0.000121 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 2.36e-09 | 0.552 | 0.00108 | 0.0396 | 12 | 79 | no | -8.88e-16 | 4.3e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.55e-06 | 1 | 2.34e-06 | 3.1e-05 | 24 | 576 | yes | -4.44e-16 | 5.96e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 4.4e-08 | 0.5 | 8.32e-05 | 0.0023 | 12 | 79 | no | -8.88e-16 | 2.16e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.67e-08 | 0.655 | 0.000412 | 0.00536 | 12 | 79 | no | -8.88e-16 | 7.08e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.48e-08 | 0.521 | 0.000268 | 0.0414 | 12 | 79 | no | -8.88e-16 | 6.91e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 9.11e-07 | 1 | 3.59e-06 | 7.72e-05 | 24 | 576 | yes | -4.44e-16 | 4.65e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 2.96e-07 | 1 | 7e-06 | 0.00021 | 24 | 576 | yes | -4.44e-16 | 1.73e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 2.75e-07 | 1 | 1.9e-06 | 0.00104 | 24 | 576 | yes | -4.44e-16 | 9.58e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.52e-07 | 0.562 | 0.0139 | 0.056 | 12 | 79 | no | 4.44e-16 | 9.34e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.52e-07 | 0.562 | 0.0139 | 0.056 | 12 | 79 | no | 4.44e-16 | 9.34e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 3.09e-06 | 1 | 0.00165 | 0.00563 | 24 | 576 | yes | -1.33e-15 | 2.05e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.33e-08 | 0.61 | 0.000261 | 0.0111 | 12 | 79 | no | 4.44e-16 | 2.21e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 2.73e-07 | 1 | 8.33e-06 | 0.0113 | 24 | 576 | yes | -1.33e-15 | 1.2e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.23e-08 | 0.506 | 0.000168 | 0.0717 | 12 | 79 | no | 4.44e-16 | 7.64e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.1e-07 | 0.668 | 9.43e-05 | 0.0245 | 12 | 79 | no | 4.44e-16 | 7.2e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 3.66e-08 | 0.87 | 0.000133 | 0.0217 | 12 | 79 | no | 4.44e-16 | 2.99e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 4.97e-08 | 1 | 6.88e-05 | 0.0114 | 24 | 576 | yes | -1.33e-15 | 9.7e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 7.54e-08 | 1 | 8.48e-06 | 0.00127 | 24 | 576 | yes | -1.33e-15 | 4.41e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 7.01e-08 | 1 | 1.37e-05 | 0.0016 | 24 | 576 | yes | -1.33e-15 | 2.67e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 9.54e-07 | 0.699 | 0.00252 | 0.0167 | 12 | 79 | no | 4.44e-16 | 2.11e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 1.47e-07 | 1 | 0.00543 | 0.00389 | 24 | 576 | yes | 8.88e-16 | 4.51e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 9.54e-07 | 0.699 | 0.00252 | 0.0167 | 12 | 79 | no | 4.44e-16 | 2.11e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 1.3e-06 | 1 | 0.000752 | 0.00119 | 24 | 576 | yes | 8.88e-16 | 5.17e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 6.26e-09 | 0.823 | 0.000124 | 0.00665 | 12 | 79 | no | 4.44e-16 | 8.58e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 3.95e-08 | 1 | 3.9e-05 | 0.00776 | 24 | 576 | yes | 8.88e-16 | 8.31e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 7.59e-09 | 0.525 | 0.000404 | 0.00997 | 12 | 79 | no | 4.44e-16 | 1.46e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 4.32e-11 | - | - | - | 12 | 79 | no | 4.44e-16 | 9.12e-11 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 3.22e-11 | - | - | - | 12 | 79 | no | 4.44e-16 | 4.36e-11 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 5.45e-08 | 1 | 1.87e-05 | 0.00278 | 24 | 576 | yes | 8.88e-16 | 3.04e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 2.82e-08 | 1 | 5.78e-05 | 0.00743 | 24 | 576 | yes | 8.88e-16 | 6.41e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.68e-07 | 1 | 5.3e-06 | 0.000557 | 24 | 576 | yes | 8.88e-16 | 2.95e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 8.07e-06 | 0.53 | 0.0157 | 0.0226 | 12 | 79 | no | 4.44e-16 | 1.31e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000345 | 1 | 0.000203 | 0.000391 | 24 | 576 | yes | 1.33e-15 | 0.00042 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.94e-07 | 0.513 | 3.44e-05 | 0.0283 | 12 | 79 | no | 4.44e-16 | 1.69e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.99e-05 | 1 | 1.42e-07 | 1e-05 | 24 | 576 | yes | 1.33e-15 | 2.85e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 3.6e-09 | 0.51 | 0.000751 | 0.00488 | 12 | 79 | no | 4.44e-16 | 3e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 2.48e-07 | 0.64 | 3.63e-05 | 0.00805 | 12 | 79 | no | 4.44e-16 | 5.52e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 3.25e-07 | 0.66 | 6.15e-06 | 0.0027 | 12 | 79 | no | 4.44e-16 | 2.96e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 2.34e-06 | 1 | 1.97e-06 | 0.00027 | 24 | 576 | yes | 1.33e-15 | 3.29e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 1.88e-06 | 1 | 2.96e-06 | 2.12e-05 | 24 | 576 | yes | 1.33e-15 | 2.44e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.09e-05 | 1 | 4.92e-07 | 0.000136 | 24 | 576 | yes | 1.33e-15 | 1.96e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.91e-08 | 0.555 | 0.00238 | 0.0147 | 12 | 79 | no | 4.44e-16 | 2.4e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.39e-05 | 1 | 1.86e-05 | 1.69e-05 | 24 | 576 | yes | -8.88e-16 | 0.00696 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.91e-08 | 0.555 | 0.00238 | 0.0147 | 12 | 79 | no | 4.44e-16 | 2.4e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 9.87e-05 | 1 | 2.06e-05 | 8.22e-05 | 24 | 576 | yes | -8.88e-16 | 0.00707 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.66e-09 | 0.524 | 0.000222 | 0.0206 | 12 | 79 | no | 4.44e-16 | 6.8e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.71e-08 | 1 | 1.28e-05 | 0.00101 | 24 | 576 | yes | -8.88e-16 | 2.34e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.56e-10 | 0.631 | 0.00843 | 0.00358 | 12 | 79 | no | 4.44e-16 | 1.61e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.09e-11 | - | - | - | 12 | 79 | no | 4.44e-16 | 9.42e-11 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 4.07e-09 | 0.604 | 0.000376 | 0.00204 | 12 | 79 | no | 4.44e-16 | 1.18e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 1.42e-08 | 1 | 6.53e-05 | 0.000588 | 24 | 576 | yes | -8.88e-16 | 1.42e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 1.83e-08 | 1 | 5.99e-05 | 0.00186 | 24 | 576 | yes | -8.88e-16 | 6.52e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1094-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 2.99e-08 | 1 | 1.11e-05 | 0.00163 | 24 | 576 | yes | -8.88e-16 | 9.76e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 2.03e-10 | 0.544 | 0.0248 | 0.0176 | 12 | 79 | no | 0 | 1.75e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000246 | 1 | 4.41e-05 | 0.000553 | 24 | 576 | yes | 0 | 0.0114 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 3.31e-07 | 0.862 | 0.000426 | 0.00353 | 12 | 79 | no | 0 | 1.78e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000248 | 1 | 2.4e-05 | 0.00031 | 24 | 576 | yes | 0 | 0.0114 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.48e-10 | 0.524 | 0.00414 | 0.0257 | 12 | 79 | no | 0 | 1.65e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 5.25e-07 | 1 | 1.83e-06 | 0.000694 | 24 | 576 | yes | 0 | 5.6e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.4e-10 | 0.516 | 0.00885 | 0.00628 | 12 | 79 | no | 0 | 4.67e-10 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.18e-08 | 0.614 | 0.000155 | 0.0048 | 12 | 79 | no | 0 | 1.82e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 4.65e-09 | 0.657 | 0.000295 | 0.00207 | 12 | 79 | no | 0 | 1.97e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 1.5e-08 | 1 | 6.7e-05 | 0.000666 | 24 | 576 | yes | 0 | 2.12e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 1.09e-08 | 1 | 0.000122 | 0.00156 | 24 | 576 | yes | 0 | 3.56e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1095-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.35e-08 | 1 | 7.57e-05 | 0.0021 | 24 | 576 | yes | 0 | 2.1e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 4.75e-11 | - | - | - | 12 | 79 | no | 4.44e-16 | 8.05e-11 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 6.36e-06 | 1 | 0.00236 | 0.000968 | 24 | 576 | yes | -1.33e-15 | 1.72e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 4.75e-11 | - | - | - | 12 | 79 | no | 4.44e-16 | 8.05e-11 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 2.77e-06 | 1 | 0.000618 | 0.00126 | 24 | 576 | yes | -1.33e-15 | 8.7e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.75e-11 | - | - | - | 12 | 79 | no | 4.44e-16 | 8.05e-11 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.39e-07 | 1 | 5.18e-06 | 0.000729 | 24 | 576 | yes | -1.33e-15 | 1.57e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 5.01e-09 | 0.531 | 0.000804 | 0.0327 | 12 | 79 | no | 4.44e-16 | 3.36e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 4.11e-08 | 0.788 | 0.000131 | 0.00211 | 12 | 79 | no | 4.44e-16 | 7.93e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 2.04e-08 | 0.667 | 0.000171 | 0.0126 | 12 | 79 | no | 4.44e-16 | 2.69e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 4.71e-08 | 1 | 1.97e-05 | 0.000838 | 24 | 576 | yes | -1.33e-15 | 2.28e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 2.18e-07 | 1 | 7.91e-06 | 0.00202 | 24 | 576 | yes | -1.33e-15 | 5.83e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1096-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 7.7e-08 | 1 | 3.79e-05 | 0.00822 | 24 | 576 | yes | -1.33e-15 | 1.92e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 7.97e-06 | 0.509 | 0.00676 | 0.00589 | 12 | 79 | no | -4.44e-16 | 7.08e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.00709 | 1 | 1.22e-05 | 0.00027 | 24 | 576 | yes | 8.88e-16 | 0.00995 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.21e-09 | 0.553 | 0.00141 | 0.0976 | 12 | 79 | no | -4.44e-16 | 6.13e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 3.17e-06 | 1 | 5.47e-07 | 0.000286 | 24 | 576 | yes | 8.88e-16 | 3.46e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.85e-07 | 0.508 | 2.27e-05 | 0.0109 | 12 | 79 | no | -4.44e-16 | 1.52e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.85e-08 | 0.892 | 7.17e-05 | 0.00888 | 12 | 79 | no | -4.44e-16 | 1.14e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 8.77e-08 | 0.569 | 6.84e-05 | 0.00324 | 12 | 79 | no | -4.44e-16 | 8.73e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 1.75e-06 | 1 | 1.91e-06 | 0.000593 | 24 | 576 | yes | 8.88e-16 | 1.44e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 4.79e-07 | 1 | 8.46e-06 | 0.000395 | 24 | 576 | yes | 8.88e-16 | 4.29e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 1.12e-06 | 1 | 4.97e-06 | 0.000223 | 24 | 576 | yes | 8.88e-16 | 1.22e-06 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 5.52e-10 | 0.556 | 0.0269 | 0.0172 | 12 | 79 | no | 1.78e-15 | 8.14e-10 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.83e-05 | 1 | 0.000386 | 0.00201 | 24 | 576 | yes | -4.44e-16 | 0.000179 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 5.52e-10 | 0.556 | 0.0269 | 0.0172 | 12 | 79 | no | 1.78e-15 | 8.14e-10 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 5.83e-05 | 1 | 0.000386 | 0.00201 | 24 | 576 | yes | -4.44e-16 | 0.000179 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 4.28e-10 | 0.516 | 0.00431 | 0.0298 | 12 | 79 | no | 1.78e-15 | 6.45e-10 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 2.04e-07 | 1 | 9.4e-06 | 0.00884 | 24 | 576 | yes | -4.44e-16 | 3.64e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 2.48e-10 | 0.514 | 0.0255 | 0.0258 | 12 | 79 | no | 1.78e-15 | 3.41e-10 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.35e-10 | 0.623 | 0.00816 | 0.0395 | 12 | 79 | no | 1.78e-15 | 2.12e-10 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 3.26e-09 | 0.527 | 0.00111 | 0.0505 | 12 | 79 | no | 1.78e-15 | 7.94e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 3.51e-08 | 1 | 7.13e-05 | 0.00158 | 24 | 576 | yes | -4.44e-16 | 5.03e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 1.11e-07 | 1 | 3.02e-05 | 0.00149 | 24 | 576 | yes | -4.44e-16 | 2.19e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1098-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 4.57e-08 | 1 | 3.99e-05 | 0.0011 | 24 | 576 | yes | -4.44e-16 | 8.51e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 2.06e-08 | 0.538 | 0.00398 | 0.0239 | 12 | 79 | no | -1.33e-15 | 5.59e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 1.1e-05 | 1 | 0.000535 | 0.00235 | 24 | 576 | yes | -3.55e-15 | 3.82e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 2.06e-08 | 0.538 | 0.00398 | 0.0239 | 12 | 79 | no | -1.33e-15 | 5.59e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 1.35e-05 | 1 | 0.000221 | 0.000778 | 24 | 576 | yes | -3.55e-15 | 3.12e-05 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.46e-08 | 0.541 | 7.21e-05 | 0.0319 | 12 | 79 | no | -1.33e-15 | 4.13e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | max|g| < 1e-05 | **target** | 1.44e-07 | 1 | 1.77e-06 | 0.00154 | 24 | 576 | yes | -3.55e-15 | 5.62e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 1.01e-09 | 0.501 | 0.00135 | 0.0156 | 12 | 79 | no | -1.33e-15 | 2.39e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 4.45e-09 | 0.661 | 0.000314 | 0.0173 | 12 | 79 | no | -1.33e-15 | 8.67e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 5.91e-10 | 0.525 | 0.000514 | 0.146 | 12 | 79 | no | -1.33e-15 | 2.94e-09 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 2.08e-07 | 1 | 2.7e-06 | 8.48e-05 | 24 | 576 | yes | -3.55e-15 | 5.68e-07 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 2.32e-08 | 1 | 3.85e-05 | 0.00099 | 24 | 576 | yes | -3.55e-15 | 5.65e-08 |
| p5_eps-tsp_cities5_encodingfeasible_seed1099-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 3.96e-08 | 1 | 3.47e-05 | 0.00228 | 24 | 576 | yes | -3.55e-15 | 1.2e-07 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000218 | 1 | 6.7e-06 | 1.77e-05 | 60 | 3600 | yes | -4.44e-16 | 0.000553 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00181 | - | 1.41e-05 | 2.05e-05 | 120 | - | no | -1.78e-15 | 0.0054 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000211 | 1 | 1.14e-05 | 0.000631 | 60 | 3600 | yes | -4.44e-16 | 0.000725 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00153 | - | 2.48e-06 | 2.94e-05 | 120 | - | no | -1.78e-15 | 0.00459 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | p_max=60 | **target** | 7.54e-06 | 1 | 4.91e-06 | 1.26e-05 | 60 | 3600 | yes | -4.44e-16 | 4.87e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00181 | - | 1.41e-05 | 2.05e-05 | 120 | - | no | -1.78e-15 | 0.0054 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 3.45e-06 | 1 | 0.000606 | 0.000566 | 60 | 3600 | yes | -4.44e-16 | 3.79e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 5.77e-06 | 1 | 0.000127 | 3.04e-05 | 60 | 3600 | yes | -4.44e-16 | 4.96e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 6.29e-06 | 1 | 0.000409 | 0.000456 | 60 | 3600 | yes | -4.44e-16 | 5.76e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00591 | - | 3.06e-05 | 0.000156 | 120 | - | no | -1.78e-15 | 0.0191 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 0.00306 | - | 2.86e-05 | 5.72e-05 | 120 | - | no | -1.78e-15 | 0.00848 |
| p5_eps-tsp_cities6_encodingfeasible_seed1090-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 0.00582 | - | 7.14e-05 | 0.000161 | 120 | - | no | -1.78e-15 | 0.018 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 8.03e-05 | 1 | 4.29e-05 | 0.000137 | 60 | 3600 | yes | 0 | 0.00111 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000463 | - | 2.42e-06 | 6.34e-05 | 120 | - | no | -1.33e-15 | 0.0102 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 7.08e-05 | 1 | 3.75e-05 | 5.16e-05 | 60 | 3600 | yes | 0 | 0.000257 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.000836 | - | 4.11e-06 | 6.47e-05 | 120 | - | no | -1.33e-15 | 0.0104 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | p_max=60 | **target** | 5.89e-06 | 1 | 0.000589 | 0.000504 | 60 | 3600 | yes | 0 | 0.000102 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.000488 | - | 4.91e-06 | 1.63e-05 | 120 | - | no | -1.33e-15 | 0.00976 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 3.37e-05 | 1 | 0.00151 | 0.000599 | 60 | 3600 | yes | 0 | 0.000141 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.08e-05 | 1 | 4.82e-05 | 0.000369 | 60 | 3600 | yes | 0 | 7.38e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 1.36e-05 | 1 | 0.00051 | 0.00323 | 60 | 3600 | yes | 0 | 8.59e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.000958 | - | 1.61e-05 | 9.08e-05 | 120 | - | no | -1.33e-15 | 0.0115 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 0.000748 | - | 3.84e-05 | 2.46e-05 | 120 | - | no | -1.33e-15 | 0.0119 |
| p5_eps-tsp_cities6_encodingfeasible_seed1091-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 0.000873 | - | 1.58e-05 | 0.000208 | 120 | - | no | -1.33e-15 | 0.0152 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 6.87e-05 | 1 | 2.41e-05 | 1.55e-05 | 60 | 3600 | yes | 4.44e-16 | 0.000252 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00394 | - | 9.02e-06 | 2.01e-05 | 120 | - | no | -4.44e-16 | 0.0155 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 1.68e-05 | 1 | 2.78e-05 | 0.000161 | 60 | 3600 | yes | 4.44e-16 | 7.78e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.0026 | - | 7.83e-05 | 6.44e-05 | 120 | - | no | -4.44e-16 | 0.00989 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | p_max=60 | **target** | 2.54e-06 | 1 | 3.73e-05 | 0.000238 | 60 | 3600 | yes | 4.44e-16 | 1.01e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00394 | - | 9.02e-06 | 2.01e-05 | 120 | - | no | -4.44e-16 | 0.0155 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 2.54e-05 | 1 | 2.74e-05 | 0.000277 | 60 | 3600 | yes | 4.44e-16 | 0.000114 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 8.09e-06 | 1 | 0.000636 | 0.00134 | 60 | 3600 | yes | 4.44e-16 | 3.44e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 7.01e-06 | 1 | 0.00145 | 9.1e-05 | 60 | 3600 | yes | 4.44e-16 | 2.89e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00222 | - | 0.000154 | 0.000245 | 120 | - | no | -4.44e-16 | 0.00945 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 0.00253 | - | 0.000116 | 5.47e-05 | 120 | - | no | -4.44e-16 | 0.0103 |
| p5_eps-tsp_cities6_encodingfeasible_seed1092-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 0.00954 | - | 3.18e-05 | 0.000107 | 120 | - | no | -4.44e-16 | 0.0441 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000427 | 1 | 5.13e-06 | 2.76e-05 | 60 | 3600 | yes | -4.44e-16 | 0.000919 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00319 | - | 0.000215 | 1.42e-05 | 120 | - | no | -4.88e-15 | 0.00792 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **target** | 0.000254 | 1 | 1.59e-05 | 6.85e-05 | 60 | 3600 | yes | -4.44e-16 | 0.000768 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00398 | - | 5.93e-05 | 4.95e-05 | 120 | - | no | -4.88e-15 | 0.0217 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-adapt_qaoa[eps1e-05_gamma00.01_poolcity]-bfgs-s0 | p_max=60 | **target** | 2.11e-05 | 1 | 2.66e-05 | 8.62e-05 | 60 | 3600 | yes | -4.44e-16 | 5.73e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-adapt_qaoa[eps1e-05_gamma00.01_poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00319 | - | 0.000215 | 1.42e-05 | 120 | - | no | -4.88e-15 | 0.00792 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s0 | p_max=60 | **target** | 2.1e-05 | 1 | 0.0011 | 7.66e-05 | 60 | 3600 | yes | -4.44e-16 | 8.38e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s1 | p_max=60 | **target** | 1.03e-05 | 1 | 3.97e-05 | 0.000261 | 60 | 3600 | yes | -4.44e-16 | 4.3e-05 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-random_adapt[poolcity]-bfgs-s2 | p_max=60 | **target** | 3.41e-05 | 1 | 0.000131 | 0.000119 | 60 | 3600 | yes | -4.44e-16 | 0.000135 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s0 | p_max=60 | **target** | 0.00864 | - | 3.5e-05 | 5.51e-05 | 120 | - | no | -4.88e-15 | 0.0227 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s1 | p_max=60 | **target** | 0.00459 | - | 4.92e-05 | 0.000137 | 120 | - | no | -4.88e-15 | 0.0135 |
| p5_eps-tsp_cities6_encodingfeasible_seed1093-random_adapt[poolpos]-bfgs-s2 | p_max=60 | **target** | 0.00421 | - | 0.000145 | 8.99e-05 | 120 | - | no | -4.88e-15 | 0.00918 |
| p1-maxcut_n10_seed1090_weightedTrue-random_adapt[poolmulti_qubit]-bfgs-s0 | p_max=40 | **visible** | 0.00287 | - | 2.07e-05 | 2.29e-05 | 1024 | - | no | -2.04e-14 | 0.92 |
| p1-maxcut_n10_seed1091_weightedTrue-random_adapt[poolmulti_qubit]-bfgs-s0 | p_max=40 | **visible** | 0.00118 | - | 0.000191 | 0.000984 | 1024 | - | no | 4.44e-15 | 0.702 |
| p1-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.171 | 1 | 0 | 0.651 | 3 | 9 | yes | 0 | 0.186 |
| p1-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.171 | 1 | 0 | 0.25 | 6 | 36 | yes | 4.44e-16 | 0.186 |
| p1-tsp_cities4_encodingfeasible_seed1091-pruned_adapt[poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.171 | 1 | 0 | 0.651 | 3 | 9 | yes | 0 | 0.186 |
| p1-tsp_cities4_encodingfeasible_seed1091-pruned_adapt[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.171 | 1 | 0 | 0.25 | 6 | 36 | yes | 4.44e-16 | 0.186 |
| p1-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0945 | 1 | 0 | 0.0362 | 24 | 576 | yes | -1.33e-15 | 0.349 |
| p1-tsp_cities5_encodingfeasible_seed1091-pruned_adapt[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0945 | 1 | 0 | 0.0362 | 24 | 576 | yes | -1.33e-15 | 0.349 |
| p3-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.171 | 1 | 0 | 0.651 | 3 | 9 | yes | 0 | 0.186 |
| p3-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.171 | 1 | 0 | 0.25 | 6 | 36 | yes | 4.44e-16 | 0.186 |
| p3-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0945 | 1 | 0 | 0.0362 | 24 | 576 | yes | -1.33e-15 | 0.349 |
| p4-h4-adapt_algebra_aware[dla_lambda-1.0_poolfermionic]-bfgs-s0 | p_max=40 | **visible** | 0.00847 | 1 | 0.0619 | 0 | 36 | 1582 | no | 2.44e-15 | 0.11 |
| p4-h4-adapt_algebra_aware[dla_lambda-1.0_poolqubit]-bfgs-s0 | p_max=80 | **visible** | 0.00574 | 1 | 0.00759 | 0 | 64 | 4095 | yes | 1.33e-15 | 0.0797 |
| p4-h4-adapt_symfilter[poolqubit]-bfgs-s0 | empty pool | **visible** | 0.00804 | 1 | 0.00619 | - | 64 | 2016 | no | 1.33e-15 | 0.167 |
| p4-ring6-adapt_algebra_aware[dla_lambda-1.0_poolx_single]-bfgs-s0 | p_max=18 | **visible** | 0.0208 | 0.125 | 0.015 | 0.0118 | 32 | 66 | no | 4.44e-15 | 3 |
| p4-tsp4f-adapt_symfilter[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.21 | 1 | 0 | 0.25 | 6 | 36 | yes | 0 | 0.252 |
| p4-tsp5f-adapt_algebra_aware[dla_lambda-1.0_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_algebra_aware[dla_lambda0.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_algebra_aware[dla_lambda1.0_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_algebra_aware[dla_lambda10.0_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_dla_weight[dla_c-0.5_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_dla_weight[dla_c0.5_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_dla_weight[dla_c1.0_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_qaoa[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_sat_feedback[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_sat_reuse[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-adapt_symfilter[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-algebraic_prune[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p4-tsp5f-pruned_adapt[poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0607 | 1 | 0 | 0.0363 | 24 | 576 | yes | -8.88e-16 | 0.435 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.171 | 1 | 0 | 0.651 | 3 | 9 | yes | 0 | 0.186 |
| p5_eps-tsp_cities4_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.171 | 1 | 0 | 0.25 | 6 | 36 | yes | 4.44e-16 | 0.186 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.203 | 1 | 0 | 0.547 | 3 | 9 | yes | -4.44e-16 | 0.12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1095-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.203 | 1 | 0 | 0.25 | 6 | 36 | yes | -8.88e-16 | 0.12 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.198 | 1 | 0 | 0.561 | 3 | 9 | yes | 0 | 0.0664 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.198 | 1 | 0 | 0.25 | 6 | 36 | yes | 0 | 0.0664 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-adapt_qaoa[eps0.001_gamma00.1_poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.198 | 1 | 0 | 0.561 | 3 | 9 | yes | 0 | 0.0664 |
| p5_eps-tsp_cities4_encodingfeasible_seed1097-adapt_qaoa[eps0.001_gamma00.1_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.198 | 1 | 0 | 0.25 | 6 | 36 | yes | 0 | 0.0664 |
| p5_eps-tsp_cities4_encodingfeasible_seed1099-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.167 | 1 | 0 | 0.25 | 6 | 36 | yes | -4.44e-16 | 0.201 |
| p5_eps-tsp_cities5_encodingfeasible_seed1091-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0945 | 1 | 0 | 0.0362 | 24 | 576 | yes | -1.33e-15 | 0.349 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0973 | 0.5 | 0 | 0.127 | 12 | 79 | no | 4.44e-16 | 0.274 |
| p5_eps-tsp_cities5_encodingfeasible_seed1093-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.0973 | 1 | 0 | 0.0444 | 24 | 576 | yes | 1.33e-15 | 0.274 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-adapt_qaoa[eps0.001_gamma00.01_poolcity]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.078 | 0.5 | 0 | 0.143 | 12 | 79 | no | -4.44e-16 | 0.267 |
| p5_eps-tsp_cities5_encodingfeasible_seed1097-adapt_qaoa[eps0.001_gamma00.01_poolpos]-bfgs-s0 | max|g| < 0.001 | **visible** | 0.078 | 1 | 0 | 0.0356 | 24 | 576 | yes | 8.88e-16 | 0.267 |

Skipped: no pool (43), d = 4096 > 1024 (3)

## B. Pool floors (before any run)

| problem | pool | block (exact / float) | algebra on block | full | floor - E0 | ground state in block |
|---|---|---|---|---|---|---|
| h2 | fermionic | 4 / 4 | 6 | yes | 0 | yes |
| h2 | qubit | 4 / 4 | 6 | no | 0 | yes |
| h4 | fermionic | 36 / 36 | 630 | yes | 2.44e-15 | yes |
| h4 | fermionic | 64 / 36 | 1582 | no | 2.44e-15 | yes |
| h4 | qubit | 64 / 64 | 2016 | no | 1.33e-15 | yes |
| h4 | qubit | 64 / 64 | 4095 | yes | 1.33e-15 | yes |
| lih | fermionic | 25 / 25 | 300 | yes | 3.11e-15 | yes |
| lih | qubit | 256 / 256 | >= None (skipped: bound 65536 > 16000) | no | 2.22e-15 | yes |
| maxcut10w-3regular-s1090 | multi_qubit | - / 1024 | >= None (skipped: d > 256) | no | -2.04e-14 | yes |
| maxcut10w-3regular-s1091 | multi_qubit | - / 1024 | >= None (skipped: d > 256) | no | 4.44e-15 | yes |
| maxcut6 | multi_qubit | 64 / 64 | 4095 | yes | -8.88e-16 | yes |
| maxcut6 | x_plus | 32 / 32 | 1023 | yes | 0 | yes |
| maxcut6 | x_single | 32 / 32 | 1023 | yes | 0 | yes |
| maxcut6w-3regular-s1090 | multi_qubit | 64 / 64 | 4095 | yes | -4.88e-15 | yes |
| maxcut6w-3regular-s1091 | multi_qubit | 64 / 64 | 4095 | yes | -2.22e-15 | yes |
| maxcut8w-3regular-s1090 | multi_qubit | 256 / 256 | >= None (skipped: bound 65536 > 16000) | no | -1.78e-15 | yes |
| maxcut8w-3regular-s1091 | multi_qubit | 256 / 256 | >= None (skipped: bound 65536 > 16000) | no | -1.42e-14 | yes |
| ring6 | x_plus | 32 / 32 | 66 | no | 4.44e-15 | yes |
| ring6 | x_plus | 32 / 32 | 66 | no | 4.44e-15 | yes |
| ring6 | x_single | 32 / 32 | 66 | no | 4.44e-15 | yes |
| ring6 | x_single | 32 / 32 | 66 | no | 4.44e-15 | yes |
| ring8 | x_plus | 128 / 128 | >= None (skipped: bound 16384 > 16000) | no | -1.07e-14 | yes |
| ring8 | x_plus | 128 / 128 | >= None (skipped: bound 16384 > 16000) | no | -1.07e-14 | yes |
| ring8 | x_single | 128 / 128 | >= None (skipped: bound 16384 > 16000) | no | -7.11e-15 | yes |
| ring8 | x_single | 128 / 128 | >= None (skipped: bound 16384 > 16000) | no | -7.11e-15 | yes |
| tsp4f | city | 3 / 3 | 9 | yes | 4.44e-16 | yes |
| tsp4f | pos | 6 / 6 | 36 | yes | 0 | yes |
| tsp4f-s1090 | G_all | 6 / 6 | 36 | yes | -1.33e-15 | yes |
| tsp4f-s1090 | adj | 6 / 6 | 36 | yes | 0 | yes |
| tsp4f-s1090 | city | 3 / 3 | 9 | yes | 0 | yes |
| tsp4f-s1090 | pos | 6 / 6 | 36 | yes | 0 | yes |
| tsp4f-s1091 | G_all | 6 / 6 | 36 | yes | -1.78e-15 | yes |
| tsp4f-s1091 | adj | 6 / 6 | 36 | yes | 4.44e-16 | yes |
| tsp4f-s1091 | city | 3 / 3 | 9 | yes | 0 | yes |
| tsp4f-s1091 | pos | 6 / 6 | 36 | yes | 4.44e-16 | yes |
| tsp4f-s1092 | G_all | 6 / 6 | 36 | yes | -1.33e-15 | yes |
| tsp4f-s1092 | adj | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1092 | city | 3 / 3 | 9 | yes | -4.44e-16 | yes |
| tsp4f-s1092 | pos | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1093 | G_all | 6 / 6 | 36 | yes | -2.22e-15 | yes |
| tsp4f-s1093 | adj | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1093 | city | 3 / 3 | 9 | yes | 0 | yes |
| tsp4f-s1093 | pos | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1094 | G_all | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1094 | adj | 6 / 6 | 36 | yes | 0 | yes |
| tsp4f-s1094 | city | 3 / 3 | 9 | yes | 0 | yes |
| tsp4f-s1094 | pos | 6 / 6 | 36 | yes | 0 | yes |
| tsp4f-s1095 | G_all | 6 / 6 | 36 | yes | -1.78e-15 | yes |
| tsp4f-s1095 | adj | 6 / 6 | 36 | yes | -8.88e-16 | yes |
| tsp4f-s1095 | city | 3 / 3 | 9 | yes | -4.44e-16 | yes |
| tsp4f-s1095 | pos | 6 / 6 | 36 | yes | -8.88e-16 | yes |
| tsp4f-s1096 | G_all | 6 / 6 | 36 | yes | 0 | yes |
| tsp4f-s1096 | adj | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1096 | city | 3 / 3 | 9 | yes | -4.44e-16 | yes |
| tsp4f-s1096 | pos | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1097 | G_all | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1097 | adj | 6 / 6 | 36 | yes | 0 | yes |
| tsp4f-s1097 | city | 3 / 3 | 9 | yes | 0 | yes |
| tsp4f-s1097 | pos | 6 / 6 | 36 | yes | 0 | yes |
| tsp4f-s1098 | G_all | 6 / 6 | 36 | yes | -1.33e-15 | yes |
| tsp4f-s1098 | adj | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1098 | city | 3 / 3 | 9 | yes | -4.44e-16 | yes |
| tsp4f-s1098 | pos | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1099 | G_all | 6 / 6 | 36 | yes | -1.33e-15 | yes |
| tsp4f-s1099 | adj | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp4f-s1099 | city | 3 / 3 | 9 | yes | 0 | yes |
| tsp4f-s1099 | pos | 6 / 6 | 36 | yes | -4.44e-16 | yes |
| tsp5f | city | 12 / 12 | 79 | no | 0 | yes |
| tsp5f | pos | 24 / 24 | 576 | yes | -8.88e-16 | yes |
| tsp5f-s1090 | G_all | 24 / 24 | 576 | yes | -4.44e-16 | yes |
| tsp5f-s1090 | adj | 24 / 24 | 576 | yes | -1.33e-15 | yes |
| tsp5f-s1090 | city | 12 / 12 | 79 | no | -8.88e-16 | yes |
| tsp5f-s1090 | pos | 24 / 24 | 576 | yes | -4.44e-16 | yes |
| tsp5f-s1091 | G_all | 24 / 24 | 576 | yes | 4.44e-16 | yes |
| tsp5f-s1091 | adj | 24 / 24 | 576 | yes | -2.66e-15 | yes |
| tsp5f-s1091 | city | 12 / 12 | 79 | no | 4.44e-16 | yes |
| tsp5f-s1091 | pos | 24 / 24 | 576 | yes | -1.33e-15 | yes |
| tsp5f-s1092 | G_all | 24 / 24 | 576 | yes | -2.22e-15 | yes |
| tsp5f-s1092 | adj | 24 / 24 | 576 | yes | 4.44e-16 | yes |
| tsp5f-s1092 | city | 12 / 12 | 79 | no | 4.44e-16 | yes |
| tsp5f-s1092 | pos | 24 / 24 | 576 | yes | 8.88e-16 | yes |
| tsp5f-s1093 | G_all | 24 / 24 | 576 | yes | 4.44e-16 | yes |
| tsp5f-s1093 | adj | 24 / 24 | 576 | yes | 4.44e-16 | yes |
| tsp5f-s1093 | city | 12 / 12 | 79 | no | 4.44e-16 | yes |
| tsp5f-s1093 | pos | 24 / 24 | 576 | yes | 1.33e-15 | yes |
| tsp5f-s1094 | G_all | 24 / 24 | 576 | yes | 0 | yes |
| tsp5f-s1094 | adj | 24 / 24 | 576 | yes | 4.44e-16 | yes |
| tsp5f-s1094 | city | 12 / 12 | 79 | no | 4.44e-16 | yes |
| tsp5f-s1094 | pos | 24 / 24 | 576 | yes | -8.88e-16 | yes |
| tsp5f-s1095 | G_all | 24 / 24 | 576 | yes | -1.78e-15 | yes |
| tsp5f-s1095 | adj | 24 / 24 | 576 | yes | -8.88e-16 | yes |
| tsp5f-s1095 | city | 12 / 12 | 79 | no | 0 | yes |
| tsp5f-s1095 | pos | 24 / 24 | 576 | yes | 0 | yes |
| tsp5f-s1096 | G_all | 24 / 24 | 576 | yes | -4.44e-16 | yes |
| tsp5f-s1096 | adj | 24 / 24 | 576 | yes | -1.33e-15 | yes |
| tsp5f-s1096 | city | 12 / 12 | 79 | no | 4.44e-16 | yes |
| tsp5f-s1096 | pos | 24 / 24 | 576 | yes | -1.33e-15 | yes |
| tsp5f-s1097 | G_all | 24 / 24 | 576 | yes | 8.88e-16 | yes |
| tsp5f-s1097 | adj | 24 / 24 | 576 | yes | -8.88e-16 | yes |
| tsp5f-s1097 | city | 12 / 12 | 79 | no | -4.44e-16 | yes |
| tsp5f-s1097 | pos | 24 / 24 | 576 | yes | 8.88e-16 | yes |
| tsp5f-s1098 | G_all | 24 / 24 | 576 | yes | -8.88e-16 | yes |
| tsp5f-s1098 | adj | 24 / 24 | 576 | yes | -1.33e-15 | yes |
| tsp5f-s1098 | city | 12 / 12 | 79 | no | 1.78e-15 | yes |
| tsp5f-s1098 | pos | 24 / 24 | 576 | yes | -4.44e-16 | yes |
| tsp5f-s1099 | G_all | 24 / 24 | 576 | yes | 4.44e-16 | yes |
| tsp5f-s1099 | adj | 24 / 24 | 576 | yes | -4.44e-16 | yes |
| tsp5f-s1099 | city | 12 / 12 | 79 | no | -1.33e-15 | yes |
| tsp5f-s1099 | pos | 24 / 24 | 576 | yes | -3.55e-15 | yes |
| tsp6f-s1090 | city | 60 / 60 | 3600 | yes | -4.44e-16 | yes |
| tsp6f-s1090 | pos | 120 / 120 | >= 5018 (timeout) | no | -1.78e-15 | yes |
| tsp6f-s1091 | city | 60 / 60 | 3600 | yes | 0 | yes |
| tsp6f-s1091 | pos | 120 / 120 | >= 4923 (timeout) | no | -1.33e-15 | yes |
| tsp6f-s1092 | city | 60 / 60 | 3600 | yes | 4.44e-16 | yes |
| tsp6f-s1092 | pos | 120 / 120 | >= 5818 (timeout) | no | -4.44e-16 | yes |
| tsp6f-s1093 | city | 60 / 60 | 3600 | yes | -4.44e-16 | yes |
| tsp6f-s1093 | pos | 120 / 120 | >= 5818 (timeout) | no | -4.88e-15 | yes |
