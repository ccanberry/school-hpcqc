# E2 (b) algebra profiles of the E1 runs

dim g_k exact (GF(p), generic weights). TSP 4-5: full feasible space; TSP 6: R+ sector, city pool only. k* = first step at the run's final dimension; 'sat. before target' = k* < first step meeting the target.

| row | size | arm | pool | runs | final dim (median) | k* median | target step median | sat. before target | rank violations |
|---|---|---|---|---|---|---|---|---|---|
| feasible | 4 | adapt_qaoa | city | 10 | 18 | 2.0 | 1.0 | 0/10 | 0 |
| feasible | 4 | adapt_qaoa | pos | 10 | 36 | 2.0 | 1.0 | 0/10 | 0 |
| feasible | 4 | falqon | fixed | 10 | 18 | 0 | - | - | - |
| feasible | 4 | geo_adapt_spec | city | 10 | 18 | 2.0 | 1.0 | 0/10 | 0 |
| feasible | 4 | geo_adapt_spec | pos | 10 | 36 | 2.0 | 1.0 | 0/10 | 0 |
| feasible | 4 | pruned_adapt_spec | city | 10 | 18 | 2.0 | 1.0 | 0/10 | 0 |
| feasible | 4 | pruned_adapt_spec | pos | 10 | 36 | 2.0 | 1.0 | 0/10 | 0 |
| feasible | 4 | qaoa_layerwise | fixed | 30 | 18 | 0 | - | - | - |
| feasible | 4 | random_adapt | city | 50 | 18 | 2.0 | 1.0 | 6/49 | 0 |
| feasible | 4 | random_adapt | pos | 50 | 36 | 2.0 | 1.0 | 0/50 | 0 |
| feasible | 5 | adapt_qaoa | city | 10 | 145 | 3.0 | 5.0 | 7/9 | 0 |
| feasible | 5 | adapt_qaoa | pos | 10 | 576 | 3.0 | 4.0 | 5/9 | 0 |
| feasible | 5 | falqon | fixed | 10 | 145 | 0 | - | - | - |
| feasible | 5 | geo_adapt_spec | city | 10 | 145 | 3.0 | 4.0 | 6/9 | 0 |
| feasible | 5 | geo_adapt_spec | pos | 10 | 576 | 3.0 | 4.0 | 5/8 | 0 |
| feasible | 5 | pruned_adapt_spec | city | 10 | 145 | 3.0 | 5.0 | 7/9 | 0 |
| feasible | 5 | pruned_adapt_spec | pos | 10 | 576 | 3.0 | 4.0 | 5/9 | 0 |
| feasible | 5 | qaoa_layerwise | fixed | 30 | 145 | 0 | - | - | - |
| feasible | 5 | random_adapt | city | 50 | 145 | 3.0 | 5.0 | 23/35 | 0 |
| feasible | 5 | random_adapt | pos | 50 | 576 | 3.0 | 6.0 | 23/33 | 0 |
| feasible | 6 | adapt_qaoa | city | 10 | 3600 | 4.0 | 16.0 | 9/9 | 0 |
| feasible | 6 | falqon | fixed | 10 | 3600 | 0 | - | - | - |
| feasible | 6 | geo_adapt_spec | city | 10 | 3600 | 4.0 | 15.0 | 10/10 | 0 |
| feasible | 6 | pruned_adapt_spec | city | 10 | 3600 | 4.0 | 16.0 | 9/9 | 0 |
| feasible | 6 | qaoa_layerwise | fixed | 30 | 3600 | 0 | - | - | - |
| feasible | 6 | random_adapt | city | 50 | 3600 | 5.0 | 16.5 | 46/46 | 0 |
| maxcut | 6 | adapt_qaoa | multi_qubit | 10 | 1023 | 5.0 | 4.0 | 0/8 | 0 |
| maxcut | 6 | falqon | fixed | 10 | 2046 | 0 | - | - | - |
| maxcut | 6 | geo_adapt_diag | multi_qubit | 10 | 2046 | 6.0 | 6.0 | 0/3 | 0 |
| maxcut | 6 | pruned_adapt_spec | multi_qubit | 10 | 1023 | 5.0 | 4.0 | 0/8 | 0 |
| maxcut | 6 | qaoa_layerwise | fixed | 30 | 2046 | 0 | - | - | - |
| maxcut | 6 | random_adapt | multi_qubit | 50 | 2046 | 9.0 | 26.0 | 0/3 | 0 |
