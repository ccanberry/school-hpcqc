# Probe P6: does gradient selection compensate for a larger pool?

Budget at the first step that reaches the target; random ADAPT: median over 3 seeds per instance.

## Per pool

| problem | selection | pool | reached | median budget |
|---|---|---|---|---|
| H4 | gradient | fermionic | 3 of 4 | 1603 |
| H4 | gradient | qubit | 4 of 4 | 9608 |
| H4 | random | fermionic | 4 of 4 | 15520 |
| H4 | random | qubit | 3 of 4 | 11259 |
| MaxCut-6 | gradient | multi_qubit | 8 of 10 | 1910 |
| MaxCut-6 | gradient | x_plus | 10 of 10 | 6936 |
| MaxCut-6 | gradient | x_single | 10 of 10 | 4877 |
| MaxCut-6 | random | multi_qubit | 10 of 10 | 40026 |
| MaxCut-6 | random | x_plus | 10 of 10 | 12956 |
| MaxCut-6 | random | x_single | 10 of 10 | 23406 |
| MaxCut-8 | gradient | multi_qubit | 9 of 10 | 5328 |
| MaxCut-8 | gradient | x_plus | 10 of 10 | 11992 |
| MaxCut-8 | gradient | x_single | 10 of 10 | 12376 |
| MaxCut-8 | random | multi_qubit | 7 of 10 | 132875 |
| MaxCut-8 | random | x_plus | 10 of 10 | 47445 |
| MaxCut-8 | random | x_single | 10 of 10 | 63924 |

## Pool pairs (ratio = second / first; > 1 means the first pool is cheaper)

| problem | selection | first | second | instances (both reached) | median ratio [min, max] | first cheaper | Wilcoxon p |
|---|---|---|---|---|---|---|---|
| H4 | gradient | fermionic | qubit | 3 | 4.74 [2.96, 7.27] | 3 of 3 | nan |
| H4 | random | fermionic | qubit | 3 | 0.94 [0.91, 1.69] | 1 of 3 | nan |
| MaxCut-6 | gradient | x_single | multi_qubit | 8 | 0.40 [0.22, 0.81] | 0 of 8 | 0.00781 |
| MaxCut-6 | gradient | x_plus | x_single | 10 | 0.79 [0.41, 1.90] | 2 of 10 | 0.0371 |
| MaxCut-6 | gradient | x_plus | multi_qubit | 8 | 0.32 [0.18, 0.70] | 0 of 8 | 0.00781 |
| MaxCut-6 | random | x_single | multi_qubit | 10 | 1.60 [0.72, 6.52] | 8 of 10 | 0.0371 |
| MaxCut-6 | random | x_plus | x_single | 10 | 1.79 [0.68, 2.96] | 8 of 10 | 0.00977 |
| MaxCut-6 | random | x_plus | multi_qubit | 10 | 2.82 [1.53, 5.63] | 10 of 10 | 0.00195 |
| MaxCut-8 | gradient | x_single | multi_qubit | 9 | 0.35 [0.15, 1.02] | 2 of 9 | 0.0195 |
| MaxCut-8 | gradient | x_plus | x_single | 10 | 1.36 [0.37, 3.10] | 6 of 10 | 0.322 |
| MaxCut-8 | gradient | x_plus | multi_qubit | 9 | 0.45 [0.18, 1.28] | 2 of 9 | 0.0195 |
| MaxCut-8 | random | x_single | multi_qubit | 7 | 2.18 [0.76, 6.89] | 5 of 7 | 0.0781 |
| MaxCut-8 | random | x_plus | x_single | 10 | 1.68 [0.78, 2.18] | 9 of 10 | 0.0137 |
| MaxCut-8 | random | x_plus | multi_qubit | 7 | 2.61 [1.16, 7.96] | 7 of 7 | 0.0156 |
