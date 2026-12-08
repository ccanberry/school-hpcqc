# Does the algebra predict the budget ratio of random growth?

Predicted ratio = Var_grad(city) / Var_grad(pos) (deep-circuit, normalised mean gradient variance from the
exact algebra). Measured ratio = budget(pos) / budget(city) at the first step that reaches the target.
Values > 1 favour the city pool.

| cities | seed | dim city / pos | predicted | measured, random | measured, gradient |
|---|---|---|---|---|---|
| 4 | 1090 | 18 / 36 | 1.70 | - | - |
| 4 | 1091 | 18 / 36 | 1.70 | 0.84 | 0.88 |
| 4 | 1092 | 18 / 36 | 1.70 | 0.82 | 0.83 |
| 4 | 1093 | 18 / 36 | 1.70 | 0.83 | 1.05 |
| 4 | 1094 | 18 / 36 | 1.70 | 1.05 | 1.05 |
| 4 | 1095 | 18 / 36 | 1.70 | 0.22 | 1.08 |
| 4 | 1096 | 18 / 36 | 1.70 | 0.88 | 1.10 |
| 4 | 1097 | 18 / 36 | 1.70 | 1.00 | 1.12 |
| 4 | 1098 | 18 / 36 | 1.70 | 0.29 | 1.05 |
| 4 | 1099 | 18 / 36 | 1.70 | 1.05 | 1.05 |
| 5 | 1090 | 145 / 576 | 2.07 | 7.42 | 1.68 |
| 5 | 1091 | 145 / 576 | 2.07 | 2.20 | 2.32 |
| 5 | 1092 | 145 / 576 | 2.07 | 2.01 | 3.32 |
| 5 | 1093 | 145 / 576 | 2.07 | 1.54 | 0.18 |
| 5 | 1094 | 145 / 576 | 2.07 | 1.57 | 0.45 |
| 5 | 1095 | 145 / 576 | 2.07 | 8.83 | 0.88 |
| 5 | 1096 | 145 / 576 | 2.07 | 7.74 | 1.95 |
| 5 | 1097 | 145 / 576 | 2.07 | 1.84 | 0.53 |
| 5 | 1098 | 145 / 576 | 2.07 | 1.91 | 0.63 |
| 5 | 1099 | 145 / 576 | 2.07 | 3.46 | 3.89 |

| selection | cities | n | Spearman rho (predicted vs measured) | p | median log2(measured / predicted) |
|---|---|---|---|---|---|
| gradient | 4 | 9 | 0.22 | 0.563 | -0.70 |
| gradient | 5 | 10 | 0.10 | 0.777 | -0.76 |
| gradient | all | 19 | 0.11 | 0.656 | -0.70 |
| random | 4 | 9 | -0.15 | 0.699 | -1.02 |
| random | 5 | 10 | 0.60 | 0.0667 | +0.03 |
| random | all | 19 | 0.82 | 1.62e-05 | -0.43 |
