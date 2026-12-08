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
| 6 | 1090 | 7199 / 14400 | 1.98 | 1.57 | 1.35 |
| 6 | 1091 | 7199 / 14400 | 1.98 | 1.83 | 1.00 |
| 6 | 1092 | 7199 / 14400 | 1.98 | 4.03 | 0.36 |
| 6 | 1093 | 7199 / 14400 | 1.98 | 2.20 | 1.34 |

The prediction is (nearly) the same for every instance of a size (same algebra), so it is compared
per size with the median measured ratio; rank correlations would only reflect the size steps.

| selection | cities | instances | predicted | measured median [IQR] | log2(measured median / predicted) |
|---|---|---|---|---|---|
| gradient | 4 | 9 | 1.70 | 1.05 [1.05, 1.08] | -0.70 |
| gradient | 5 | 10 | 2.07 | 1.28 [0.53, 2.32] | -0.69 |
| gradient | 6 | 4 | 1.98 | 1.17 [1.00, 1.35] | -0.76 |
| random | 4 | 9 | 1.70 | 0.84 [0.82, 1.00] | -1.02 |
| random | 5 | 10 | 2.07 | 2.11 [1.84, 7.42] | +0.03 |
| random | 6 | 4 | 1.98 | 2.01 [1.83, 4.03] | +0.02 |
