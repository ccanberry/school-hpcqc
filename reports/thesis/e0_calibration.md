# E0 (d) calibration results

Runs: 1200 JSON from `results/thesis/e0_calibration` (seeds 1090-1099). Rules: see the docstring of `scripts/thesis/e0_calibrate.py`. Costs in budget units (spec 5.3); ∞ = censored median.

## Budget B

| problem | arm | reached | median | IQR | B |
|---|---|---|---|---|---|
| maxcut:6 | qaoa_layerwise | 10/10 | 2226 | 1695-2844 | 4451 |
|  | adapt_qaoa | 8/10 | 1950 | 1855-2695 |  |
| maxcut:8 | qaoa_layerwise | 10/10 | 2696 | 1656-2780 | 10714 |
|  | adapt_qaoa | 9/10 | 5357 | 5258-6882 |  |
| maxcut:10 | qaoa_layerwise | 10/10 | 3016 | 1984-4138 | 19551 |
|  | adapt_qaoa | 9/10 | 9776 | 9084-10195 |  |
| maxcut:12 | qaoa_layerwise | 10/10 | 4008 | 2936-4135 | 36635 |
|  | adapt_qaoa | 8/10 | 18318 | 16066-23498 |  |
| tsp_feasible:4 | qaoa_layerwise(H_M) | 10/10 | 95 | 88-104 | 222 |
|  | adapt_qaoa:city | 10/10 | 111 | 101-120 |  |
|  | adapt_qaoa:pos | 10/10 | 111 | 106-116 |  |
| tsp_feasible:5 | qaoa_layerwise(H_M) | 10/10 | 561 | 455-4658 | 4074 |
|  | adapt_qaoa:city | 10/10 | 1659 | 1151-2463 |  |
|  | adapt_qaoa:pos | 10/10 | 2037 | 998-4329 |  |
| tsp_feasible:6 | qaoa_layerwise(H_M) | 10/10 | 16972 | 1216-28629 | 228321 |
|  | adapt_qaoa:city | 10/10 | 114160 | 20266-292003 |  |
|  | adapt_qaoa:pos | 10/10 | 89766 | 23356-173114 |  |
| tsp_qubit:3 | penalty qaoa_layerwise (lambda*) | 10/10 | 349 | 345-353 | 698 |
|  | ring_xy qaoa_layerwise | 10/10 | 0 | 0-0 |  |
| tsp_qubit:4 | penalty qaoa_layerwise (lambda*) | 8/10 | 58750 | 29590-101922 | 223164 |
|  | ring_xy qaoa_layerwise | 1/10 | ∞ | --- |  |
| | *a median is censored (fewer than half reached): fallback to 2 x largest finite cost* | | | | |
| tsp_qubit:5 | penalty qaoa_layerwise (lambda*) | 3/10 | ∞ | ∞-- | 1219578 |
|  | ring_xy qaoa_layerwise | 0/10 | ∞ | --- |  |
| | *a median is censored (fewer than half reached): fallback to 2 x largest finite cost* | | | | |

## FALQON dt

Strict = pre-registered rule; tolerant = increases up to 1e-3 of the achieved drop allowed (revised).

| problem | dt | monotone (strict) | non-monotone strict | non-monotone tolerant | reached | mean drop |
|---|---|---|---|---|---|---|
| maxcut | 0.01 | True | 0/40 | 0/40 | 0 | 3.789 |
| maxcut | 0.02 | True | 0/40 | 0/40 | 22 | 4.796 |
| maxcut | 0.05 | False | 25/40 | 24/40 | 29 | 4.885 |
| maxcut | 0.1 | False | 40/40 | 40/40 | 5 | 3.43 |
| **maxcut** | **chosen 0.02** (strict rule: 0.02) | | | | | |
| tsp_feasible | 0.01 | True | 0/30 | 0/30 | 8 | 0.2522 |
| tsp_feasible | 0.02 | True | 0/30 | 0/30 | 9 | 0.3127 |
| tsp_feasible | 0.05 | True | 0/30 | 0/30 | 13 | 0.4063 |
| tsp_feasible | 0.1 | False | 6/30 | 4/30 | 23 | 0.4668 |
| **tsp_feasible** | **chosen 0.05** (strict rule: 0.05) | | | | | |
| tsp_onehot_penalty | 0.01 | False | 9/30 | 0/30 | 11 | 21.64 |
| tsp_onehot_penalty | 0.02 | False | 20/30 | 10/30 | 14 | 19.74 |
| tsp_onehot_penalty | 0.05 | False | 30/30 | 30/30 | 9 | 11.04 |
| tsp_onehot_penalty | 0.1 | False | 30/30 | 30/30 | 9 | 7.275 |
| **tsp_onehot_penalty** | **chosen 0.01** (strict rule: None) | | | | | |

## Penalty lambda (layerwise QAOA, X mixer)

| cities | lambda | reached | median cost | mean feasibility |
|---|---|---|---|---|
| 3 | 1.5 | 10/10 | 455 | 0.762 |
| 3 | 3.0 | 10/10 | 376 | 0.859 |
| 3 | 6.0 **(chosen)** | 10/10 | 349 | 0.917 |
| 4 | 2.0 **(chosen)** | 8/10 | 58750 | 0.969 |
| 4 | 4.0 | 4/10 | ∞ | 0.952 |
| 4 | 8.0 | 2/10 | ∞ | 0.957 |
| 5 | 2.5 **(chosen)** | 3/10 | ∞ | 0.998 |
| 5 | 5.0 | 0/10 | ∞ | 0.999 |
| 5 | 10.0 | 0/10 | ∞ | 1.000 |

## Pruning (m, kappa)

| setting | reached | median cost | mean removals |
|---|---|---|---|
| maxcut8:multi_qubit:m2:k0.05 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:m2:k0.1 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:m2:k0.2 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:m4:k0.05 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:m4:k0.1 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:m4:k0.2 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:m6:k0.05 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:m6:k0.1 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:m6:k0.2 | 9/10 | 5357 | 0 |
| maxcut8:multi_qubit:no_prune | 9/10 | 5357 | - |
| tsp_feasible5:city:m2:k0.05 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:m2:k0.1 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:m2:k0.2 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:m4:k0.05 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:m4:k0.1 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:m4:k0.2 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:m6:k0.05 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:m6:k0.1 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:m6:k0.2 | 10/10 | 1659 | 0 |
| tsp_feasible5:city:no_prune | 10/10 | 1659 | - |
| tsp_feasible5:pos:m2:k0.05 | 10/10 | 2038 | 0 |
| tsp_feasible5:pos:m2:k0.1 | 10/10 | 2038 | 0 |
| tsp_feasible5:pos:m2:k0.2 | 10/10 | 2038 | 0 |
| tsp_feasible5:pos:m4:k0.05 | 10/10 | 2037 | 0 |
| tsp_feasible5:pos:m4:k0.1 | 10/10 | 2037 | 0 |
| tsp_feasible5:pos:m4:k0.2 | 10/10 | 2037 | 0 |
| tsp_feasible5:pos:m6:k0.05 | 10/10 | 2037 | 0 |
| tsp_feasible5:pos:m6:k0.1 | 10/10 | 2037 | 0 |
| tsp_feasible5:pos:m6:k0.2 | 10/10 | 2037 | 0 |
| tsp_feasible5:pos:no_prune | 10/10 | 2037 | - |

Mean rank per pair: {'m2:k0.05': 5.0, 'm2:k0.1': 5.0, 'm2:k0.2': 5.0, 'm4:k0.05': 3.5, 'm4:k0.1': 3.5, 'm4:k0.2': 3.5, 'm6:k0.05': 3.5, 'm6:k0.1': 3.5, 'm6:k0.2': 3.5}

Tied best: ['m4:k0.05', 'm4:k0.1', 'm4:k0.2', 'm6:k0.05', 'm6:k0.1', 'm6:k0.2']; chosen: **m4:k0.1**

### Supplement: runs continued past the target up to B (`configs/thesis/e0_prune_calib.yaml`)

| setting:pair | n | median final quality | median cost | prune tests / run | removals / run | steps |
|---|---|---|---|---|---|---|
| maxcut8:multi_qubit:m2:k0.05 | 10 | 1.0000 | 5357 | 9.9 | 0.30 | 11.9 |
| maxcut8:multi_qubit:m2:k0.1 | 10 | 1.0000 | 5357 | 9.9 | 0.30 | 11.9 |
| maxcut8:multi_qubit:m2:k0.2 | 10 | 1.0000 | 5357 | 9.9 | 0.30 | 11.9 |
| maxcut8:multi_qubit:m4:k0.05 | 10 | 1.0000 | 5357 | 7.9 | 0.20 | 11.9 |
| maxcut8:multi_qubit:m4:k0.1 | 10 | 1.0000 | 5357 | 7.9 | 0.20 | 11.9 |
| maxcut8:multi_qubit:m4:k0.2 | 10 | 1.0000 | 5357 | 7.9 | 0.20 | 11.9 |
| maxcut8:multi_qubit:m6:k0.05 | 10 | 1.0000 | 5357 | 5.9 | 0.10 | 11.9 |
| maxcut8:multi_qubit:m6:k0.1 | 10 | 1.0000 | 5357 | 5.9 | 0.10 | 11.9 |
| maxcut8:multi_qubit:m6:k0.2 | 10 | 1.0000 | 5357 | 5.9 | 0.10 | 11.9 |
| maxcut8:multi_qubit:no_prune | 10 | 1.0000 | 5357 | 0.0 | 0.00 | 11.9 |
| tsp5:city:m2:k0.05 | 10 | 0.6402 | 1659 | 4.5 | 0.00 | 6.5 |
| tsp5:city:m2:k0.1 | 10 | 0.6402 | 1659 | 4.5 | 0.00 | 6.5 |
| tsp5:city:m2:k0.2 | 10 | 0.6402 | 1659 | 4.5 | 0.00 | 6.5 |
| tsp5:city:m4:k0.05 | 10 | 0.6402 | 1659 | 2.5 | 0.00 | 6.5 |
| tsp5:city:m4:k0.1 | 10 | 0.6402 | 1659 | 2.5 | 0.00 | 6.5 |
| tsp5:city:m4:k0.2 | 10 | 0.6402 | 1659 | 2.5 | 0.00 | 6.5 |
| tsp5:city:m6:k0.05 | 10 | 0.6402 | 1659 | 0.5 | 0.00 | 6.5 |
| tsp5:city:m6:k0.1 | 10 | 0.6402 | 1659 | 0.5 | 0.00 | 6.5 |
| tsp5:city:m6:k0.2 | 10 | 0.6402 | 1659 | 0.5 | 0.00 | 6.5 |
| tsp5:city:no_prune | 10 | 0.6402 | 1659 | 0.0 | 0.00 | 6.5 |
| tsp5:pos:m2:k0.05 | 10 | 0.6096 | 2038 | 4.4 | 0.00 | 6.4 |
| tsp5:pos:m2:k0.1 | 10 | 0.6096 | 2038 | 4.4 | 0.00 | 6.4 |
| tsp5:pos:m2:k0.2 | 10 | 0.6096 | 2038 | 4.4 | 0.00 | 6.4 |
| tsp5:pos:m4:k0.05 | 10 | 0.6096 | 2037 | 2.4 | 0.00 | 6.4 |
| tsp5:pos:m4:k0.1 | 10 | 0.6096 | 2037 | 2.4 | 0.00 | 6.4 |
| tsp5:pos:m4:k0.2 | 10 | 0.6096 | 2037 | 2.4 | 0.00 | 6.4 |
| tsp5:pos:m6:k0.05 | 10 | 0.6096 | 2037 | 0.4 | 0.00 | 6.4 |
| tsp5:pos:m6:k0.1 | 10 | 0.6096 | 2037 | 0.4 | 0.00 | 6.4 |
| tsp5:pos:m6:k0.2 | 10 | 0.6096 | 2037 | 0.4 | 0.00 | 6.4 |
| tsp5:pos:no_prune | 10 | 0.6096 | 2037 | 0.0 | 0.00 | 6.4 |

Tied best: ['m4:k0.05', 'm4:k0.1', 'm4:k0.2', 'm6:k0.05', 'm6:k0.1', 'm6:k0.2']; chosen: **m4:k0.1**

