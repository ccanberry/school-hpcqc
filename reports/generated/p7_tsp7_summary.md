# Probe P5: city vs position pool on the feasible TSP, by stop setting

Budget = measurement units at the first step that reaches the target (P(optimal tour) >= 0.5).
Random ADAPT: median over 3 seeds per instance (an instance counts as reached if the median exists).

| method | cities | instances | step-0 stops city / pos | reached city / pos | median budget city | median budget pos | pos/city ratio, median [min, max] | city cheaper | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| ADAPT-QAOA eps=1e-05 g0=0.01 | 7 | 4 | 0 / 0 | 3 / 3 | 910973 | 567129 | 0.73 [0.62, 0.90] | 0 of 3 | nan |
| random ADAPT | 7 | 4 | 0 / 0 | 2 / 2 | 1186515 | 690783 | 0.68 [0.38, 0.99] | 0 of 2 | nan |
