# Probe P5: city vs position pool on the feasible TSP, by stop setting

Budget = measurement units at the first step that reaches the target (P(optimal tour) >= 0.5).
Random ADAPT: median over 3 seeds per instance (an instance counts as reached if the median exists).

| method | cities | instances | step-0 stops city / pos | reached city / pos | median budget city | median budget pos | pos/city ratio, median [min, max] | city cheaper | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| ADAPT-QAOA eps=1e-05 g0=0.01 | 7 | 10 | 0 / 0 | 10 / 10 | 818734 | 1112400 | 0.85 [0.37, 6.45] | 4 of 10 | 1 |
| random ADAPT | 7 | 10 | 0 / 0 | 10 / 10 | 1787991 | 1124057 | 0.87 [0.19, 4.12] | 4 of 10 | 0.695 |
