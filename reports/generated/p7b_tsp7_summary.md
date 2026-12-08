# Probe P5: city vs position pool on the feasible TSP, by stop setting

Budget = measurement units at the first step that reaches the target (P(optimal tour) >= 0.5).
Random ADAPT: median over 3 seeds per instance (an instance counts as reached if the median exists).

| method | cities | instances | step-0 stops city / pos | reached city / pos | median budget city | median budget pos | pos/city ratio, median [min, max] | city cheaper | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| ADAPT-QAOA eps=1e-05 g0=0.01 | 7 | 4 | 0 / 0 | 4 / 4 | 1326306 | 918168 | 0.82 [0.62, 1.02] | 1 of 4 | nan |
| random ADAPT | 7 | 4 | 0 / 0 | 4 / 4 | 2197814 | 2307782 | 1.32 [0.29, 2.16] | 2 of 4 | nan |
