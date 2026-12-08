# Probe P5: city vs position pool on the feasible TSP, by stop setting

Budget = measurement units at the first step that reaches the target (P(optimal tour) >= 0.5).
Random ADAPT: median over 3 seeds per instance (an instance counts as reached if the median exists).

| method | cities | instances | step-0 stops city / pos | reached city / pos | median budget city | median budget pos | pos/city ratio, median [min, max] | city cheaper | Wilcoxon p |
|---|---|---|---|---|---|---|---|---|---|
| ADAPT-QAOA eps=0.001 g0=0.01 | 4 | 10 | 3 / 4 | 7 / 6 | 101 | 106 | 1.05 [0.83, 1.10] | 4 of 5 (1 met at start) | 0.625 |
| ADAPT-QAOA eps=0.001 g0=0.01 | 5 | 10 | 2 / 3 | 8 / 7 | 1326 | 3787 | 1.68 [0.45, 3.89] | 4 of 7 | 0.375 |
| ADAPT-QAOA eps=0.001 g0=0.01 | 6 | 4 | 0 / 0 | 4 / 4 | 31182 | 15624 | 1.17 [0.36, 1.35] | 3 of 4 | nan |
| ADAPT-QAOA eps=0.001 g0=0.1 | 4 | 10 | 1 / 1 | 9 / 9 | 111 | 111 | 1.05 [0.83, 1.10] | 6 of 8 (1 met at start) | 0.711 |
| ADAPT-QAOA eps=0.001 g0=0.1 | 5 | 10 | 0 / 0 | 10 / 10 | 1659 | 2046 | 1.47 [0.18, 3.89] | 6 of 10 | 0.625 |
| ADAPT-QAOA eps=0.001 g0=0.1 | 6 | 4 | 0 / 0 | 4 / 4 | 31182 | 13592 | 1.17 [0.28, 1.35] | 3 of 4 | nan |
| ADAPT-QAOA eps=1e-05 g0=0.01 | 4 | 10 | 0 / 0 | 10 / 10 | 111 | 111 | 1.05 [0.83, 1.12] | 7 of 9 (1 met at start) | 0.547 |
| ADAPT-QAOA eps=1e-05 g0=0.01 | 5 | 10 | 0 / 0 | 10 / 10 | 1659 | 2037 | 1.28 [0.18, 3.89] | 5 of 10 | 0.695 |
| ADAPT-QAOA eps=1e-05 g0=0.01 | 6 | 4 | 0 / 0 | 4 / 4 | 31182 | 15624 | 1.17 [0.36, 1.35] | 3 of 4 | nan |
| random ADAPT | 4 | 10 | 0 / 0 | 10 / 10 | 120 | 105 | 0.84 [0.22, 1.05] | 2 of 9 (1 met at start) | 0.0391 |
| random ADAPT | 5 | 10 | 0 / 0 | 10 / 10 | 2573 | 6668 | 2.11 [1.54, 8.83] | 10 of 10 | 0.00195 |
| random ADAPT | 6 | 4 | 0 / 0 | 4 / 4 | 26342 | 88678 | 2.01 [1.57, 4.03] | 4 of 4 | nan |
