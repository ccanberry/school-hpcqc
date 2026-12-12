# E0 (b) algebra census

Exact GF(p) closures (rung RS), generic weights; one forked process per set with a time cap.
`status` = exact | saturated (hit the known upper bound) | timeout (dim is a lower bound).

## tsp

| size | set | pool | dim | sectors / block | status | s | ref |
|---|---|---|---|---|---|---|---|
| 3 | HC+G | 1 | 2 | sector_Rp=1, sector_Rm=1 | exact | 0.11 | 2 ✓ |
| 3 | HC+HM | 1 | 2 | sector_Rp=1, sector_Rm=1 | exact | 0.15 | 2 ✓ |
| 3 | HC+adj | 1 | 2 | sector_Rp=1, sector_Rm=1 | exact | 0.09 | 2 ✓ |
| 3 | HC+city | 1 | 2 | sector_Rp=1, sector_Rm=1 | exact | 0.1 | 2 ✓ |
| 3 | HC+pos | 1 | 2 | sector_Rp=1, sector_Rm=1 | exact | 0.13 | 2 ✓ |
| 4 | G only | 9 | 15 |  | exact | 0.12 | 15 ✓ |
| 4 | HC+G | 9 | 36 |  | saturated | 0.12 | 36 ✓ |
| 4 | HC+HM | 1 | 18 | sector_Rp=9, sector_Rm=9 | exact | 0.1 | 18 ✓ |
| 4 | HC+adj | 2 | 36 |  | saturated | 0.1 | 36 ✓ |
| 4 | HC+city | 3 | 18 | sector_Rp=9, sector_Rm=9 | exact | 0.11 | 18 ✓ |
| 4 | HC+pos | 3 | 36 |  | saturated | 0.12 | 36 ✓ |
| 4 | pos only | 3 | 4 |  | exact | 0.13 | 4 ✓ |
| 5 | G only | 36 | 276 |  | exact | 1.18 | 276 ✓ |
| 5 | HC+G | 36 | 576 |  | saturated | 0.92 | 576 ✓ |
| 5 | HC+HM | 1 | 145 | sector_Rp=79, sector_Rm=67 | exact | 0.23 | 145 ✓ |
| 5 | HC+adj | 3 | 576 |  | saturated | 0.52 | 576 ✓ |
| 5 | HC+city | 6 | 145 | sector_Rp=79, sector_Rm=67 | exact | 0.32 | 145 ✓ |
| 5 | HC+pos | 6 | 576 |  | saturated | 0.46 | 576 ✓ |
| 5 | pos only | 6 | 12 |  | exact | 0.12 | 12 ✓ |
| 6 | HC+G | 100 | 14400 |  | saturated | 52.6 |  |
| 6 | HC+HM | 1 | 7199 | sector_Rp=3600, sector_Rm=3600 | exact | 1492.28 | 7199 ✓ |
| 6 | HC+adj | 4 | 14400 |  | saturated | 424.0 |  |
| 6 | HC+city | 10 | 7199 | sector_Rp=3600, sector_Rm=3600 | exact | 437.31 | 7199 ✓ |
| 6 | HC+pos | 10 | 14400 |  | saturated | 1569.74 |  |

## ring

| size | set | pool | dim | sectors / block | status | s | ref |
|---|---|---|---|---|---|---|---|
| 4 | PX+-u | 5 | 56 |  | saturated | 0.21 |  |
| 4 | PX+-w | 5 | 56 |  | saturated | 0.23 |  |
| 4 | PX-u | 4 | 56 |  | saturated | 0.22 |  |
| 4 | PX-w | 4 | 56 |  | saturated | 0.22 |  |
| 4 | QAOA-u | 1 | 11 |  | exact | 0.15 |  |
| 4 | QAOA-w | 1 | 56 |  | saturated | 0.16 |  |
| 6 | PX+-u | 7 | 132 |  | saturated | 0.46 |  |
| 6 | PX+-w | 7 | 132 |  | saturated | 0.52 |  |
| 6 | PX-u | 6 | 132 |  | saturated | 0.62 |  |
| 6 | PX-w | 6 | 132 |  | saturated | 0.56 |  |
| 6 | QAOA-u | 1 | 17 |  | exact | 0.18 |  |
| 6 | QAOA-w | 1 | 132 |  | saturated | 0.72 |  |
| 8 | PX+-u | 9 | 240 |  | saturated | 0.31 |  |
| 8 | PX+-w | 9 | 240 |  | saturated | 0.25 |  |
| 8 | PX-u | 8 | 240 |  | saturated | 0.33 |  |
| 8 | PX-w | 8 | 240 |  | saturated | 0.45 |  |
| 8 | QAOA-u | 1 | 23 |  | exact | 0.15 |  |
| 8 | QAOA-w | 1 | 240 |  | saturated | 0.21 |  |
| 10 | PX+-u | 11 | 380 |  | saturated | 0.77 |  |
| 10 | PX+-w | 11 | 380 |  | saturated | 0.43 |  |
| 10 | PX-u | 10 | 380 |  | saturated | 0.38 |  |
| 10 | PX-w | 10 | 380 |  | saturated | 0.46 |  |
| 10 | QAOA-u | 1 | 29 |  | exact | 0.16 |  |
| 10 | QAOA-w | 1 | 380 |  | saturated | 0.35 |  |
| 12 | PX+-u | 13 | 552 |  | saturated | 0.48 |  |
| 12 | PX+-w | 13 | 552 |  | saturated | 0.57 |  |
| 12 | PX-u | 12 | 552 |  | saturated | 0.68 |  |
| 12 | PX-w | 12 | 552 |  | saturated | 0.52 |  |
| 12 | QAOA-u | 1 | 35 |  | exact | 0.18 |  |
| 12 | QAOA-w | 1 | 552 |  | saturated | 0.47 |  |

## path

| size | set | pool | dim | sectors / block | status | s | ref |
|---|---|---|---|---|---|---|---|
| 4 | PX+-u | 5 | 28 |  | saturated | 0.14 |  |
| 4 | PX+-w | 5 | 28 |  | saturated | 0.17 |  |
| 4 | PX-u | 4 | 28 |  | saturated | 0.19 |  |
| 4 | PX-w | 4 | 28 |  | saturated | 0.2 |  |
| 4 | QAOA-u | 1 | 16 |  | exact | 0.21 |  |
| 4 | QAOA-w | 1 | 28 |  | saturated | 0.14 |  |
| 6 | PX+-u | 7 | 66 |  | saturated | 0.31 |  |
| 6 | PX+-w | 7 | 66 |  | saturated | 0.27 |  |
| 6 | PX-u | 6 | 66 |  | saturated | 0.27 |  |
| 6 | PX-w | 6 | 66 |  | saturated | 0.29 |  |
| 6 | QAOA-u | 1 | 36 |  | exact | 0.19 |  |
| 6 | QAOA-w | 1 | 66 |  | saturated | 0.39 |  |
| 8 | PX+-u | 9 | 120 |  | saturated | 0.19 |  |
| 8 | PX+-w | 9 | 120 |  | saturated | 0.19 |  |
| 8 | PX-u | 8 | 120 |  | saturated | 0.26 |  |
| 8 | PX-w | 8 | 120 |  | saturated | 0.21 |  |
| 8 | QAOA-u | 1 | 64 |  | exact | 0.22 |  |
| 8 | QAOA-w | 1 | 120 |  | saturated | 0.19 |  |
| 10 | PX+-u | 11 | 190 |  | saturated | 0.32 |  |
| 10 | PX+-w | 11 | 190 |  | saturated | 0.29 |  |
| 10 | PX-u | 10 | 190 |  | saturated | 0.28 |  |
| 10 | PX-w | 10 | 190 |  | saturated | 0.39 |  |
| 10 | QAOA-u | 1 | 100 |  | exact | 0.19 |  |
| 10 | QAOA-w | 1 | 190 |  | saturated | 0.23 |  |
| 12 | PX+-u | 13 | 276 |  | saturated | 0.29 |  |
| 12 | PX+-w | 13 | 276 |  | saturated | 0.39 |  |
| 12 | PX-u | 12 | 276 |  | saturated | 0.29 |  |
| 12 | PX-w | 12 | 276 |  | saturated | 0.42 |  |
| 12 | QAOA-u | 1 | 144 |  | exact | 0.22 |  |
| 12 | QAOA-w | 1 | 276 |  | saturated | 0.3 |  |

## maxcut

| size | set | pool | dim | sectors / block | status | s | ref |
|---|---|---|---|---|---|---|---|
| 6 | K33: HC + first 8 ADAPT ops | 8 | 496 |  | exact | 1.09 |  |
| 6 | K33: HC + multi_qubit pool | 149 | 4095 |  | saturated | 14.05 |  |
| 6 | K33: QAOA | 1 | 1056 |  | exact | 26.7 |  |
| 6 | prism: HC + first 8 ADAPT ops | 8 | 510 |  | exact | 1.18 |  |
| 6 | prism: HC + multi_qubit pool | 149 | 4095 |  | saturated | 11.3 |  |
| 6 | prism: QAOA | 1 | 2046 |  | saturated | 49.41 |  |

## molecule

| size | set | pool | dim | sectors / block | status | s | ref |
|---|---|---|---|---|---|---|---|
| 4 | H2 0.74 fermionic | 3 | 6 | block_size=4, block=6 | saturated | 0.27 |  |
| 4 | H2 0.74 qubit | 12 | 24 | block_size=4, block=6 | exact | 0.24 |  |
| 8 | H4 0.75 fermionic | 26 | 630 | block_size=36, block=630 | saturated | 26.93 |  |
| 8 | H4 0.75 qubit | 160 | 8064 | block_size=64, block=2016 | exact | 3.27 |  |
| 8 | H4 1.0 fermionic | 26 | 630 | block_size=36, block=630 | saturated | 27.42 |  |
| 8 | H4 1.0 qubit | 160 | 8064 | block_size=64, block=2016 | exact | 2.81 |  |
| 8 | H4 1.5 fermionic | 26 | 630 | block_size=36, block=630 | saturated | 21.42 |  |
| 8 | H4 1.5 qubit | 160 | 8064 | block_size=64, block=2016 | exact | 2.55 |  |
| 8 | H4 2.0 fermionic | 26 | 630 | block_size=36, block=630 | saturated | 22.62 |  |
| 8 | H4 2.0 qubit | 160 | 8064 | block_size=64, block=2016 | exact | 2.97 |  |
| 10 | LiH 1.2 fermionic | 24 | 300 | block_size=25, block=300 | saturated | 26.79 |  |
| 10 | LiH 1.2 qubit | 144 | 130560 | block_size=256, block=32640 | exact | 35.9 |  |
| 10 | LiH 1.57 fermionic | 24 | 300 | block_size=25, block=300 | saturated | 24.07 |  |
| 10 | LiH 1.57 qubit | 144 | 130560 | block_size=256, block=32640 | exact | 37.64 |  |
| 10 | LiH 2.4 fermionic | 24 | 300 | block_size=25, block=300 | saturated | 28.15 |  |
| 10 | LiH 2.4 qubit | 144 | 130560 | block_size=256, block=32640 | exact | 46.4 |  |
| 10 | LiH 3.2 fermionic | 24 | 300 | block_size=25, block=300 | saturated | 23.24 |  |
| 10 | LiH 3.2 qubit | 144 | 130560 | block_size=256, block=32640 | exact | 35.41 |  |

