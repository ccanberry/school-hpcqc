"""H2 (a), pre-registered: constraint-preserving vs penalty TSP on the same 4- and 5-city test instances.

The preserving arms (ADAPT-QAOA city pool, H_M-QAOA; feasible-subspace row) are compared with penalty QAOA (qubit
row). Metric: cost to target. A run that does not reach the target is censored at the larger B, the qubit row's B,
which is the worst value for the preserving arms. The unit is the instance: median over seeds first, then a paired
Wilcoxon test with Holm over the four comparisons. Feasibility is reported alongside.

Usage: python scripts/thesis/e1_h2a.py     (after e1_analyze.py, which writes reports/thesis/e1_runs.csv)
Output: reports/thesis/e1_h2a.md
"""

import os

import _env
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PRESERVING = ("ADAPT city", "QAOA H_M")
REF = "QAOA penalty"


def holm(ps):
    order, m, run, out = np.argsort(ps), len(ps), 0.0, [0.0] * len(ps)
    for k, i in enumerate(order):
        run = max(run, min(1.0, (m - k) * ps[i]))
        out[i] = run
    return out


def per_instance(d, row, n, arm, cap):
    x = d[(d.row == row) & (d["size"] == n) & (d.arm == arm)].copy()
    x["c"] = np.where(x.reached.astype(bool), x.cost, cap)
    return x.groupby("instance").agg(c=("c", "median"), feas=("feas", "median"), reached=("reached", "mean"))


def main():
    d = pd.read_csv(os.path.join(_env.GEN, "e1_runs.csv"))
    rows = []
    for n in (4, 5):
        cap = d[(d.row == "tsp_qubit") & (d["size"] == n)].B.max()
        ref = per_instance(d, "tsp_qubit", n, REF, cap)
        for arm in PRESERVING:
            a = per_instance(d, "tsp_feasible", n, arm, cap).loc[ref.index]
            diff = a.c - ref.c
            rows.append(dict(n=n, arm=arm, cost=np.median(a.c), cost_ref=np.median(ref.c), diff=np.median(diff),
                             cheaper=int((diff < 0).sum()), inst=len(diff), p=wilcoxon(a.c, ref.c).pvalue,
                             feas=a.feas.median(), feas_ref=ref.feas.median(), reached=a.reached.mean(),
                             reached_ref=ref.reached.mean(), cap=cap))
    for r, h in zip(rows, holm([r["p"] for r in rows])):
        r["holm"] = h
    L = ["# E1 H2 (a): constraint-preserving vs penalty TSP (pre-registered)", "",
         "Cost to target on the same instances; not reached = censored at the qubit row's B (worst case for the "
         "preserving arms). Instance = unit (median over seeds), paired Wilcoxon, Holm over the four comparisons.", "",
         "| cities | preserving arm | cost (median) | penalty QAOA cost | median diff | preserving cheaper | p | "
         "p Holm | feasibility | penalty feasibility | reached | penalty reached |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['n']} | {r['arm']} | {r['cost']:.0f} | {r['cost_ref']:.0f} | {r['diff']:.0f} | "
                 f"{r['cheaper']}/{r['inst']} | {r['p']:.4f} | {r['holm']:.4f} | {r['feas']:.3f} | "
                 f"{r['feas_ref']:.3f} | {r['reached']:.0%} | {r['reached_ref']:.0%} |")
    path = os.path.join(_env.GEN, "e1_h2a.md")
    open(path, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
