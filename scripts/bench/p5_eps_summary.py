"""Summary of probe P5 (configs/probe/p5_eps.yaml): city vs position pool on the feasible TSP, per ADAPT-QAOA stop
setting, with random ADAPT as the control.

Per instance the cost is the measurement budget at the first step that reaches the target (final.first_hit.budget);
a run that never reaches it counts as "not reached". Random ADAPT: median over its 3 seeds per instance.
Paired comparison per instance: ratio = budget(pos) / budget(city); sign counts and a Wilcoxon signed-rank test on
log ratios (instances where both pools reached the target).

Usage: python scripts/bench/p5_eps_summary.py [--dir results/probe/p5_eps] [--out reports/generated/p5_eps_summary.md]
"""

import argparse
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _env import header  # noqa: E402


def variant(run):
    p = run["method"]["params"]
    if run["method"]["name"] == "random_adapt":
        return "random ADAPT"
    eps = p.get("eps")
    return f"ADAPT-QAOA eps={eps:g} g0={p.get('gamma0'):g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/probe/p5_eps")
    ap.add_argument("--out", default="reports/generated/p5_eps_summary.md")
    a = ap.parse_args()
    header("p5_eps_summary")
    from scipy.stats import wilcoxon

    from hpcqc.paths import resolve

    cell = defaultdict(list)  # (variant, cities, seed, pool) -> [first-hit budget or None]
    step0 = defaultdict(int)
    nrun = defaultdict(int)
    for f in sorted(f for d in a.dir.split(",") for f in glob.glob(os.path.join(str(resolve(d)), "*.json"))):
        r = json.load(open(f))
        m = re.search(r"cities(\d+)_encodingfeasible_seed(\d+)", r["run_id"])
        c, s = int(m.group(1)), int(m.group(2))
        v, pool = variant(r), r["method"]["params"]["pool"]
        fh = r["final"].get("first_hit")
        cell[(v, c, s, pool)].append(fh["budget"] if fh else None)
        nrun[(v, c, pool)] += 1
        step0[(v, c, pool)] += r["final"]["steps"] == 0
    L = ["# Probe P5: city vs position pool on the feasible TSP, by stop setting", "",
         "Budget = measurement units at the first step that reaches the target (P(optimal tour) >= 0.5).",
         "Random ADAPT: median over 3 seeds per instance (an instance counts as reached if the median exists).", "",
         "| method | cities | instances | step-0 stops city / pos | reached city / pos | median budget city | "
         "median budget pos | pos/city ratio, median [min, max] | city cheaper | Wilcoxon p |",
         "|" + "---|" * 10]  # fmt: skip
    variants = sorted({k[0] for k in cell})
    for v in variants:
        for c in sorted({k[1] for k in cell if k[0] == v}):
            seeds = sorted({k[2] for k in cell if k[0] == v and k[1] == c})

            def cost(pool, s, v=v, c=c):
                xs = cell[(v, c, s, pool)]
                ok = [x for x in xs if x is not None]
                return st.median(ok) if len(ok) * 2 > len(xs) else None

            bc = {s: cost("city", s) for s in seeds}
            bp = {s: cost("pos", s) for s in seeds}
            both = [s for s in seeds if bc[s] is not None and bp[s] is not None]
            at_start = sum(bc[s] == 0 and bp[s] == 0 for s in both)  # target already met by the start state
            ratios = [bp[s] / bc[s] for s in both if bc[s] > 0 and bp[s] > 0]
            import math

            lr = [math.log(x) for x in ratios]
            p = wilcoxon(lr).pvalue if len(lr) >= 5 and any(lr) else float("nan")
            rc = sum(bc[s] is not None for s in seeds)
            rp = sum(bp[s] is not None for s in seeds)
            mc = st.median([bc[s] for s in seeds if bc[s] is not None]) if rc else None
            mp = st.median([bp[s] for s in seeds if bp[s] is not None]) if rp else None
            rat = f"{st.median(ratios):.2f} [{min(ratios):.2f}, {max(ratios):.2f}]" if ratios else "-"
            L.append(
                f"| {v} | {c} | {len(seeds)} | {step0[(v, c, 'city')]} / {step0[(v, c, 'pos')]} | {rc} / {rp} | "
                f"{mc if mc is None else round(mc)} | {mp if mp is None else round(mp)} | {rat} | "
                f"{sum(x > 1 for x in ratios)} of {len(ratios)}" + (f" ({at_start} met at start)" if at_start else "")
                + f" | {p:.3g} |"
            )
    out = str(resolve(a.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
