"""Summary of probe P6 (configs/probe/p6_selection.yaml): does gradient selection compensate for a larger pool?

Per instance the cost is the budget at the first step that reaches the target (final.first_hit.budget); random
ADAPT: median over its 3 seeds (an instance counts as reached if more than half of its seeds reach it).
Pool pairs are compared per instance: ratio = budget(second pool) / budget(first pool), Wilcoxon signed-rank on the
log ratios where both reached the target.

Usage: python scripts/bench/p6_selection_summary.py [--dir results/probe/p6_selection]
       [--out reports/generated/p6_selection_summary.md]
"""

import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _env import header  # noqa: E402

PAIRS = {"maxcut": [("x_single", "multi_qubit"), ("x_plus", "x_single"), ("x_plus", "multi_qubit")],
         "H4": [("fermionic", "qubit")]}  # fmt: skip


def family_instance(run_id):
    m = re.search(r"maxcut_n(\d+)_seed(\d+)", run_id)
    if m:
        return f"MaxCut-{m.group(1)}", int(m.group(2)), "maxcut"
    m = re.search(r"molecule_H4_bond([\d.]+)", run_id)
    return "H4", float(m.group(1)), "H4"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/probe/p6_selection")
    ap.add_argument("--out", default="reports/generated/p6_selection_summary.md")
    a = ap.parse_args()
    header("p6_selection_summary")
    from scipy.stats import wilcoxon

    from hpcqc.paths import resolve

    cell = defaultdict(list)
    fam_of = {}
    for f in sorted(glob.glob(os.path.join(str(resolve(a.dir)), "*.json"))):
        r = json.load(open(f))
        fam, inst, kind = family_instance(r["run_id"])
        fam_of[fam] = kind
        sel = "random" if r["method"]["name"] == "random_adapt" else "gradient"
        fh = r["final"].get("first_hit")
        cell[(fam, sel, r["method"]["params"]["pool"], inst)].append(fh["budget"] if fh else None)

    def cost(key):
        xs = cell.get(key, [])
        ok = [x for x in xs if x is not None]
        return st.median(ok) if xs and len(ok) * 2 > len(xs) else None

    L = ["# Probe P6: does gradient selection compensate for a larger pool?", "",
         "Budget at the first step that reaches the target; random ADAPT: median over 3 seeds per instance.", "",
         "## Per pool", "", "| problem | selection | pool | reached | median budget |",
         "|---|---|---|---|---|"]  # fmt: skip
    for fam in sorted(fam_of):
        for sel in ("gradient", "random"):
            pools = sorted({k[2] for k in cell if k[0] == fam and k[1] == sel})
            for pool in pools:
                insts = sorted({k[3] for k in cell if k[0] == fam and k[1] == sel and k[2] == pool})
                cs = [cost((fam, sel, pool, i)) for i in insts]
                ok = [c for c in cs if c is not None]
                L.append(f"| {fam} | {sel} | {pool} | {len(ok)} of {len(cs)} | {round(st.median(ok)) if ok else '-'} |")
    L += ["", "## Pool pairs (ratio = second / first; > 1 means the first pool is cheaper)", "",
          "| problem | selection | first | second | instances (both reached) | median ratio [min, max] | "
          "first cheaper | Wilcoxon p |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for fam in sorted(fam_of):
        for sel in ("gradient", "random"):
            for p1, p2 in PAIRS[fam_of[fam]]:
                insts = sorted({k[3] for k in cell if k[0] == fam and k[1] == sel and k[2] == p1})
                rs = []
                for i in insts:
                    c1, c2 = cost((fam, sel, p1, i)), cost((fam, sel, p2, i))
                    if c1 and c2:
                        rs.append(c2 / c1)
                if not rs:
                    L.append(f"| {fam} | {sel} | {p1} | {p2} | 0 | - | - | - |")
                    continue
                lr = [math.log(x) for x in rs]
                p = wilcoxon(lr).pvalue if len(lr) >= 5 and any(lr) else float("nan")
                L.append(
                    f"| {fam} | {sel} | {p1} | {p2} | {len(rs)} | {st.median(rs):.2f} [{min(rs):.2f}, {max(rs):.2f}]"
                    f" | {sum(x > 1 for x in rs)} of {len(rs)} | {p:.3g} |"
                )
    out = str(resolve(a.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
