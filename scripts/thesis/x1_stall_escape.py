"""Exploratory: ADAPT-QAOA with vs without stall_escape = energy (FINDINGS 12-13). Budget view as in E1
(steps with budget <= B, best state so far, AUC of best r, cost to r >= 0.95). Paired Wilcoxon per n.

Usage: python scripts/thesis/x1_stall_escape.py [result dir]   (default results/thesis/x1_stall_escape_calib)
"""

import glob
import json
import os
import sys

import _env
import numpy as np
import stats as S


def per_run(d):
    B = d["budget_B"]
    st = [s for s in d["steps"] if s["budget"] <= B]
    bud = np.array([s["budget"] for s in st], float)
    r = np.maximum.accumulate([s["metrics"]["r"] for s in st])
    auc = float(np.sum(r * np.diff(np.append(bud, B))) / B)
    hit = next((s["budget"] for s in st if s["metrics"]["r"] >= 0.95 - 1e-6), B)
    esc = sum(1 for s in st if "stall_escape" in str(s.get("extra") or ""))
    return dict(r=float(r[-1]), auc=auc, cost=hit, escapes=esc, layers=st[-1]["n_layers"])


def main():
    rd = sys.argv[1] if len(sys.argv) > 1 else os.path.join(_env.RESULTS, "x1_stall_escape_calib")
    R = {}
    for f in glob.glob(os.path.join(rd, "*.json")):
        d = json.load(open(f))
        arm = "escape" if d["method"]["params"].get("stall_escape") else "base"
        R[(d["problem_spec"]["n"], d["problem_spec"]["seed"], arm)] = per_run(d)
    L = [f"# Stall escape vs base ADAPT-QAOA ({os.path.relpath(rd, _env.ROOT)})", "",
         "| n | metric | base median | escape median | median diff [95 % CI] | n (≠0) | p | escapes / run |",
         "|---|---|---|---|---|---|---|---|"]
    for n in sorted({k[0] for k in R}):
        seeds = sorted({k[1] for k in R if k[0] == n and (n, k[1], "base") in R and (n, k[1], "escape") in R})
        for m in ("r", "auc", "cost"):
            a = np.array([R[(n, s, "escape")][m] for s in seeds])
            b = np.array([R[(n, s, "base")][m] for s in seeds])
            p, nz = S.wilcoxon(a, b)
            md, lo, hi = S.boot_median_diff(a, b)
            esc = np.median([R[(n, s, "escape")]["escapes"] for s in seeds])
            L.append(f"| {n} | {m} | {np.median(b):.4g} | {np.median(a):.4g} | {md:.3g} [{lo:.3g}, {hi:.3g}] | "
                     f"{len(seeds)} ({nz}) | {p:.3g} | {esc:.0f} |")
    L += ["", "Per instance (r at B): " + "; ".join(
        f"n={n} s={s}: {R[(n, s, 'base')]['r']:.3f} -> {R[(n, s, 'escape')]['r']:.3f}"
        for (n, s, a) in sorted(R) if a == "base" and (n, s, "escape") in R)]
    out = os.path.join(_env.GEN, os.path.basename(rd.rstrip("/")) + ".md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
