"""Does the Lie-algebraic variance predict the budget ratio of random growth? (FINDINGS 3.8 / 3.11)

Hypothesis (derived, then tested): random ADAPT appends a random pool operator plus a cost layer per step, so its
circuit drifts toward the deep random ensemble of the pool's group. There the gradient variance is fixed by the
algebra (Ragone et al. 2024, Theorem 1; hpcqc.diagnostics.lie_variance), and the optimiser's work should scale with
1 / variance. Prediction per instance: budget(pos) / budget(city) ~ Var_grad(city) / Var_grad(pos).
Gradient-selected growth stays shallow (below L*, FINDINGS 3.2), so no such relation is expected there.

Step 1 (`predict`): for each feasible-TSP instance of P5 and pool in {city, pos}, the exact algebra (GF(p)) and the
deep-circuit prediction (var_loss, normalised mean gradient variance var_grad_norm). One JSON line per case.
Step 2 (`compare`): pairs the predictions with the measured P5 budgets (first-hit budget; random ADAPT median of 3
seeds) and reports per-instance ratios and, per size, the predicted ratio against the median measured ratio. (An
earlier version also printed Spearman correlations; they were dropped because the prediction is nearly constant
within a size, so a pooled correlation only reflects the size steps.)

Usage:
    python scripts/bench/p5_variance_prediction.py predict --cities 4,5 --seeds 1090-1099 --out <file.jsonl>
    python scripts/bench/p5_variance_prediction.py compare --pred <file.jsonl>[,<file.jsonl>...]
        [--runs results/probe/p5_eps] [--md reports/generated/p5_variance_prediction.md]
"""

import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _env import header  # noqa: E402


def _seeds(s):
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in s.split(",")]


def predict(a):
    from ragone_check import analyse

    with open(a.out, "a") as f:
        for c in [int(x) for x in a.cities.split(",")]:
            for sd in _seeds(a.seeds):
                for pool in ("city", "pos"):
                    spec = {"type": "tsp", "encoding": "feasible", "cities": c, "seed": sd}
                    t0 = time.time()
                    try:
                        r = analyse(spec, pool, [], 0, a.cap)
                        p = r.get("prediction") or {}
                        row = {
                            "cities": c,
                            "seed": sd,
                            "pool": pool,
                            "dim": r.get("dim_exact"),
                            "dim_status": r.get("dim_status"),
                            "sectors": r.get("sectors"),
                            "dim_sector": r.get("dim_sector"),
                            "var_loss": p.get("var_loss"),
                            "var_grad": p.get("var_grad"),
                            "var_grad_norm": p.get("var_grad_norm"),
                            "notes": p.get("notes"),
                            "seconds": round(time.time() - t0, 1),
                        }
                    except Exception as e:  # noqa: BLE001
                        row = {"cities": c, "seed": sd, "pool": pool, "error": repr(e)[:300]}
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    print(json.dumps({k: row.get(k) for k in ("cities", "seed", "pool", "dim", "var_grad_norm",
                                                              "seconds", "error")}), flush=True)  # fmt: skip


def measured(runs_dir):
    from hpcqc.paths import resolve

    cell = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(str(resolve(runs_dir)), "*.json"))):
        r = json.load(open(f))
        m = re.search(r"cities(\d+)_encodingfeasible_seed(\d+)", r["run_id"])
        c, s = int(m.group(1)), int(m.group(2))
        p = r["method"]["params"]
        if r["method"]["name"] == "random_adapt":
            sel = "random"
        elif p.get("eps") == 1e-5:
            sel = "gradient"
        else:
            continue
        fh = r["final"].get("first_hit")
        cell[(sel, c, s, p["pool"])].append(fh["budget"] if fh else None)
    out = {}
    for k, xs in cell.items():
        ok = [x for x in xs if x is not None]
        out[k] = st.median(ok) if len(ok) * 2 > len(xs) else None
    return out


def compare(a):
    pred = {}
    for fn in a.pred.split(","):
        for line in open(fn):
            r = json.loads(line)
            if r.get("var_grad_norm"):
                pred[(r["cities"], r["seed"], r["pool"])] = r
    meas = measured(a.runs)
    L = ["# Does the algebra predict the budget ratio of random growth?", "",
         "Predicted ratio = Var_grad(city) / Var_grad(pos) (deep-circuit, normalised mean gradient variance from the",
         "exact algebra). Measured ratio = budget(pos) / budget(city) at the first step that reaches the target.",
         "Values > 1 favour the city pool.", "",
         "| cities | seed | dim city / pos | predicted | measured, random | measured, gradient |",
         "|---|---|---|---|---|---|"]  # fmt: skip
    rows = defaultdict(list)
    for (c, s) in sorted({(k[0], k[1]) for k in pred}):
        pc, pp = pred.get((c, s, "city")), pred.get((c, s, "pos"))
        if not (pc and pp):
            continue
        R = pc["var_grad_norm"] / pp["var_grad_norm"]
        mm = {}
        for sel in ("random", "gradient"):
            bc, bp = meas.get((sel, c, s, "city")), meas.get((sel, c, s, "pos"))
            mm[sel] = bp / bc if bc and bp else None
            if mm[sel]:
                rows[(sel, c)].append((R, mm[sel]))
                rows[(sel, "all")].append((R, mm[sel]))
        cells = " | ".join("-" if mm[x] is None else f"{mm[x]:.2f}" for x in ("random", "gradient"))
        L.append(f"| {c} | {s} | {pc['dim']} / {pp['dim']} | {R:.2f} | {cells} |")
    # The prediction depends only on the algebra and the start state, which are the same for every generic instance
    # of a size: it is (nearly) constant within a size, so a within-size rank correlation carries no information and
    # a pooled one only reflects the size steps. Compare per size: predicted ratio vs the median measured ratio.
    L += ["", "The prediction is (nearly) the same for every instance of a size (same algebra), so it is compared",
          "per size with the median measured ratio; rank correlations would only reflect the size steps.", "",
          "| selection | cities | instances | predicted | measured median [IQR] | log2(measured median / predicted) |",
          "|---|---|---|---|---|---|"]  # fmt: skip
    summary = {}
    for (sel, c), xs in sorted(rows.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        if c == "all" or not xs:
            continue
        pr_ = st.median(x for x, _ in xs)
        ms = sorted(y for _, y in xs)
        med = st.median(ms)
        q = (ms[len(ms) // 4], ms[(3 * len(ms)) // 4]) if len(ms) >= 4 else (ms[0], ms[-1])
        dev = math.log2(med / pr_)
        summary[f"{sel}-{c}"] = {"n": len(xs), "predicted": pr_, "measured_median": med, "log2_dev": dev}
        L.append(f"| {sel} | {c} | {len(xs)} | {pr_:.2f} | {med:.2f} [{q[0]:.2f}, {q[1]:.2f}] | {dev:+.2f} |")
    out = a.md
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(L) + "\n")
    json.dump(summary, open(out.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("predict")
    p1.add_argument("--cities", default="4,5")
    p1.add_argument("--seeds", default="1090-1099")
    p1.add_argument("--cap", type=float, default=3600)
    p1.add_argument("--out", required=True)
    p2 = sub.add_parser("compare")
    p2.add_argument("--pred", required=True)
    p2.add_argument("--runs", default="results/probe/p5_eps")
    p2.add_argument("--md", default="reports/generated/p5_variance_prediction.md")
    a = ap.parse_args()
    header(f"p5_variance_prediction {a.cmd}")
    predict(a) if a.cmd == "predict" else compare(a)


if __name__ == "__main__":
    main()
