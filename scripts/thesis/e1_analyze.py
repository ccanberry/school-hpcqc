"""E1 analysis (spec 10 E1, 12, 13; pre-registered in reports/thesis/PREREGISTRATION.md section 4).

Reads results/thesis/e1_{maxcut,tsp_feasible,tsp_qubit}/*.json. Writes reports/thesis/e1_results.{md,json} and
reports/thesis/e1_runs.csv (one row per run, both views) for the figures.

Budget view (primary): steps with cumulative budget <= B. Final state = lowest-energy valid step ("best state so
far"). Anytime curve = best quality so far against budget; AUC = its integral over [0, B] / B, the last value held
to B. Cost to target = budget of the first valid step meeting the target (MaxCut r >= 0.95, TSP P_1% >= 0.5), else
censored. Spec-stop view (ADAPT-type arms): the run is cut at the first scan with max|g| < 1e-3 (Geo: max|nu|);
the state is the one that scan was made on.
"""

import glob
import json
import math
import os
from collections import defaultdict

import _env
import numpy as np
import pandas as pd
import stats as S

EPS = 1e-3
ROWS = {"e1_maxcut": "maxcut", "e1_tsp_feasible": "tsp_feasible", "e1_tsp_qubit": "tsp_qubit"}


def arm_name(d):
    m, ps = d["method"], d["problem_spec"]
    name, pool = m["name"], m["params"].get("pool")
    enc = ps.get("encoding")
    suffix = f" {pool}" if (enc == "feasible" and pool) else ""
    base = {
        "qaoa_layerwise": {"feasible": "QAOA H_M", "onehot_penalty": "QAOA penalty", "onehot_ring_xy": "QAOA ring-XY"
                           }.get(enc, "QAOA"),
        "adapt_qaoa": "ADAPT",
        "random_adapt": "Random",
        "geo_adapt_diag": "Geo-diag",
        "geo_adapt_spec": "Geo-full",
        "pruned_adapt_spec": "ADAPT+prune",
        "falqon": "FALQON" + (" penalty" if enc == "onehot_penalty" else ""),
    }[name]
    return base + (suffix if name not in ("qaoa_layerwise", "falqon") else "")


def quality_key(ps):
    return "r" if ps["type"] == "maxcut" else "p1"


TOL = 1e-6  # revision (PREREGISTRATION amendment A1): P_1% = 0.5 exactly by symmetry is computed as 0.4999999999


def target(ps, m):
    return m.get("r", 0) >= 0.95 - TOL if ps["type"] == "maxcut" else m.get("p1", 0) >= 0.5 - TOL


def per_run(d):
    ps, B = d["problem_spec"], d["budget_B"]
    qk = quality_key(ps)
    st = [s for s in d["steps"] if s["budget"] <= B]
    bud = np.array([s["budget"] for s in st], float)
    q = np.array([s["metrics"].get(qk, 0.0) for s in st], float)
    E = np.array([s["E"] for s in st], float)
    best_q = np.maximum.accumulate(q)
    edges = np.append(bud, B)
    auc = float(np.sum(best_q * np.diff(edges)) / B)
    kE = int(np.argmin(E))
    fin = st[kE]
    hit = next((s for s in st if target(ps, s["metrics"])), None)
    rec = dict(
        row=None, size=ps.get("n") or ps.get("cities"), instance=ps.get("seed"), arm=arm_name(d),
        seed=d["method"]["params"].get("seed", d["method"]["params"].get("init_seed", 0)), B=B,
        q=fin["metrics"].get(qk), p_opt=fin["metrics"].get("p_opt"), feas=fin["metrics"].get("feas"),
        r=fin["metrics"].get("r"), auc=auc, reached=hit is not None, cost=hit["budget"] if hit else math.inf,
        layers=fin.get("n_layers", fin["step"]), params=fin.get("n_params"), cnots=fin.get("cnots"),
        steps=len(d["steps"]) - 1, stop=d["final"]["stop_reason"], wall=d["final"].get("wall_s"),
        curve=list(zip(bud.tolist(), best_q.tolist())),
        fcurve=[[b, s["metrics"].get("feas")] for b, s in zip(bud.tolist(), st)] if ps["type"] != "maxcut" else None,
    )
    # spec-stop view (ADAPT-type arms with a scan)
    name = d["method"]["name"]
    if name in ("adapt_qaoa", "pruned_adapt_spec", "geo_adapt_diag", "geo_adapt_spec"):
        cut = None
        for k in range(1, len(st)):
            sel = st[k].get("selection") or {}
            if not sel:
                continue
            val = abs(sel["top"][0][1]) if name.startswith("geo") else sel.get("max_grad", math.inf)
            if val < EPS:
                cut = k - 1
                break
        s2 = st[: (cut + 1)] if cut is not None else st
        k2 = int(np.argmin([s["E"] for s in s2]))
        rec.update(spec_stopped=cut is not None, spec_step=(cut if cut is not None else len(st) - 1),
                   spec_q=s2[k2]["metrics"].get(qk), spec_budget=s2[-1]["budget"],
                   spec_reached=any(target(ps, s["metrics"]) for s in s2))
    return rec


def load():
    recs = []
    for d_, row in ROWS.items():
        for f in sorted(glob.glob(os.path.join(_env.RESULTS, d_, "*.json"))):
            d = json.load(open(f))
            r = per_run(d)
            r["row"] = row
            recs.append(r)
    return pd.DataFrame(recs)


def instance_table(df):
    """median over seeds per (row, size, arm, instance)."""
    num = ["q", "p_opt", "feas", "r", "auc", "cost", "layers", "params", "cnots", "steps"]
    g = df.groupby(["row", "size", "arm", "instance"])
    out = g[num].median()
    out["reached"] = g["reached"].mean()
    out["B"] = g["B"].first()
    out["cost_c"] = np.minimum(out["cost"], out["B"])  # censored at B (pre-registration section 4)
    return out.reset_index()


REF = {"maxcut": "ADAPT", "tsp_feasible": "QAOA H_M", "tsp_qubit": "QAOA penalty"}


def summarise(inst):
    res = defaultdict(dict)
    for (row, size), g in inst.groupby(["row", "size"]):
        B = None
        arms = sorted(g["arm"].unique())
        tab = {}
        for a in arms:
            x = g[g["arm"] == a]
            cost = x["cost"].replace(math.inf, np.nan)
            tab[a] = dict(
                n=len(x), q=S.med_iqr(x["q"]), p_opt=S.med_iqr(x["p_opt"]), auc=S.med_iqr(x["auc"]),
                feas=S.med_iqr(x["feas"]) if row != "maxcut" else None, r=S.med_iqr(x["r"]),
                reached=float((x["reached"] >= 0.5).mean()), cost_reached=S.med_iqr(cost.dropna()),
                layers=S.med_iqr(x["layers"]), params=S.med_iqr(x["params"]), cnots=S.med_iqr(x["cnots"]))
        ref = REF[row]
        comps = []
        if ref in arms:
            base = g[g["arm"] == ref].set_index("instance")
            for metric in ("auc", "q", "cost_c"):
                ps, rows_ = [], []
                for a in arms:
                    if a == ref:
                        continue
                    other = g[g["arm"] == a].set_index("instance")
                    common = base.index.intersection(other.index)
                    p, nz = S.wilcoxon(other.loc[common, metric], base.loc[common, metric])
                    md, lo, hi = S.boot_median_diff(other.loc[common, metric], base.loc[common, metric])
                    rows_.append(dict(arm=a, vs=ref, metric=metric, n=len(common), n_nonzero=nz, p=p, diff=md,
                                      lo=lo, hi=hi))
                    ps.append(p)
                for r_, padj in zip(rows_, S.holm(ps)):
                    r_["p_holm"] = padj
                comps += rows_
        res[f"{row}:{size}"] = dict(table=tab, comparisons=comps, B=B)
    return res


def h3(inst):
    """ADAPT vs Random at equal B and pool, AUC; Holm within each problem row."""
    out = []
    pairs = [("maxcut", "ADAPT", "Random")] + [("tsp_feasible", f"ADAPT {p}", f"Random {p}") for p in ("city", "pos")]
    by_row = defaultdict(list)
    for row, a, b in pairs:
        for size, g in inst[inst["row"] == row].groupby("size"):
            A = g[g["arm"] == a].set_index("instance")["auc"]
            R = g[g["arm"] == b].set_index("instance")["auc"]
            common = A.index.intersection(R.index)
            if not len(common):
                continue
            p, nz = S.wilcoxon(A[common], R[common])
            md, lo, hi = S.boot_median_diff(A[common], R[common])
            by_row[row].append(dict(row=row, size=size, a=a, b=b, n=len(common), p=p, diff=md, lo=lo, hi=hi))
    for rs in by_row.values():
        for r_, padj in zip(rs, S.holm([r_["p"] for r_ in rs])):
            r_["p_holm"] = padj
            out.append(r_)
    return out


H1_METRICS = [("q", max), ("auc", max), ("cost_c", min), ("cnots", min), ("params", min)]


def h1(inst):
    """Descriptive: which arm has the best median per metric x row x size (ties listed)."""
    out = []
    for (row, size), g in inst.groupby(["row", "size"]):
        med = g.groupby("arm")[[m for m, _ in H1_METRICS]].median()
        rec = dict(row=row, size=int(size))
        for m, f in H1_METRICS:
            col = med[m].dropna()
            if not len(col):
                rec[m] = "-"
                continue
            best = f(col)
            rec[m] = ", ".join(sorted(col.index[np.isclose(col, best, rtol=1e-9, atol=1e-12)]))
        out.append(rec)
    return out


def spec_stop(df):
    x = df[df["spec_q"].notna()] if "spec_q" in df else df.iloc[0:0]
    out = []
    for (row, size, arm), g in x.groupby(["row", "size", "arm"]):
        out.append(dict(row=row, size=size, arm=arm, n=len(g), stopped=float(g["spec_stopped"].mean()),
                        step=float(g["spec_step"].median()), q_spec=float(g["spec_q"].median()),
                        q_budget=float(g["q"].median()), reached_spec=float(g["spec_reached"].mean()),
                        reached_budget=float(g["reached"].mean())))
    return out


def fmt(t):
    if t is None:
        return "-"
    m, lo, hi = t
    if isinstance(m, float) and math.isnan(m):
        return "-"
    f = (lambda v: f"{v:.0f}") if abs(m) >= 100 else (lambda v: f"{v:.3g}")
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def write(df, res, h3r, ss, h1r=()):
    L = ["# E1 results", "", f"Runs: {len(df)}. Medians over instances [IQR]; seeded arms reduced to the median "
         "over seeds per instance first. Budget view (primary). See the docstring of "
         "`scripts/thesis/e1_analyze.py`.", ""]
    for key, r in res.items():
        row = key.split(":")[0]
        L += [f"## {key}", "", "| arm | n | quality | success p | AUC | feas | reached | cost (reached) | layers | "
              "params | CNOT |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for a, t in r["table"].items():
            L.append(f"| {a} | {t['n']} | {fmt(t['q'])} | {fmt(t['p_opt'])} | {fmt(t['auc'])} | "
                     f"{fmt(t['feas']) if row != 'maxcut' else '-'} | {t['reached']:.0%} | {fmt(t['cost_reached'])} | "
                     f"{fmt(t['layers'])} | {fmt(t['params'])} | {fmt(t['cnots'])} |")
        if r["comparisons"]:
            L += ["", "| arm − ref | metric | n (≠0) | median diff [95 % CI] | p | p Holm |",
                  "|---|---|---|---|---|---|"]
            for c in r["comparisons"]:
                L.append(f"| {c['arm']} − {c['vs']} | {c['metric']} | {c['n']} ({c['n_nonzero']}) | "
                         f"{c['diff']:.3g} [{c['lo']:.3g}, {c['hi']:.3g}] | {c['p']:.3g} | {c['p_holm']:.3g} |")
        L.append("")
    L += ["## H1: best median per metric (ties listed; cost censored at B; CNOT n/a on the feasible subspace)", "",
          "| row | size | quality | AUC | cost | CNOT | params |", "|---|---|---|---|---|---|---|"]
    for r in h1r:
        L.append(f"| {r['row']} | {r['size']} | {r['q']} | {r['auc']} | {r['cost_c']} | {r['cnots']} | {r['params']} |")
    L += ["", "## H3: gradient vs random selection (AUC, equal B and pool)", "",
          "| row | size | A − B | n | median diff [95 % CI] | p | p Holm |", "|---|---|---|---|---|---|---|"]
    for r in h3r:
        L.append(f"| {r['row']} | {r['size']} | {r['a']} − {r['b']} | {r['n']} | {r['diff']:.3g} "
                 f"[{r['lo']:.3g}, {r['hi']:.3g}] | {r['p']:.3g} | {r['p_holm']:.3g} |")
    L += ["", "## Spec-stop view (eps = 1e-3 replayed on the same runs)", "",
          "| row | size | arm | stopped | median stop step | quality (spec stop) | quality (budget) | reached spec | "
          "reached budget |", "|---|---|---|---|---|---|---|---|---|"]
    for r in ss:
        L.append(f"| {r['row']} | {r['size']} | {r['arm']} | {r['stopped']:.0%} | {r['step']:.0f} | "
                 f"{r['q_spec']:.3g} | {r['q_budget']:.3g} | {r['reached_spec']:.0%} | {r['reached_budget']:.0%} |")
    open(os.path.join(_env.GEN, "e1_results.md"), "w").write("\n".join(L) + "\n")
    json.dump(dict(summary=res, h1=list(h1r), h3=h3r, spec_stop=ss),
              open(os.path.join(_env.GEN, "e1_results.json"), "w"), indent=1,
              default=lambda o: None if (isinstance(o, float) and not math.isfinite(o)) else str(o))


def main():
    df = load()
    df.drop(columns=["curve", "fcurve"]).to_csv(os.path.join(_env.GEN, "e1_runs.csv"), index=False)
    df[["row", "size", "arm", "instance", "seed", "B", "curve", "fcurve"]].to_json(
        os.path.join(_env.GEN, "e1_curves.json"), orient="records")
    inst = instance_table(df)
    res = summarise(inst)
    write(df, res, h3(inst), spec_stop(df), h1(inst))
    print(open(os.path.join(_env.GEN, "e1_results.md")).read()[:6000])


if __name__ == "__main__":
    main()
