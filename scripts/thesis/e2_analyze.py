"""E2 analysis (spec 10 E2 c, e, f; pre-registered H5-H7 in reports/thesis/PREREGISTRATION.md section 4).

(c) chains  results/thesis/e2c_chains: per run the exact dim g_k per step, k* (first step at the final dimension),
    the closed-form bounds (ring 2n(2n-1), path n(2n-1); unweighted QAOA ring 3n-1, path n^2), layers to r >= 0.95
    and to r >= 0.999, the rank check rank <= min(#params, dim g_k).
(e) pools   E1 ADAPT city/pos (results/thesis/e1_tsp_feasible) + results/thesis/e2e_pools (adj, G_all): pool size,
    algebra dimension (E0 census), scan cost per step, share solved, cost to target (censored at B), layers;
    city vs pos two-sided paired Wilcoxon on the censored cost (H6).
(f) VQE twin results/thesis/e2f_vqe: per molecule, bond, pool, method: step at chemical accuracy (1.6 mHa), final
    error, parameters, max leak, sector and block algebra; fermionic vs qubit paired over the 8 geometries on the
    steps to chemical accuracy (ADAPT-VQE arm), plus the E2 (d) block-normalised variance ratio (H7).
(b)/H5 is read from reports/thesis/e2_profiles.json when present.
Writes reports/thesis/e2_results.{md,json}.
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

CHEM = 1.6e-3


def J(path):
    return json.load(open(path))


def first_step(steps, cond):
    return next((s["step"] for s in steps if cond(s)), None)


# ------------------------------------------------------------------------------------------------------- (c) chains
def chain_bounds(fam, n, weighted, arm):
    full = 2 * n * (2 * n - 1) if fam == "ring" else n * (2 * n - 1)
    if arm == "QAOA" and not weighted:
        return 3 * n - 1 if fam == "ring" else n * n
    return full


def chains():
    recs = []
    for f in glob.glob(os.path.join(_env.RESULTS, "e2c_chains", "*.json")):
        d = J(f)
        ps, m = d["problem_spec"], d["method"]
        arm = {"qaoa_layerwise": "QAOA", "geo_adapt_spec": "Geo-full P_X", "random_adapt": "Random P_X"}.get(
            m["name"], "ADAPT " + {"x_single": "P_X", "x_plus": "P_X+"}.get(m["params"].get("pool"), "?"))
        st = d["steps"]
        dims = [(s.get("dla") or {}).get("dim") for s in st]
        stat = [(s.get("dla") or {}).get("status") for s in st]
        final = next((x for x in reversed(dims) if x is not None), None)
        kstar = next((s["step"] for s, x in zip(st, dims) if x == final), None) if final else None
        bad_rank = sum(1 for s, x in zip(st, dims) if s.get("metric_rank") is not None and x is not None
                       and s["metric_rank"] > min(s["n_params"], x))
        recs.append(dict(fam=ps["type"], n=ps["n"], weighted=bool(ps.get("weighted")), seed=ps.get("seed"),
                         mseed=m["params"].get("seed", 0), arm=arm, final_dim=final,
                         exact=all(x in ("exact", "saturated", None) for x in stat), kstar=kstar,
                         bound=chain_bounds(ps["type"], ps["n"], bool(ps.get("weighted")), arm),
                         k95=first_step(st, lambda s: s["metrics"].get("r", 0) >= 0.95),
                         k999=first_step(st, lambda s: s["metrics"].get("r", 0) >= 0.999),
                         r_final=max(s["metrics"].get("r", 0) for s in st), steps=len(st) - 1, bad_rank=bad_rank,
                         dims=dims))
    return pd.DataFrame(recs)


def chains_summary(df):
    out = []
    for (fam, n, w, arm), g in df.groupby(["fam", "n", "weighted", "arm"]):
        out.append(dict(fam=fam, n=int(n), weighted=bool(w), arm=arm, runs=len(g),
                        final_dim=S.med_iqr(g["final_dim"].astype(float)), bound=int(g["bound"].iloc[0]),
                        at_bound=float((g["final_dim"] == g["bound"]).mean()),
                        kstar=S.med_iqr(g["kstar"].astype(float)),
                        k95=S.med_iqr(g["k95"].dropna().astype(float)), solved95=float(g["k95"].notna().mean()),
                        k999=S.med_iqr(g["k999"].dropna().astype(float)), solved999=float(g["k999"].notna().mean()),
                        r_final=S.med_iqr(g["r_final"]), bad_rank=int(g["bad_rank"].sum()),
                        all_exact=bool(g["exact"].all())))
    return out


def h5_chains(df):
    """H5: Geo-full P_X vs ADAPT P_X, paired per graph (family, n, weighted, seed): k*, final dim, layers to r>=0.95
    (not reached = p_max + 1 = 3n + 1). Holm over the three metrics."""
    a = df[df["arm"] == "ADAPT P_X"].set_index(["fam", "n", "weighted", "seed"])
    g = df[df["arm"] == "Geo-full P_X"].set_index(["fam", "n", "weighted", "seed"])
    com = a.index.intersection(g.index)
    rows = []
    for m in ("kstar", "final_dim", "k95"):
        x = g.loc[com, m].astype(float)
        y = a.loc[com, m].astype(float)
        if m == "k95":
            cap = 3 * np.array([i[1] for i in com]) + 1
            x, y = x.fillna(pd.Series(cap, index=com)), y.fillna(pd.Series(cap, index=com))
        p, nz = S.wilcoxon(x, y)
        md, lo, hi = S.boot_median_diff(x, y)
        rows.append(dict(metric=m, n=len(com), nz=nz, p=p, diff=md, lo=lo, hi=hi, geo=float(x.median()),
                         adapt=float(y.median())))
    for r, ph in zip(rows, S.holm([r["p"] for r in rows])):
        r["p_holm"] = ph
    return rows


# ------------------------------------------------------------------------------------------------------ (e) pools
def census_dims():
    c = J(os.path.join(_env.GEN, "e0_census.json"))
    m = {"HC+city": "city", "HC+pos": "pos", "HC+adj": "adj", "HC+G": "G_all", "HC+HM": "H_M"}
    return {(r["size"], m[r["set"]]): (r.get("dim"), r.get("status")) for r in c
            if r["family"] == "tsp" and r["set"] in m}


def pool_runs():
    recs = []
    files = [(f, "e1") for f in glob.glob(os.path.join(_env.RESULTS, "e1_tsp_feasible", "*.json"))
             if os.path.basename(f).split("-")[2].startswith("adapt_qaoa")]
    files += [(f, "e2e") for f in glob.glob(os.path.join(_env.RESULTS, "e2e_pools", "*.json"))]
    for f, src in files:
        d = J(f)
        if d["method"]["name"] != "adapt_qaoa":
            continue
        ps, B = d["problem_spec"], d["budget_B"]
        st = [s for s in d["steps"] if s["budget"] <= B]
        hit = next((s for s in st if s["metrics"].get("p1", 0) >= 0.5 - 1e-6), None)  # amendment A1
        kE = int(np.argmin([s["E"] for s in st]))
        sel = [s["budget_sel"] for s in st[1:] if s.get("budget_sel") is not None]
        recs.append(dict(cities=ps["cities"], instance=ps["seed"], pool=d["method"]["params"]["pool"], src=src, B=B,
                         pool_size=st[1]["n_candidates"] if len(st) > 1 else None,
                         scan=float(np.median(sel)) if sel else None, reached=hit is not None,
                         cost=hit["budget"] if hit else math.inf, cost_c=hit["budget"] if hit else B,
                         layers=st[kE].get("n_layers", st[kE]["step"]), q=st[kE]["metrics"].get("p1")))
    return pd.DataFrame(recs)


def pools_summary(df):
    cd = census_dims()
    tab, comps = [], []
    for (n, pool), g in df.groupby(["cities", "pool"]):
        cost = g["cost"].replace(math.inf, np.nan).dropna()
        dim, st = cd.get((n, pool), (None, None))
        tab.append(dict(cities=int(n), pool=pool, runs=len(g), pool_size=int(g["pool_size"].median()),
                        dim=dim, dim_status=st, scan=float(g["scan"].median()), solved=float(g["reached"].mean()),
                        cost=S.med_iqr(cost) if len(cost) else None, cost_c=S.med_iqr(g["cost_c"].astype(float)),
                        layers=S.med_iqr(g["layers"].astype(float)), q=S.med_iqr(g["q"])))
    for n, g in df.groupby("cities"):
        rows, ps = [], []
        for a, b in (("city", "pos"), ("city", "adj"), ("city", "G_all"), ("pos", "adj"), ("pos", "G_all"),
                     ("adj", "G_all")):
            A = g[g["pool"] == a].set_index("instance")["cost_c"]
            Bv = g[g["pool"] == b].set_index("instance")["cost_c"]
            com = A.index.intersection(Bv.index)
            if not len(com):
                continue
            p, nz = S.wilcoxon(A[com], Bv[com])
            md, lo, hi = S.boot_median_diff(A[com], Bv[com])
            rows.append(dict(cities=int(n), a=a, b=b, n=len(com), nz=nz, p=p, diff=md, lo=lo, hi=hi))
            ps.append(p)
        for r, ph in zip(rows, S.holm(ps)):
            r["p_holm"] = ph
        comps += rows
    return tab, comps


# ------------------------------------------------------------------------------------------------- (f) VQE twin
def vqe_runs():
    recs = []
    for f in glob.glob(os.path.join(_env.RESULTS, "e2f_vqe", "*.json")):
        d = J(f)
        ps, m = d["problem_spec"], d["method"]
        st = d["steps"]
        arm = {"adapt_vqe": "ADAPT-VQE", "geo_adapt_spec": "Geo-full", "pruned_adapt_spec": "ADAPT-VQE+prune",
               "random_adapt": "Random"}[m["name"]]
        chem = next((s for s in st if s["metrics"].get("err", 1) <= CHEM), None)
        last = st[-1]
        dl = (d["final"].get("dla_final") or last.get("dla") or {})
        bad_rank = sum(1 for s in st if s.get("metric_rank") is not None and (s.get("dla") or {}).get("dim")
                       is not None and s["metric_rank"] > min(s["n_params"], s["dla"]["dim"]))
        recs.append(dict(mol=ps["name"], bond=ps["bond"], pool=m["params"]["pool"], arm=arm,
                         seed=m["params"].get("seed", 0), k_chem=chem["step"] if chem else None,
                         params_chem=chem["n_params"] if chem else None,
                         budget_chem=chem["budget"] if chem else None,
                         err_final=min(s["metrics"].get("err", 1) for s in st), steps=len(st) - 1,
                         max_leak=max(s["metrics"].get("leak", 0) or 0 for s in st), dim_sector=dl.get("dim"),
                         dim_status=dl.get("status"), block=dl.get("block_size"), dim_block=dl.get("dim_block"),
                         bad_rank=bad_rank))
    return pd.DataFrame(recs)


def vqe_summary(df):
    gv = J(os.path.join(_env.GEN, "e2_gradvar.json"))
    var = defaultdict(dict)
    for r in gv:
        if r["spec"]["type"] == "molecule" and r["depth"] == 64:
            var[(r["spec"]["name"], r["spec"]["bond"])][r["pool"]] = r.get("var_norm_block")
    tab = []
    for (mol, bond, pool, arm), g in df.groupby(["mol", "bond", "pool", "arm"]):
        v = var.get((mol, bond), {})
        tab.append(dict(mol=mol, bond=bond, pool=pool, arm=arm, runs=len(g),
                        k_chem=float(g["k_chem"].median()) if g["k_chem"].notna().all() else
                        (None if g["k_chem"].isna().all() else f"{g['k_chem'].notna().sum()}/{len(g)}"),
                        params_chem=None if g["params_chem"].isna().any() else float(g["params_chem"].median()),
                        err_final=float(g["err_final"].median()), max_leak=float(g["max_leak"].max()),
                        dim_sector=g["dim_sector"].iloc[0], dim_status=g["dim_status"].iloc[0],
                        block=g["block"].iloc[0], dim_block=g["dim_block"].iloc[0],
                        var_ratio=(v.get("fermionic") / v["qubit"]) if v.get("qubit") and v.get("fermionic") else None,
                        bad_rank=int(g["bad_rank"].sum())))
    comps = []
    for arm in ("ADAPT-VQE", "Geo-full", "ADAPT-VQE+prune", "Random"):
        x = df[df["arm"] == arm].groupby(["mol", "bond", "pool"])["k_chem"].median().unstack("pool")
        x = x.fillna(81)  # not reached within p_max = 80: censored at 81
        p, nz = S.wilcoxon(x["fermionic"], x["qubit"])
        md, lo, hi = S.boot_median_diff(x["fermionic"], x["qubit"])
        comps.append(dict(arm=arm, n=len(x), nz=nz, p=p, diff=md, lo=lo, hi=hi))
    for r, ph in zip(comps, S.holm([c["p"] for c in comps])):
        r["p_holm"] = ph
    return tab, comps


# ------------------------------------------------------------------------------------------------------ write
def f3(t):
    if t is None:
        return "-"
    if isinstance(t, (list, tuple)):
        m, lo, hi = t
        if m is None or (isinstance(m, float) and math.isnan(m)):
            return "-"
        g = (lambda v: f"{v:.0f}") if abs(m) >= 100 else (lambda v: f"{v:.3g}")
        return f"{g(m)} [{g(lo)}, {g(hi)}]"
    if isinstance(t, float):
        return f"{t:.3g}"
    return str(t)


def main():
    L = ["# E2 results", "", "Generated by `scripts/thesis/e2_analyze.py` from the run JSONs. Medians [IQR].", ""]
    out = {}
    ch = chains()
    if len(ch):
        cs = chains_summary(ch)
        out["chains"] = cs
        L += ["## (c) Ring and path chains", "", f"Runs: {len(ch)}. dim = exact GF(p) dimension of the final "
              "generator set; bound = closed form (spec 8.1); k* = first step at the final dimension; layers to r.",
              "", "| family | n | weighted | arm | runs | final dim | bound | at bound | k* | layers to r≥0.95 "
              "(solved) | layers to r≥0.999 (solved) | rank violations |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in cs:
            L.append(f"| {r['fam']} | {r['n']} | {'w' if r['weighted'] else 'u'} | {r['arm']} | {r['runs']} | "
                     f"{f3(r['final_dim'])} | {r['bound']} | {r['at_bound']:.0%} | {f3(r['kstar'])} | "
                     f"{f3(r['k95'])} ({r['solved95']:.0%}) | {f3(r['k999'])} ({r['solved999']:.0%}) | "
                     f"{r['bad_rank']} |")
        h5 = h5_chains(ch)
        out["h5_chains"] = h5
        L += ["", "H5 on the chains: Geo-full P_X − ADAPT P_X, paired per graph (not reached = 3n + 1 layers):", "",
              "| metric | n (≠0) | Geo median | ADAPT median | median diff [95 % CI] | p | p Holm |",
              "|---|---|---|---|---|---|---|"]
        for r in h5:
            L.append(f"| {r['metric']} | {r['n']} ({r['nz']}) | {r['geo']:.4g} | {r['adapt']:.4g} | {r['diff']:.3g} "
                     f"[{r['lo']:.3g}, {r['hi']:.3g}] | {r['p']:.3g} | {r['p_holm']:.3g} |")
        L.append("")
    pr = pool_runs()
    if len(pr):
        tab, comps = pools_summary(pr)
        out["pools"] = dict(table=tab, comparisons=comps)
        L += ["## (e) Pool study (H6): gradient ADAPT-QAOA, four pools, same B as E1", "",
              "| cities | pool | runs | pool size | dim g (H_C + pool) | scan units/step | solved | cost (solved) | "
              "cost censored at B | layers | P_1% |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in tab:
            L.append(f"| {r['cities']} | {r['pool']} | {r['runs']} | {r['pool_size']} | {r['dim']} | {r['scan']:.0f} | "
                     f"{r['solved']:.0%} | {f3(r['cost'])} | {f3(r['cost_c'])} | {f3(r['layers'])} | {f3(r['q'])} |")
        L += ["", "| cities | A − B | n (≠0) | median diff of censored cost [95 % CI] | p | p Holm |",
              "|---|---|---|---|---|---|"]
        for c in comps:
            L.append(f"| {c['cities']} | {c['a']} − {c['b']} | {c['n']} ({c['nz']}) | {c['diff']:.4g} "
                     f"[{c['lo']:.4g}, {c['hi']:.4g}] | {c['p']:.3g} | {c['p_holm']:.3g} |")
        L.append("")
    vq = vqe_runs()
    if len(vq):
        tab, comps = vqe_summary(vq)
        out["vqe"] = dict(table=tab, comparisons=comps)
        L += ["## (f) VQE twin (H7)", "", "k_chem = first step with error ≤ 1.6 mHa (Random: median over 3 seeds, "
              "or reached/total). dim sector / block = algebra of the final generator set on the (N, S_z) sector "
              "and on the reachable block from |HF>. var ratio = block-normalised fixed-depth variance "
              "fermionic / qubit at d = 64 (E2 d).", "",
              "| molecule | bond | pool | arm | k_chem | params | final err | max leak | dim sector | block | "
              "dim block | var ratio f/q | rank viol. |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in tab:
            L.append(f"| {r['mol']} | {r['bond']} | {r['pool']} | {r['arm']} | {f3(r['k_chem'])} | "
                     f"{f3(r['params_chem'])} | {r['err_final']:.2g} | {r['max_leak']:.2g} | {r['dim_sector']} "
                     f"({r['dim_status']}) | {r['block']} | {r['dim_block']} | {f3(r['var_ratio'])} | "
                     f"{r['bad_rank']} |")
        L += ["", "Fermionic − qubit, steps to chemical accuracy, paired over the 8 (molecule, bond) instances "
              "(not reached = 81):", "", "| arm | n (≠0) | median diff [95 % CI] | p | p Holm |",
              "|---|---|---|---|---|"]
        for c in comps:
            L.append(f"| {c['arm']} | {c['n']} ({c['nz']}) | {c['diff']:.3g} [{c['lo']:.3g}, {c['hi']:.3g}] | "
                     f"{c['p']:.3g} | {c['p_holm']:.3g} |")
        L.append("")
    pf = os.path.join(_env.GEN, "e2_profiles.json")
    if os.path.exists(pf):
        out["profiles_file"] = pf
        L += ["## (b) Profiles of the E1 runs", "", "See `e2_profiles.md` (written by `e2_profiles.py`).", ""]
    open(os.path.join(_env.GEN, "e2_results.md"), "w").write("\n".join(L) + "\n")
    json.dump(out, open(os.path.join(_env.GEN, "e2_results.json"), "w"), indent=1,
              default=lambda o: None if (isinstance(o, float) and not math.isfinite(o)) else
              (int(o) if isinstance(o, np.integer) else (float(o) if isinstance(o, np.floating) else str(o))))
    ch.drop(columns=["dims"]).to_csv(os.path.join(_env.GEN, "e2c_runs.csv"), index=False) if len(ch) else None
    print("\n".join(L))


if __name__ == "__main__":
    main()
