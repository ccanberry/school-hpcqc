"""Thesis figures and LaTeX tables (spec 13) built only from the generated JSON/CSV in reports/thesis/.

Style (spec 13): vector PDF, 15 cm wide, colour-blind-safe palette (Okabe-Ito), one colour per arm in every figure,
medians with IQR bands. One y-axis per panel: where the spec asks for "a second axis", a second stacked panel with a
shared x-axis is drawn instead.

Usage: python scripts/thesis/figures.py [names...]   (default: every figure whose inputs exist)
Output: reports/thesis/figures/<label>.pdf, reports/thesis/tables/<label>.tex
"""

import json
import math
import os
import sys

import _env
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = os.path.join(_env.GEN, "figures")
TAB = os.path.join(_env.GEN, "tables")
W = 15 / 2.54  # 15 cm

# Okabe-Ito; fixed per arm family, line style per pool / encoding
COL = {"ADAPT": "#0072B2", "ADAPT+prune": "#56B4E9", "Geo-diag": "#009E73", "Geo-full": "#009E73",
       "Random": "#CC79A7", "QAOA": "#E69F00", "FALQON": "#D55E00", "QAOA ring-XY": "#000000"}
LS = {"city": "-", "pos": "--", "": "-"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
                     "lines.linewidth": 1.5, "pdf.fonttype": 42, "savefig.bbox": "tight"})


def style(arm):
    """colour, line style, label for an arm name such as 'ADAPT city', 'QAOA H_M', 'FALQON penalty'."""
    parts = arm.split(" ")
    pool = parts[-1] if parts[-1] in ("city", "pos") else ""
    base = arm[: -len(pool) - 1] if pool else arm
    if base.startswith("QAOA") and base != "QAOA ring-XY":
        c = COL["QAOA"]
    elif base.startswith("FALQON"):
        c = COL["FALQON"]
    else:
        c = COL.get(base, "#666666")
    ls = LS[pool] if pool else (":" if "penalty" in base else "-")
    return c, ls, arm


def save(fig, label):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, f"{label}.pdf")
    fig.savefig(path)
    fig.savefig(path.replace(".pdf", ".png"), dpi=150)
    plt.close(fig)
    print("wrote", path)


# ---------------------------------------------------------------------------------------------------------- E0


def _graph_name(edges):
    E = {tuple(sorted(e)) for e in edges}
    if len(E) == 15:
        return "K$_6$"
    tri = any((a, b) in E and (b, c) in E and (a, c) in E for a in range(6) for b in range(a + 1, 6)
              for c in range(b + 1, 6))
    return "prism" if tri else "K$_{3,3}$"


def fig_e0_adaptqaoa():
    """Zhu 2022 reproduction: energy error (paper units: our H_C is twice theirs) and CNOTs against layers."""
    import glob

    arms = {("adapt_qaoa", "multi_qubit_z2"): ("ADAPT-QAOA, multi-qubit pool", COL["ADAPT"], "-"),
            ("adapt_qaoa", "zhu_single"): ("ADAPT-QAOA, single-qubit pool", COL["ADAPT+prune"], "--"),
            ("qaoa_layerwise", None): ("QAOA", COL["QAOA"], "-")}
    data = {}
    for f in glob.glob(os.path.join(_env.RESULTS, "e0c_zhu", "*.json")):
        d = json.load(open(f))
        key = (d["method"]["name"], d["method"]["params"].get("pool"))
        if key not in arms:
            continue
        g = _graph_name(d["problem_spec"]["edges"])
        err = [s["metrics"]["err"] / 2 for s in d["steps"]]
        cn = [s["cnots"] for s in d["steps"]]
        data.setdefault((g, key), []).append((err, cn))
    graphs = ["prism", "K$_{3,3}$", "K$_6$"]
    fig, axs = plt.subplots(2, 3, figsize=(W, W * 0.6), sharex=True)
    for j, g in enumerate(graphs):
        for key, (lab, col, ls) in arms.items():
            runs = data.get((g, key), [])
            if not runs:
                continue
            L = min(len(r[0]) for r in runs)
            E = np.array([r[0][:L] for r in runs])
            C = np.array([r[1][:L] for r in runs], float)
            k = np.arange(L)
            m, lo, hi = np.median(E, 0), np.percentile(E, 25, 0), np.percentile(E, 75, 0)
            axs[0, j].plot(k, np.maximum(m, 1e-12), color=col, ls=ls, label=lab)
            axs[0, j].fill_between(k, np.maximum(lo, 1e-12), np.maximum(hi, 1e-12), color=col, alpha=0.15, lw=0)
            axs[1, j].plot(k, np.median(C, 0), color=col, ls=ls, label=lab)
        axs[0, j].axhline(1e-3, color="#888888", ls="--", lw=0.8)
        axs[0, j].axvline(3, color="#bbbbbb", ls=":", lw=0.8)
        axs[0, j].set_yscale("log")
        axs[0, j].set_ylim(1e-8, 10)
        axs[0, j].set_title(f"{g} ({len(data.get((g, ('adapt_qaoa', 'multi_qubit_z2')), []))} weight draws)")
        axs[1, j].set_xlabel("layers")
    axs[0, 0].set_ylabel("energy error (paper units)")
    axs[1, 0].set_ylabel("CNOTs")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.03, "dashed: δE = 1e-3 (Zhu 2022); dotted: the paper's ≈ 3 layers", ha="center", fontsize=7,
             color="#555555")
    save(fig, "res-e0-adaptqaoa")


def tab_e0():
    """tab:res-e0: test-suite summary (JUnit XML of the E0 (a) run) and every reproduction verdict."""
    import re
    import xml.etree.ElementTree as ET

    os.makedirs(TAB, exist_ok=True)
    def tex(x):
        return (str(x).replace("\\", "/").replace("_", "\\_").replace("%", "\\%").replace("~", "$\\sim$")
                .replace("&", "\\&").replace("#", "\\#").replace("<=", "$\\le$").replace(">=", "$\\ge$")
                .replace("<", "$<$").replace(">", "$>$"))
    L = ["% generated by scripts/thesis/figures.py from reports/thesis/e0_tests.xml and e0_reproductions.json",
         "\\begin{tabular}{p{7.2cm}p{5.6cm}l}", "\\toprule", "check & measured & verdict \\\\", "\\midrule"]
    xmlp = os.path.join(_env.GEN, "e0_tests.xml")
    if os.path.exists(xmlp):
        groups = {}
        for tc in ET.parse(xmlp).iter("testcase"):
            m = re.search(r"test_((?:T|N)\d+)", tc.get("name", ""))
            key = m.group(1) if m else "other"
            st = "fail" if tc.find("failure") is not None or tc.find("error") is not None else (
                "skip" if tc.find("skipped") is not None else "pass")
            groups.setdefault(key, []).append(st)
        for key in sorted(groups, key=lambda k: (k[0], int(k[1:]) if k[1:].isdigit() else 999)):
            g = groups[key]
            v = "pass" if all(x != "fail" for x in g) else "FAIL"
            L.append(f"test {tex(key)} & {g.count('pass')} passed, {g.count('fail')} failed, {g.count('skip')} skipped"
                     f" & {v} \\\\")
        L.append("\\midrule")
    rep = json.load(open(os.path.join(_env.GEN, "e0_reproductions.json")))
    for block in rep.values():
        for v in block["verdicts"]:
            L.append(f"{tex(v['claim'])} & {tex(v['measured'])} & {'reproduced' if v['ok'] else 'not reproduced'}"
                     " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, "res-e0.tex"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(TAB, "res-e0.tex"))


# ---------------------------------------------------------------------------------------------------------- E1


def load_curves():
    return pd.read_json(os.path.join(_env.GEN, "e1_curves.json"))


def step_eval(curve, grid):
    """value of a best-so-far step function (list of [budget, value]) on grid; NaN before the first point."""
    b = np.array([c[0] for c in curve], float)
    v = np.array([np.nan if c[1] is None else c[1] for c in curve], float)
    idx = np.searchsorted(b, grid, side="right") - 1
    out = np.where(idx >= 0, v[np.clip(idx, 0, None)], np.nan)
    return out


def band(cur, grid, key="curve"):
    """median over seeds per instance, then median and IQR over instances."""
    per_inst = []
    for _, g in cur.groupby("instance"):
        vals = np.vstack([step_eval(c, grid) for c in g[key]])
        per_inst.append(np.nanmedian(vals, axis=0))
    A = np.vstack(per_inst)
    return np.nanmedian(A, 0), np.nanpercentile(A, 25, 0), np.nanpercentile(A, 75, 0)


def fig_e1_anytime(n=10):
    cur = load_curves()
    c = cur[(cur["row"] == "maxcut") & (cur["size"] == n)]
    B = int(c["B"].iloc[0])
    grid = np.logspace(1, math.log10(B), 300)
    fig, ax = plt.subplots(figsize=(W, W * 0.55))
    for arm in ["ADAPT", "ADAPT+prune", "Geo-diag", "Random", "QAOA", "FALQON"]:
        g = c[c["arm"] == arm]
        if g.empty:
            continue
        m, lo, hi = band(g, grid)
        col, ls, lab = style(arm)
        ax.plot(grid, m, color=col, ls=":" if arm == "ADAPT+prune" else ls, label=lab)
        ax.fill_between(grid, lo, hi, color=col, alpha=0.15, lw=0)
    ax.axhline(0.95, color="#888888", lw=0.8, ls="--")
    ax.text(grid[0] * 1.1, 0.955, "target r = 0.95", fontsize=7, color="#555555")
    ax.set_xscale("log")
    ax.set_xlabel("budget (expectation-value units)")
    ax.set_ylabel("best approximation ratio r so far")
    ax.set_title(f"MaxCut n = {n}, 10 test instances, B = {B}: median and IQR")
    ax.legend(ncol=3, frameon=False, loc="lower right")
    save(fig, "res-e1-anytime")


def fig_e1_tsp():
    cur = load_curves()
    sizes = [4, 5]
    arms_f = ["QAOA H_M", "ADAPT city", "FALQON"]
    arms_q = ["QAOA penalty", "FALQON penalty", "QAOA ring-XY"]
    fig, axs = plt.subplots(2, len(sizes), figsize=(W, W * 0.62), sharex="col")
    for j, n in enumerate(sizes):
        for row, arms in (("tsp_feasible", arms_f), ("tsp_qubit", arms_q)):
            c = cur[(cur["row"] == row) & (cur["size"] == n)]
            for arm in arms:
                g = c[c["arm"] == arm]
                if g.empty:
                    continue
                B = float(g["B"].iloc[0])
                grid = np.logspace(0, math.log10(B), 300)
                col, ls, lab = style(arm)
                m, lo, hi = band(g, grid)
                axs[0, j].plot(grid, m, color=col, ls=ls, label=lab)
                axs[0, j].fill_between(grid, lo, hi, color=col, alpha=0.15, lw=0)
                f, flo, fhi = band(g, grid, key="fcurve")
                axs[1, j].plot(grid, f, color=col, ls=ls, label=lab)
                axs[1, j].fill_between(grid, flo, fhi, color=col, alpha=0.15, lw=0)
        axs[0, j].set_title(f"{n} cities")
        axs[1, j].set_xscale("log")
        axs[1, j].set_xlabel("budget (units)")
    axs[0, 0].set_ylabel("best P$_{1\\%}$ so far")
    axs[1, 0].set_ylabel("feasibility")
    for a in axs[1]:
        a.set_ylim(0, 1.05)
    h, lab = axs[0, -1].get_legend_handles_labels()
    if not any("penalty" in x for x in lab):
        fig.text(0.5, -0.02, "qubit-encoding arms (penalty, ring-XY) pending: E1 qubit row not yet run",
                 ha="center", fontsize=7, color="#555555")
    fig.legend(h, lab, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    save(fig, "res-e1-tsp")


def fig_e1_tsp_grid():
    runs = pd.read_csv(os.path.join(_env.GEN, "e1_runs.csv"))
    r = runs[runs["row"] == "tsp_feasible"].copy()
    r["pool"] = r["arm"].str.extract(r"(city|pos)$")[0]
    r = r[r["pool"].notna()]
    r["rule"] = r["arm"].str.replace(r" (city|pos)$", "", regex=True)
    inst = r.groupby(["size", "rule", "pool", "instance"]).agg(reached=("reached", "mean"), cost=("cost", "median"),
                                                               B=("B", "first")).reset_index()
    rules = ["ADAPT", "ADAPT+prune", "Geo-full", "Random"]
    sizes = sorted(inst["size"].unique())
    fig, axs = plt.subplots(2, len(sizes), figsize=(W, W * 0.6))
    for j, n in enumerate(sizes):
        for k, pool in enumerate(["city", "pos"]):
            sh, cm, clo, chi = [], [], [], []
            for rule in rules:
                g = inst[(inst["size"] == n) & (inst["rule"] == rule) & (inst["pool"] == pool)]
                sh.append((g["reached"] >= 0.5).mean())
                c = g["cost"].replace(np.inf, np.nan).dropna()
                cm.append(c.median() if len(c) else np.nan)
                clo.append(c.quantile(0.25) if len(c) else np.nan)
                chi.append(c.quantile(0.75) if len(c) else np.nan)
            x = np.arange(len(rules)) + (k - 0.5) * 0.3
            col = ["#333333", "#AAAAAA"][k]  # pools in neutral greys: arm colours stay reserved for arms
            axs[0, j].bar(x, sh, width=0.28, color=col, label=pool if j == 0 else None, edgecolor="white", lw=1)
            axs[1, j].errorbar(x, cm, yerr=[np.subtract(cm, clo), np.subtract(chi, cm)], fmt="o", color=col,
                               ms=4, capsize=0, lw=1)
        for a in axs[:, j]:
            a.set_xticks(range(len(rules)))
            a.set_xticklabels(rules, rotation=30, ha="right")
        axs[0, j].set_xticklabels([])
        axs[0, j].set_title(f"{n} cities (B = {int(inst[inst['size'] == n]['B'].iloc[0])})")
        axs[0, j].set_ylim(0, 1.05)
        axs[1, j].set_yscale("log")
    axs[0, 0].set_ylabel("share of instances solved")
    axs[1, 0].set_ylabel("cost to target (solved)")
    fig.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.04), title=None)
    save(fig, "res-e1-tsp-grid")


def fig_e1_random():
    runs = pd.read_csv(os.path.join(_env.GEN, "e1_runs.csv"))
    inst = runs.groupby(["row", "size", "arm", "instance"])["auc"].median().reset_index()
    res = json.load(open(os.path.join(_env.GEN, "e1_results.json")))["h3"]
    fig, ax = plt.subplots(figsize=(W, W * 0.45))
    xt, xl = [], []
    x = 0
    for r in res:
        a = inst[(inst["row"] == r["row"]) & (inst["size"] == r["size"]) & (inst["arm"] == r["a"])].set_index(
            "instance")["auc"]
        b = inst[(inst["row"] == r["row"]) & (inst["size"] == r["size"]) & (inst["arm"] == r["b"])].set_index(
            "instance")["auc"]
        d = (a - b).dropna()
        col = "#0072B2" if r["row"] == "maxcut" else ("#009E73" if "city" in r["a"] else "#E69F00")
        jit = np.linspace(-0.18, 0.18, len(d))
        ax.scatter(x + jit, d.values, s=8, color=col, alpha=0.5, lw=0)
        ax.errorbar([x], [r["diff"]], yerr=[[r["diff"] - r["lo"]], [r["hi"] - r["diff"]]], fmt="o", color=col,
                    ms=5, lw=1.5, capsize=0)
        xt.append(x)
        pool = "" if r["row"] == "maxcut" else (" city" if "city" in r["a"] else " pos")
        xl.append(("MaxCut n=" if r["row"] == "maxcut" else "TSP ") + f"{r['size']}{pool}")
        x += 1
    ax.axhline(0, color="#444444", lw=0.8)
    ax.set_xticks(xt)
    ax.set_xticklabels(xl, rotation=35, ha="right")
    ax.set_ylabel("AUC(ADAPT) − AUC(Random)")
    ax.set_title("Gradient vs random selection, equal B and pool: per instance (dots), median and 95 % bootstrap CI")
    save(fig, "res-e1-random")


def tab_e1():
    res = json.load(open(os.path.join(_env.GEN, "e1_results.json")))["summary"]
    os.makedirs(TAB, exist_ok=True)

    def f(t, d=3):
        if not t or t[0] is None or (isinstance(t[0], float) and math.isnan(t[0])):
            return "--"
        m = t[0]
        return f"{m:.0f}" if abs(m) >= 100 else f"{m:.{d}g}"

    def diff(comps, arm, metric):
        c = next((c for c in comps if c["arm"] == arm and c["metric"] == metric), None)
        if c is None:
            return "ref"
        star = "$^{*}$" if c["p_holm"] < 0.05 else ""
        return f"{c['diff']:+.3g}{star}"

    for row, label, qname in (("maxcut", "res-e1-maxcut", "$r$"), ("tsp_feasible", "res-e1-tsp", "$P_{1\\%}$")):
        L = ["% generated by scripts/thesis/figures.py from reports/thesis/e1_results.json",
             "\\begin{tabular}{llrrrrrrrr}", "\\toprule",
             "size & arm & " + qname + " & $P_\\mathrm{opt}$ & AUC & reached & "
             "cost & layers & CNOT & $\\Delta$AUC \\\\", "\\midrule"]
        for key in sorted((k for k in res if k.startswith(row + ":")), key=lambda k: int(k.split(":")[1])):
            r = res[key]
            for i, (arm, t) in enumerate(r["table"].items()):
                L.append(f"{key.split(':')[1] if i == 0 else ''} & {arm.replace('_', '_')} & {f(t['q'])} & "
                         f"{f(t['p_opt'])} & {f(t['auc'])} & {t['reached']:.0%} & {f(t['cost_reached'])} & "
                         f"{f(t['layers'])} & {f(t['cnots'])} & {diff(r['comparisons'], arm, 'auc')} \\\\"
                         .replace("%", "\\%").replace("H_M", "$H_M$"))
            L.append("\\midrule")
        L[-1] = "\\bottomrule"
        L.append("\\end{tabular}")
        open(os.path.join(TAB, f"{label}.tex"), "w").write("\n".join(L) + "\n")
        print("wrote", os.path.join(TAB, f"{label}.tex"))


# ---------------------------------------------------------------------------------------------------------- E2


def fig_e2_gradvar():
    d = json.load(open(os.path.join(_env.GEN, "e2_gradvar.json")))
    t = pd.DataFrame([dict(cities=r["spec"]["cities"], seed=r["spec"]["seed"], pool=r["pool"], depth=r["depth"],
                           v=r["var_norm"]) for r in d if r["spec"]["type"] == "tsp"])
    fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.4))
    cols = {4: "#56B4E9", 5: "#0072B2", 6: "#000000"}
    for n in (4, 5, 6):
        for pool in ("city", "pos"):
            g = t[(t["cities"] == n) & (t["pool"] == pool)].groupby("depth")["v"]
            m, lo, hi = g.median(), g.quantile(0.25), g.quantile(0.75)
            axs[0].plot(m.index, m.values, color=cols[n], ls=LS[pool], marker="o", ms=3,
                        label=f"{n} cities, {pool}")
            axs[0].fill_between(m.index, lo.values, hi.values, color=cols[n], alpha=0.1, lw=0)
        w = t[t["cities"] == n].pivot_table(index=["seed", "depth"], columns="pool", values="v").reset_index()
        w["ratio"] = w["city"] / w["pos"]
        g = w.groupby("depth")["ratio"]
        axs[1].plot(g.median().index, g.median().values, color=cols[n], marker="o", ms=3, label=f"{n} cities")
        axs[1].fill_between(g.median().index, g.quantile(0.25).values, g.quantile(0.75).values, color=cols[n],
                            alpha=0.12, lw=0)
    axs[0].set_xscale("log", base=2)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("depth d (layers)")
    axs[0].set_ylabel("Var(∂E) / ‖G‖²$_{HS}$")
    axs[0].legend(frameon=False, ncol=1, fontsize=6)
    axs[1].axhline(2, color="#888888", lw=0.8, ls="--")
    axs[1].axhline(1, color="#444444", lw=0.8)
    axs[1].set_xscale("log", base=2)
    axs[1].set_xlabel("depth d (layers)")
    axs[1].set_ylabel("ratio city / pos (per instance)")
    axs[1].legend(frameon=False, fontsize=6)
    save(fig, "res-e2-gradvar")


def fig_e2_vqe():
    import glob

    cases = [("H4", 0.75), ("H4", 2.0), ("LiH", 1.57), ("LiH", 3.2)]
    fig, axs = plt.subplots(3, 4, figsize=(W, W * 0.75), sharex="col")
    pcol = {"fermionic": "#0072B2", "qubit": "#D55E00"}
    for j, (mol, bond) in enumerate(cases):
        for pool in ("fermionic", "qubit"):
            f = glob.glob(os.path.join(_env.RESULTS, "e2f_vqe", f"*{mol}_bond{bond}-adapt_vqe*pool{pool}*"))
            if not f:
                continue
            d = json.load(open(f[0]))
            st = d["steps"]
            k = [s["step"] for s in st]
            db = [(s.get("dla") or {}).get("dim_block") for s in st]
            err = [max(s["metrics"].get("err", np.nan), 1e-12) for s in st]
            leak = [s["metrics"].get("leak", 0) or 0 for s in st]
            axs[0, j].plot(k, [np.nan if x is None else x for x in db], color=pcol[pool], label=pool,
                           drawstyle="steps-post")
            axs[1, j].plot(k, err, color=pcol[pool], label=pool)
            axs[2, j].plot(k, leak, color=pcol[pool], label=pool)
        axs[0, j].set_title(f"{mol} {bond} Å")
        axs[1, j].axhline(1.6e-3, color="#888888", ls="--", lw=0.8)
        axs[1, j].set_yscale("log")
        axs[0, j].set_yscale("log")
        axs[2, j].set_xlabel("step k")
        axs[2, j].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        axs[1, j].set_xlim(0, 30)
    axs[0, 0].set_ylabel("dim g$_k$ on block")
    axs[1, 0].set_ylabel("E − E$_{FCI}$ (Ha)")
    axs[2, 0].set_ylabel("leak")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.text(0.99, 0.5, "ADAPT-VQE; dashed: chemical accuracy 1.6 mHa", rotation=90, va="center", fontsize=6,
             color="#555555")
    save(fig, "res-e2-vqe")


def tab_e2():
    res = json.load(open(os.path.join(_env.GEN, "e2_results.json")))
    os.makedirs(TAB, exist_ok=True)

    def m(t):
        if t is None or t == "None":
            return "--"
        if isinstance(t, list):
            v = t[0]
            return "--" if v is None else (f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}")
        if isinstance(t, float):
            return f"{t:.0f}" if t == int(t) else f"{t:.3g}"
        return str(t)

    if "pools" in res:
        L = ["% generated by scripts/thesis/figures.py from reports/thesis/e2_results.json",
             "\\begin{tabular}{rlrrrrrr}", "\\toprule",
             "cities & pool & size & $\\dim\\mathfrak g$ & scan/step & solved & cost (censored) & layers \\\\",
             "\\midrule"]
        for r in res["pools"]["table"]:
            L.append(f"{r['cities']} & {r['pool'].replace('_', '-')} & {r['pool_size']} & {m(r['dim'])} & "
                     f"{r['scan']:.0f} & {r['solved'] * 100:.0f}\\% & {m(r['cost_c'])} & {m(r['layers'])} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(TAB, "res-e2-pools.tex"), "w").write("\n".join(L) + "\n")
        print("wrote", os.path.join(TAB, "res-e2-pools.tex"))
    if "vqe" in res:
        L = ["% generated by scripts/thesis/figures.py from reports/thesis/e2_results.json",
             "\\begin{tabular}{lrllrrrrrr}", "\\toprule",
             "mol. & bond & pool & method & $k_\\mathrm{chem}$ & params & max leak & $\\dim\\mathfrak g$ sector & "
             "block / $\\dim$ & var. ratio \\\\", "\\midrule"]
        for r in res["vqe"]["table"]:
            L.append(f"{r['mol']} & {r['bond']} & {r['pool'][:4]}. & {r['arm']} & {m(r['k_chem'])} & "
                     f"{m(r['params_chem'])} & {float(r['max_leak']):.2g} & {r['dim_sector']} & "
                     f"{r['block']} / {r['dim_block']} & {m(r['var_ratio'])} \\\\")
        L += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(TAB, "res-e2-vqe.tex"), "w").write("\n".join(L) + "\n")
        print("wrote", os.path.join(TAB, "res-e2-vqe.tex"))


def fig_e2_ring():
    """dim g_k against step for the P_X arms on the unweighted ring/path n = 8, 12 with the closed-form lines;
    right: layers to r >= 0.95 against n (unweighted ring)."""
    import glob

    arms = {("adapt_qaoa", "x_single"): ("ADAPT P$_X$", COL["ADAPT"], "-"),
            ("adapt_qaoa", "x_plus"): ("ADAPT P$_{X+}$", COL["ADAPT+prune"], "--"),
            ("geo_adapt_spec", "x_single"): ("Geo-full P$_X$", COL["Geo-full"], "-"),
            ("random_adapt", "x_single"): ("Random P$_X$", COL["Random"], "-"),
            ("qaoa_layerwise", None): ("QAOA", COL["QAOA"], "-")}
    runs = {}
    for f in glob.glob(os.path.join(_env.RESULTS, "e2c_chains", "*.json")):
        d = json.load(open(f))
        ps = d["problem_spec"]
        if ps.get("weighted"):
            continue
        key = (d["method"]["name"], d["method"]["params"].get("pool"))
        dims = [(s.get("dla") or {}).get("dim") for s in d["steps"]]
        k95 = next((s["step"] for s in d["steps"] if s["metrics"].get("r", 0) >= 0.95 - 1e-6), None)
        runs.setdefault((ps["type"], ps["n"], key), []).append((dims, k95))
    fig, axs = plt.subplots(1, 3, figsize=(W, W * 0.42))
    fig.subplots_adjust(wspace=0.5)
    for j, (fam, n) in enumerate((("ring", 8), ("ring", 12))):
        ax = axs[j]
        for key, (lab, col, ls) in arms.items():
            rs = runs.get((fam, n, key), [])
            for i, (dims, _) in enumerate(rs[:1] if key[0] != "random_adapt" else rs):
                ax.plot(range(len(dims)), [np.nan if x is None else x for x in dims], color=col, ls=ls,
                        drawstyle="steps-post", alpha=1 if key[0] != "random_adapt" else 0.5,
                        label=lab if i == 0 else None)
        ax.axhline(2 * n * (2 * n - 1), color="#888888", ls=":", lw=0.8)
        ax.axhline(3 * n - 1, color="#888888", ls=":", lw=0.8)
        ax.text(0.3, 2 * n * (2 * n - 1) * 1.08, "2n(2n−1)", fontsize=6, color="#555555")
        ax.text(0.3, (3 * n - 1) * 1.1, "3n−1", fontsize=6, color="#555555")
        ax.set_yscale("log")
        ax.set_title(f"unweighted {fam}, n = {n}")
        ax.set_xlabel("step k")
    axs[0].set_ylabel("dim g$_k$")
    ax = axs[2]
    for key, (lab, col, ls) in arms.items():
        xs, ys = [], []
        for n in (4, 6, 8, 10, 12):
            rs = runs.get(("ring", n, key), [])
            k = [r[1] if r[1] is not None else 3 * n + 1 for r in rs]
            if k:
                xs.append(n)
                ys.append(np.median(k))
        ax.plot(xs, ys, color=col, ls=ls, marker="o", ms=3, label=lab)
    ax.plot([4, 12], [13, 37], color="#bbbbbb", lw=0.8, ls=":")
    ax.text(9, 31, "not reached (3n+1)", fontsize=6, color="#777777", rotation=25)
    ax.set_xlabel("n (unweighted ring)")
    ax.set_ylabel("layers to r ≥ 0.95")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    fig.text(0.5, -0.14, "Unweighted ring: ADAPT P$_X$ and Geo-full P$_X$ coincide (green over blue), "
             "ADAPT P$_{X+}$ and QAOA coincide (orange over light blue); Random: 5 seeds.",
             ha="center", fontsize=6.5, color="#555555")
    save(fig, "res-e2-ring")


# ---------------------------------------------------------------------------------------------------------- E2 (b)

PROF_ARMS = {"random_adapt": "Random", "adapt_qaoa": "ADAPT", "pruned_adapt_spec": "ADAPT+prune",
             "geo_adapt_spec": "Geo-full", "geo_adapt_diag": "Geo-diag"}  # drawing order: Random below


def _profiles():
    return json.load(open(os.path.join(_env.GEN, "e2_profiles.json")))


def _e1_run(r):
    sub = "e1_maxcut" if r["row"] == "maxcut" else "e1_tsp_feasible"
    return json.load(open(os.path.join(_env.RESULTS, sub, r["path"])))


def _median_by_step(series, min_frac=0.5):
    """series: list of per-run lists (index = step). Median over the runs that are still present at each step;
    stops where fewer than min_frac of the runs remain."""
    if not series:
        return np.array([]), np.array([])
    L = max(len(x) for x in series)
    ks, ms = [], []
    for k in range(L):
        if sum(k < len(x) for x in series) < min_frac * len(series):
            break
        v = [x[k] for x in series if k < len(x) and x[k] is not None]
        ks.append(k)
        ms.append(np.median(v) if v else np.nan)
    return np.array(ks), np.array(ms)


def fig_e2_dla_tsp():
    """dim g_k against step for the adaptive arms (4, 5 cities; median over runs), fixed H_C + H_M algebra and
    F^2 = dim u(F) as horizontal lines; P_1% in a second stacked panel (spec asks for a second axis)."""
    prof = [r for r in _profiles() if r["row"] == "feasible" and r["size"] in (4, 5)]
    fixed = {r["size"]: r["dims"][0]["dim"] for r in prof if r["fixed"]}
    F = {4: 6, 5: 24}
    fig, axs = plt.subplots(2, 2, figsize=(W, W * 0.62), sharex="col", gridspec_kw={"height_ratios": [1.3, 1]})
    for j, n in enumerate((4, 5)):
        for arm, lab in PROF_ARMS.items():
            for pool in ("city", "pos"):
                rs = [r for r in prof if r["size"] == n and r["arm"] == arm and r.get("pool") == pool]
                if not rs:
                    continue
                c, ls, _ = style(f"{lab} {pool}")
                k, m = _median_by_step([[o["dim"] for o in r["profile"]] for r in rs])
                axs[0, j].plot(k, m, color=c, ls=ls, drawstyle="steps-post", label=f"{lab} {pool}")
                p1 = [[s["metrics"].get("p1") for s in _e1_run(r)["steps"]] for r in rs]
                k, m = _median_by_step(p1)
                axs[1, j].plot(k, m, color=c, ls=ls, label=f"{lab} {pool}")
        axs[0, j].axhline(fixed[n], color="#888888", ls=":", lw=0.8)
        axs[0, j].axhline(F[n] ** 2, color="#888888", ls="-.", lw=0.8)
        axs[0, j].text(axs[0, j].get_xlim()[1] * 0.98, fixed[n] * 0.8, f"H$_C$+H$_M$ = {fixed[n]}", fontsize=6,
                       color="#555555", ha="right", va="top")
        axs[0, j].text(axs[0, j].get_xlim()[1] * 0.98, F[n] ** 2 * 1.1, f"F$^2$ = {F[n] ** 2}", fontsize=6,
                       color="#555555", ha="right")
        axs[0, j].set_yscale("log")
        axs[0, j].set_title(f"{n} cities (F = {F[n]})")
        axs[1, j].axhline(0.5, color="#888888", ls=":", lw=0.8)
        axs[1, j].set_ylim(0, 1.02)
        axs[1, j].set_xlabel("step k")
        axs[1, j].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axs[0, 0].set_ylabel("dim g$_k$ (median)")
    axs[1, 0].set_ylabel("P$_{1\\%}$ (median)")
    h, lab = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.09))
    fig.text(0.5, -0.04, "ADAPT, ADAPT+prune and Geo-full share each pool's dimension curve (pruning removed no "
             "operator); dotted line in the lower panels: the E1 target P$_{1\\%}$ = 0.5.",
             ha="center", fontsize=6.5, color="#555555")
    save(fig, "res-e2-dla-tsp")


def fig_e2_saturation():
    """Weighted MaxCut: (a) n = 6 exact dim g_k per run with k* and the step that meets the target;
    (b) n = 6-12 metric rank (median), labelled as a proxy."""
    prof = [r for r in _profiles() if r["row"] == "maxcut"]
    fig, axs = plt.subplots(1, 2, figsize=(W, W * 0.4), gridspec_kw={"wspace": 0.35})
    ax = axs[0]
    for arm in ("adapt_qaoa", "geo_adapt_diag"):
        c, _, lab = style(PROF_ARMS[arm])
        for i, r in enumerate(x for x in prof if x["arm"] == arm):
            dims = [o["dim"] for o in r["profile"]]
            ax.plot(range(len(dims)), dims, color=c, lw=0.8, alpha=0.7, drawstyle="steps-post",
                    label=lab if i == 0 else None)
            if r["k_star"] is not None:
                ax.plot(r["k_star"], r["final_dim"], "o", color=c, ms=3)
            if r["target_step"] is not None:
                ax.plot(r["target_step"], dims[r["target_step"]], "x", color="#000000", ms=4)
    fixed = next(r["dims"][0]["dim"] for r in prof if r["fixed"])
    ax.axhline(fixed, color=COL["QAOA"], ls=":", lw=0.8)
    ax.text(0.2, fixed * 1.15, f"QAOA / FALQON = {fixed}", fontsize=6, color="#555555")
    ax.set_yscale("log")
    ax.set_xlabel("step k")
    ax.set_ylabel("dim g$_k$ (exact)")
    ax.set_title("n = 6: o = k*, x = target met")
    ax.legend(frameon=False, loc="lower right")
    ax = axs[1]
    import glob

    ls = {6: "-", 8: "--", 10: "-.", 12: ":"}
    for n in (6, 8, 10, 12):
        for arm in ("adapt_qaoa", "geo_adapt_diag"):
            fs = glob.glob(os.path.join(_env.RESULTS, "e1_maxcut", f"*_n{n}_*-{arm}*.json"))
            ser = [[s.get("metric_rank") for s in json.load(open(f))["steps"]] for f in fs]
            k, m = _median_by_step(ser)
            c, _, lab = style(PROF_ARMS[arm])
            ax.plot(k, m, color=c, ls=ls[n], label=f"{lab} n = {n}")
    ax.set_xlabel("step k")
    ax.set_ylabel("metric rank (median; proxy)")
    ax.set_title("n = 6-12: rank as lower-bound proxy")
    ax.legend(frameon=False, fontsize=6, ncol=2)
    save(fig, "res-e2-saturation")


def fig_e2_rank():
    """Metric rank and parameter count p (top) and dim g_k (bottom) per step, Geo-ADAPT next to ADAPT-QAOA:
    weighted MaxCut-6 (Geo-diag) and TSP-5 city pool (Geo-full). Medians over the 10 instances."""
    prof = _profiles()
    cases = (("MaxCut n = 6", lambda r: r["row"] == "maxcut", "geo_adapt_diag"),
             ("TSP 5 cities, city pool", lambda r: r["row"] == "feasible" and r["size"] == 5
              and r.get("pool") == "city", "geo_adapt_spec"))
    fig, axs = plt.subplots(2, 2, figsize=(W, W * 0.6), sharex="col")
    for j, (title, sel, geo) in enumerate(cases):
        for arm in ("adapt_qaoa", geo):
            rs = [r for r in prof if sel(r) and r["arm"] == arm]
            c, _, lab = style(PROF_ARMS[arm])
            k, m = _median_by_step([[o["rank"] for o in r["profile"]] for r in rs])
            axs[0, j].plot(k, m, color=c, label=f"{lab}: rank")
            k, m = _median_by_step([[o["p"] for o in r["profile"]] for r in rs])
            axs[0, j].plot(k, m, color=c, ls="--", lw=1, label=f"{lab}: p")
            k, m = _median_by_step([[o["dim"] for o in r["profile"]] for r in rs])
            axs[1, j].plot(k, m, color=c, drawstyle="steps-post", label=lab)
        axs[0, j].set_title(title)
        axs[1, j].set_yscale("log")
        axs[1, j].set_xlabel("step k")
    axs[0, 0].set_ylabel("metric rank / p")
    axs[1, 0].set_ylabel("dim g$_k$")
    h, lab = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.03, "TSP 5: the ADAPT and Geo-full medians coincide (rank = p). "
             "MaxCut 6: Geo-diag runs end earlier (fewer steps to stall).", ha="center", fontsize=6.5, color="#555555")
    save(fig, "res-e2-rank")


FIGS = {"tab-e0": tab_e0, "res-e0-adaptqaoa": fig_e0_adaptqaoa, "res-e1-anytime": fig_e1_anytime,
        "res-e1-tsp": fig_e1_tsp, "res-e1-tsp-grid": fig_e1_tsp_grid, "res-e1-random": fig_e1_random,
        "tab-e1": tab_e1, "res-e2-gradvar": fig_e2_gradvar,
        "res-e2-vqe": fig_e2_vqe, "tab-e2": tab_e2, "res-e2-ring": fig_e2_ring,
        "res-e2-dla-tsp": fig_e2_dla_tsp, "res-e2-saturation": fig_e2_saturation, "res-e2-rank": fig_e2_rank}


def main():
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        try:
            FIGS[n]()
        except FileNotFoundError as e:
            print(f"skip {n}: {e}")


if __name__ == "__main__":
    main()
