"""Standard figure set (the thesis metric suite) from flattened run data: any number of result directories or CSVs.

  hpcqc figures results/demo/adapt_qaoa                                  one method
  hpcqc figures results/e1_laptop results/e1_a100 --out figs/e1           several runs / machines, combined
  hpcqc figures e1_steps.csv --where problem~maxcut12 --group method      from a CSV of `hpcqc export`

Per problem (one dashboard per --facet value) the panels that have data:
  (a) convergence        quality per step: approximation ratio r (MaxCut, TSP) or |E - E_exact| (molecules, spins;
                         chemical accuracy dotted)
  (b) convergence cost   the same against the measurement budget (spec 5.3 units, log axis)
  (c) energy             <H> per step, exact ground energy dashed
  (d) circuit cost       CNOTs of the built circuit per step (Pauli gadgets / compiled TSP tour circuits;
                         all-to-all, no routing);
                         parameters as a second panel
  (e) feasibility        P(feasible) per step (constrained problems only)
  (f) dim(DLA)           dim g_k per step (exact; triangles = lower bound when the closure hit its cap)
  (g) metric rank        rank of the circuit's quantum Fisher (Fubini-Study) metric next to the parameter count;
                         the gap = redundant parameters, the growth = what the metric adds against the algebra
  (h) selection signal   best selection score |g| (ADAPT type) or beta = -A (feedback), when logged
  (i) measurements to target   one dot per run (hollow = never reached; plotted at its final budget)
  (j) saturation vs convergence  step where dim g stops growing vs step where the target is reached, per run
  (k) gradient variance  when the runs logged it (E2, `gradvar`)
Each group (default method + pool) is the median over its runs (seeds, instances) with the 25-75 % band.
Written next to the figures: steps.csv and runs.csv (the merged data), so every figure can be rebuilt.
"""

from __future__ import annotations

import os

import numpy as np

from hpcqc.analysis.style import (  # noqa: E402,F401
    COLORS,  # noqa: E402
    GRID,
    INK,
    MUTED,
)


def _num(df, c):
    import pandas as pd

    return pd.to_numeric(df[c], errors="coerce") if c in df else None


def _has(df, c):
    v = _num(df, c)
    return v is not None and v.notna().any()


def run_table(df):
    """One row per run from the step rows: target step and budget, final values, dim g saturation step."""
    import pandas as pd

    rows = []
    for rid, r in df.sort_values("step").groupby("run_id"):
        reached = r[r["reached"].astype(str).str.lower().isin(["true", "1"])] if "reached" in r else r.iloc[0:0]
        q = "m_r" if _has(r, "m_r") else ("m_err" if _has(r, "m_err") else "E")
        out = {
            "run_id": rid,
            "_group": r["_group"].iloc[0],
            "problem": r["problem"].iloc[0] if "problem" in r else "",
            "method": r["method"].iloc[0],
            "seed": r["seed"].iloc[0] if "seed" in r else None,
            "steps": int(r["step"].max()),
            "final_budget": float(_num(r, "budget").iloc[-1]),
            "final_E": float(_num(r, "E").iloc[-1]),
            "final_quality": float(_num(r, q).abs().iloc[-1]) if q == "m_err" else float(_num(r, q).iloc[-1]),
            "quality_key": q.replace("m_", ""),
            "target_step": int(reached["step"].iloc[0]) if len(reached) else None,
            "target_budget": float(_num(reached, "budget").iloc[0]) if len(reached) else None,
            "final_n_params": float(_num(r, "n_params").iloc[-1]) if _has(r, "n_params") else None,
            "final_cnots": float(_num(r, "cnots").iloc[-1]) if _has(r, "cnots") else None,
        }
        if _has(r, "dla_dim"):
            d = _num(r, "dla_dim")
            st = r["dla_status"].astype(str) if "dla_status" in r else None
            ok = d.notna() & (st.isin(["exact", "saturated"]) if st is not None else True)
            if ok.any():
                dmax = d[ok].max()
                out["dla_final"] = float(dmax)
                out["dla_sat_step"] = int(r.loc[ok & (d == dmax), "step"].iloc[0])
        rows.append(out)
    return pd.DataFrame(rows)


def load(paths, where=None, group=("method", "pool")):
    from hpcqc.analysis.plot import _filter, group_label, load_rows

    df = _filter(load_rows(paths), where)
    if df.empty:
        raise SystemExit("no runs (after --where)")
    group = [g for g in group if g in df.columns and df[g].notna().any() and (df[g].astype(str) != "").any()] or [
        "method"
    ]
    df = df.copy()
    df["_group"] = group_label(df, group)
    return df, group


def _panel_curves(ax, sub, y, colour, x="step", absval=False, logy=False):
    from hpcqc.analysis.plot import _on_grid

    for g in sorted(sub["_group"].unique()):
        gd = sub[sub["_group"] == g].copy()
        gd[y] = _num(gd, y).abs() if absval else _num(gd, y)
        gd[x] = _num(gd, x)
        gd = gd[gd[y].notna()]
        if gd.empty:
            continue
        runs = [r for _, r in gd.groupby("run_id")]
        xs, med, lo, hi, _ = _on_grid(runs, x, y, integer=(x == "step"))
        if logy:
            med, lo, hi = (np.where(v > 0, v, np.nan) for v in (med, lo, hi))
        ax.plot(
            xs, med, color=colour[g], lw=2, marker="o" if len(xs) == 1 else None, ms=6, label=f"{g} (n={len(runs)})"
        )
        if len(runs) > 1:
            ax.fill_between(xs, lo, hi, color=colour[g], alpha=0.18, lw=0)
    if logy:
        ax.set_yscale("log")


def _style(ax, title, xl, yl):
    from hpcqc.analysis.style import style_axes as st

    st(ax)
    ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    ax.set_xlabel(xl, fontsize=8.5)
    ax.set_ylabel(yl, fontsize=8.5)


def dashboard(df, runs, colour, facet_value, out, title=None, adapter_hist=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    sub = df
    kind = str(sub["kind"].iloc[0]) if "kind" in sub else ""
    qcol = "m_r" if _has(sub, "m_r") else ("m_err" if _has(sub, "m_err") else None)
    panels = []
    if qcol:
        panels += ["conv", "cost"]
    panels.append("energy")
    if _has(sub, "cnots"):
        panels.append("cnots")
    if _has(sub, "n_params"):
        panels.append("params")
    if _has(sub, "m_feas") and _num(sub, "m_feas").min() < 0.9999999:
        panels.append("feas")
    if (_has(sub, "dla_dim") and (_num(sub, "dla_dim") > 0).any()) or (
        _has(sub, "dla_lower_bound") and (_num(sub, "dla_lower_bound") > 0).any()
    ):
        panels.append("dla")
    if _has(sub, "metric_rank"):
        panels.append("rank")
    if (_has(sub, "score_top") and _num(sub, "score_top").abs().max() > 1e-12) or (
        _has(sub, "feedback_beta") and _num(sub, "feedback_beta").abs().max() > 0
    ):
        panels.append("signal")
    if adapter_hist:
        panels.append("search")
    if len(runs) and runs["final_budget"].notna().any() and qcol:
        panels.append("target")
    if "dla_sat_step" in runs and runs["dla_sat_step"].notna().any() and runs["target_step"].notna().any():
        panels.append("satconv")
    if _has(sub, "gradvar") or _has(sub, "m_gradvar"):
        panels.append("gradvar")
    cols = 3
    rows_n = (len(panels) + cols - 1) // cols
    fig, axs = plt.subplots(rows_n, cols, figsize=(15, 3.7 * rows_n + 0.6), squeeze=False)
    E0 = _num(sub, "E_exact").dropna().iloc[0] if _has(sub, "E_exact") else None
    mol = kind == "molecule"
    for ax, p in zip(axs.ravel(), panels):
        try:
            _draw(ax, p, sub, runs, colour, qcol, mol, E0, adapter_hist)
        except Exception as e:  # noqa: BLE001 - one bad panel must not lose the figure
            ax.cla()
            ax.text(
                0.5,
                0.5,
                f"panel '{p}' failed:\n{type(e).__name__}: {e}"[:200],
                ha="center",
                va="center",
                fontsize=8,
                color=MUTED,
                transform=ax.transAxes,
                wrap=True,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            continue
        if ax.get_xlabel() in ("step", "layer"):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if p in ("cnots", "params", "rank"):
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axs.ravel()[len(panels) :]:
        ax.axis("off")
    return _finish_fig(fig, plt, sub, runs, colour, title, facet_value, out)


def _draw(ax, p, sub, runs, colour, qcol, mol, E0, adapter_hist):
    if True:
        if p == "conv":
            if qcol == "m_r":
                _panel_curves(ax, sub, "m_r", colour)
                _style(ax, "(a) convergence", "step", "approximation ratio r")
            else:
                _panel_curves(ax, sub, "m_err", colour, absval=True, logy=True)
                _style(ax, "(a) convergence", "step", "|E − E_exact|" + (" (Ha)" if mol else ""))
                if mol:
                    ax.axhline(1.6e-3, color=MUTED, ls=":", lw=1)
        elif p == "cost":
            _panel_curves(ax, sub, qcol, colour, x="budget", absval=qcol == "m_err", logy=qcol == "m_err")
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlim(left=0)
            _style(
                ax,
                "(b) convergence cost",
                "measurements (budget units, log)",
                "r" if qcol == "m_r" else "|E − E_exact|",
            )
            if mol:
                ax.axhline(1.6e-3, color=MUTED, ls=":", lw=1)
        elif p == "energy":
            _panel_curves(ax, sub, "E", colour)
            if E0 is not None:
                ax.axhline(E0, color=MUTED, ls="--", lw=1)
                ax.text(
                    1.0,
                    E0,
                    "exact ",
                    color=MUTED,
                    fontsize=8,
                    ha="right",
                    va="bottom",
                    transform=ax.get_yaxis_transform(),
                )
            _style(ax, "(c) energy", "step", "<H>")
        elif p == "cnots":
            _panel_curves(ax, sub, "cnots", colour)
            _style(ax, "(d) circuit cost: CNOTs", "step", "CNOTs (Pauli-gadget count)")
        elif p == "params":
            _panel_curves(ax, sub, "n_params", colour)
            _style(ax, "(d') circuit cost: parameters", "step", "parameters")
        elif p == "feas":
            _panel_curves(ax, sub, "m_feas", colour)
            ax.set_ylim(-0.02, 1.05)
            _style(ax, "(e) feasibility", "step", "P(feasible)")
        elif p == "dla":
            s2 = sub.copy()
            ok = s2["dla_status"].astype(str).isin(["exact", "saturated"]) if "dla_status" in s2 else True
            s2["_dim"] = np.where(ok, _num(s2, "dla_dim"), np.nan)
            s2["_dim"] = s2["_dim"].where(s2["_dim"] > 0)
            _panel_curves(ax, s2, "_dim", colour, logy=True)
            lb = s2[~ok & _num(s2, "dla_lower_bound").notna()] if "dla_status" in s2 else s2.iloc[0:0]
            for g in lb["_group"].unique() if len(lb) else []:
                gg = lb[lb["_group"] == g]
                ax.plot(
                    _num(gg, "step"),
                    _num(gg, "dla_lower_bound"),
                    ls="none",
                    marker="^",
                    ms=5,
                    color=colour[g],
                    alpha=0.6,
                )
            _style(ax, "(f) dim(DLA)", "step", "dim g_k  (▲ lower bound)")
            ax.set_yscale("log")
        elif p == "rank":
            _panel_curves(ax, sub, "metric_rank", colour)
            for g in sorted(sub["_group"].unique()):
                gd = sub[sub["_group"] == g]
                m = gd.groupby("step")["n_params"].median() if "n_params" in gd else None
                if m is not None:
                    ax.plot(m.index, m.values, color=colour[g], lw=1, ls=":", alpha=0.8)
            _style(ax, "(g) metric rank (dotted: parameters)", "step", "rank of the QFI metric")
        elif p == "signal":
            if _has(sub, "score_top"):
                _panel_curves(ax, sub, "score_top", colour, absval=True, logy=True)
                _style(ax, "(h) selection signal", "step", "best score |g| (or |nu|)")
            else:
                _panel_curves(ax, sub, "feedback_beta", colour)
                _style(ax, "(h) feedback signal", "layer", "beta_{k+1} = −A_k")
        elif p == "search":
            for g, (xs, ys) in adapter_hist.items():
                ax.plot(xs, ys, color=colour.get(g, COLORS[0]), lw=1.2, alpha=0.8, label=g)
            if E0 is not None:
                ax.axhline(E0, color=MUTED, ls="--", lw=1)
            _style(ax, "(h) search training curve", "training evaluation", "energy seen by the search")
        elif p == "target":
            gs = sorted(runs["_group"].unique())
            for i, g in enumerate(gs):
                rg = runs[runs["_group"] == g]
                hit = rg[rg["target_budget"].notna()]
                miss = rg[rg["target_budget"].isna()]
                ax.plot(hit["target_budget"], [i] * len(hit), "o", color=colour[g], ms=7, alpha=0.85)
                ax.plot(miss["final_budget"], [i] * len(miss), "o", mfc="white", mec=colour[g], ms=7, mew=1.5)
                if len(hit) > 1:
                    ax.plot([hit["target_budget"].median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=2)
            ax.set_yticks(range(len(gs)))
            ax.set_yticklabels(gs, fontsize=7.5)
            ax.set_xscale("log")
            ax.set_ylim(-0.6, len(gs) - 0.4)
            _style(ax, "(i) measurements to target (hollow: never)", "budget units (log)", "")
        elif p == "satconv":
            rr = runs[runs["dla_sat_step"].notna() & runs["target_step"].notna()]
            for g in sorted(rr["_group"].unique()):
                q = rr[rr["_group"] == g]
                ax.plot(q["dla_sat_step"], q["target_step"], "o", color=colour[g], ms=7, alpha=0.85)
            m = float(np.nanmax([rr["dla_sat_step"].max(), rr["target_step"].max(), 1]))
            ax.plot([0, m], [0, m], color=MUTED, ls="--", lw=1)
            ax.text(m, m, " same step", color=MUTED, fontsize=8, va="bottom", ha="right")
            _style(
                ax,
                "(j) dim g saturation vs convergence",
                "step where dim g stops growing",
                "step where the target is reached",
            )
        elif p == "gradvar":
            c = "gradvar" if _has(sub, "gradvar") else "m_gradvar"
            _panel_curves(ax, sub, c, colour, logy=True)
            _style(ax, "(k) gradient variance", "step", "Var[∂E/∂θ]")


def _finish_fig(fig, plt, sub, runs, colour, title, facet_value, out):
    handles, labels = [], []
    for g, c in colour.items():
        if g in set(sub["_group"]):
            n = runs[runs["_group"] == g].shape[0] if len(runs) else 0
            handles.append(plt.Line2D([], [], color=c, lw=2.5))
            labels.append(f"{g}  (n={n})")
    import textwrap

    head = title or f"{facet_value}"
    head = "\n".join(textwrap.wrap(head + "   ·   line = median over runs, band = 25–75 %", 150))
    fig.suptitle(head, fontsize=10.5, color=INK, x=0.01, y=0.995, ha="left", va="top")
    fig.legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        fontsize=8,
        frameon=False,
        ncol=min(4, max(1, len(labels))),
    )
    top = 1 - (0.45 + 0.18 * head.count("\n") + 0.16 * ((len(labels) - 1) // 4)) / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out, dpi=125)
    plt.close(fig)
    return out


def _adapter_histories(paths, df):
    from hpcqc.analysis.export import _load, find_runs

    out = {}
    ids = set(df["run_id"]) if "run_id" in df else set()
    for p in paths:
        if p.endswith(".csv"):
            continue
        for f in find_runs([p]):
            js = _load(f)
            if js is None or js.get("run_id") not in ids:
                continue
            ex = (js["steps"][-1].get("extra") or {}) if js["steps"] else {}
            h = ex.get("adapter_history")
            if h:
                g = df.loc[df["run_id"] == js["run_id"], "_group"].iloc[0]
                out[g] = (ex.get("adapter_history_x") or list(range(len(h))), h)
    return out


def make_figures(paths, out_dir=None, where=None, group=("method", "pool"), facet="problem", title=None, name=None):
    df, group = load(paths, where, group)
    out_dir = out_dir or (paths[0] if os.path.isdir(paths[0]) else os.path.dirname(paths[0]) or ".")
    os.makedirs(out_dir, exist_ok=True)
    runs = run_table(df)
    df.drop(columns=["_group"]).to_csv(os.path.join(out_dir, "steps.csv"), index=False)
    runs.to_csv(os.path.join(out_dir, "runs.csv"), index=False)
    groups = sorted(df["_group"].unique())
    colour = {g: COLORS[i % len(COLORS)] for i, g in enumerate(groups)}
    if len(groups) > len(COLORS):
        print(f"warning: {len(groups)} groups share {len(COLORS)} colours; narrow with --where / --group")
    hists = _adapter_histories(paths, df)
    outs = []
    fvals = sorted(df[facet].astype(str).unique()) if facet and facet in df else [None]
    for fv in fvals:
        sub = df if fv is None else df[df[facet].astype(str) == fv]
        rs = runs[runs["run_id"].isin(sub["run_id"].unique())]
        fname = name or ("dashboard" if len(fvals) == 1 else f"dashboard_{_safe(fv)}")
        out = os.path.join(out_dir, fname + ".png")
        h = {g: v for g, v in hists.items() if g in set(sub["_group"])}
        t = title or f"{fv or 'all runs'}  ·  grouped by {', '.join(group)}  ·  {sub['run_id'].nunique()} runs"
        outs.append(dashboard(sub, rs, colour, fv, out, title=t, adapter_hist=h))
    return outs


def _safe(s):
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(s))[:60]


def figures_main(a):
    outs = make_figures(a.paths, a.out, a.where, a.group.split(","), None if a.facet == "none" else a.facet, a.title)
    for o in outs:
        print("figure:", o)
    d = a.out or (a.paths[0] if os.path.isdir(a.paths[0]) else os.path.dirname(a.paths[0]))
    print("data:   ", os.path.join(d, "steps.csv"), "and runs.csv")


def add_parser(sub):
    p = sub.add_parser(
        "figures",
        help="the standard metric figures from result directories or CSVs (combinable)",
        description=__doc__,
        formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
    )
    p.add_argument("paths", nargs="+", help="result directories (recursive), run JSONs or CSVs from `hpcqc export`")
    p.add_argument("--out", help="output directory (default: the first directory)")
    p.add_argument("--group", default="method,pool", help="columns that define a curve")
    p.add_argument("--facet", default="problem", help="one dashboard per value ('none' for one)")
    p.add_argument("--where", action="append", help="filter col=a,b or col~text (repeatable)")
    p.add_argument("--title")
    p.set_defaults(f=figures_main)
    return p
