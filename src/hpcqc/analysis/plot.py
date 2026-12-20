"""Combine runs from any number of places into one figure (the experiment workflow).

Typical use: run an experiment in parallel pieces (`hpcqc run cfg --shard i/N`, laptop and A100 jobs, different
days), copy the result directories next to each other, then

  hpcqc plot results/e1_part1 results/e1_part2 --x budget --y r --group method,pool --facet problem
  hpcqc plot results/demo/random_adapt results/demo/adapt_vqe --y err            (molecules: log axis)
  hpcqc plot merged.csv --y dla_dim --x step                                      (CSV from `hpcqc export` works too)
  hpcqc plot results/probe/p3 --where method=adapt_qaoa,random_adapt --where problem~tsp5 --y r

Each group (default: method + pool) is drawn as the median over its runs (seeds / instances) with the 25-75 %
band; the legend shows how many runs each group has. A run that stopped early keeps its last value (it has
converged or stopped; the curve does not drop out). The plotted numbers are written next to the figure as
<out>.csv, so the figure can be rebuilt or re-styled elsewhere.

--y accepts any column of `hpcqc export`: r, p_opt, err, feas, leak, E (metrics are looked up as m_<name>),
dla_dim, metric_rank, n_params, n_layers, budget, wall_s, score_top, ...
--x accepts step, budget, wall_s (or any numeric column).
"""

from __future__ import annotations

import os

import numpy as np

from hpcqc.analysis.style import COLORS  # noqa: E402

LOG_Y = {"err", "m_err", "dla_dim", "dla_lower_bound", "score_top", "m_leak"}


def group_label(df, group):
    """'method / pool' per row, leaving out empty parts (missing pool, None, NaN)."""
    import pandas as pd

    def one(row):
        return " / ".join(str(v) for v in row if pd.notna(v) and str(v) not in ("", "None", "nan"))

    return df[list(group)].apply(one, axis=1)


def _folder_steps(p):
    """The step table of one result folder (or run file), from the disk cache when no run file changed."""
    import pandas as pd

    from hpcqc.analysis import cache, export

    files = export.find_runs([p])

    def build():
        rows = []
        for f in files:
            js = export._load(f)
            if js is not None:
                rows += export.step_rows(js)
        return pd.DataFrame(rows)

    return cache.cached("steps", p, files, cache.code_key(export), build)


def load_rows(paths):
    import pandas as pd

    frames = [pd.read_csv(p) for p in paths if p.endswith(".csv")]
    frames += [d for p in paths if not p.endswith(".csv") for d in [_folder_steps(p)] if len(d)]
    if not frames:
        raise SystemExit("no runs found in " + ", ".join(paths))
    df = pd.concat(frames, ignore_index=True)
    if len(frames) > 1:  # a column empty in one folder (all None) makes the joined column "object": numbers back
        df = df.infer_objects()
    return df.drop_duplicates(subset=["run_id", "step"], keep="last") if "run_id" in df else df


def _col(df, name):
    for c in (name, f"m_{name}"):
        if c in df.columns:
            return c
    raise SystemExit(f"no column '{name}' (have: {', '.join(sorted(map(str, df.columns)))})")


def _filter(df, wheres):
    for w in wheres or []:
        if "~" in w:
            k, v = w.split("~", 1)
            df = df[df[_col(df, k)].astype(str).str.contains(v, regex=False)]
        else:
            k, v = w.split("=", 1)
            df = df[df[_col(df, k)].astype(str).isin(v.split(","))]
    return df


def _on_grid(runs, x, y, integer):
    """Median and quartiles of y over runs on a shared x grid; each run holds its last value after it ends."""
    xs = np.unique(np.concatenate([r[x].to_numpy(float) for r in runs]))
    if not integer and len(xs) > 400:
        xs = np.linspace(xs.min(), xs.max(), 400)
    Y = np.full((len(runs), len(xs)), np.nan)
    for i, r in enumerate(runs):
        r = r.sort_values(x)
        rx, ry = r[x].to_numpy(float), r[y].to_numpy(float)
        ok = ~np.isnan(ry)
        rx, ry = rx[ok], ry[ok]
        if not len(rx):
            continue
        idx = np.searchsorted(rx, xs, side="right") - 1  # last value at or before x (step function)
        v = np.where(idx >= 0, ry[np.clip(idx, 0, None)], np.nan)
        Y[i] = v
    with np.errstate(all="ignore"):
        med = np.nanmedian(Y, axis=0)
        lo, hi = np.nanpercentile(Y, 25, axis=0), np.nanpercentile(Y, 75, axis=0)
    n = np.sum(~np.isnan(Y), axis=0)
    return xs, med, lo, hi, n


def plot(
    paths,
    x="step",
    y="r",
    group=("method", "pool"),
    facet="problem",
    where=None,
    out=None,
    title=None,
    logy=None,
    absy=None,
    logx=False,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    from hpcqc.analysis.style import INK, MUTED
    from hpcqc.analysis.style import style_axes as _style

    df = _filter(load_rows(paths), where)
    if df.empty:
        raise SystemExit("nothing left after --where")
    xc, yc = _col(df, x), _col(df, y)
    group = [g for g in group if g in df.columns and df[g].notna().any()] or ["method"]
    df = df.copy()
    df[yc] = pd.to_numeric(df[yc], errors="coerce")
    if absy if absy is not None else yc in ("m_err", "err"):
        df[yc] = df[yc].abs()
    df["_group"] = group_label(df, group)
    facets = sorted(df[facet].astype(str).unique()) if facet and facet in df else ["all"]
    groups = sorted(df["_group"].unique())
    colour = {g: COLORS[i % len(COLORS)] for i, g in enumerate(groups)}
    if len(groups) > len(COLORS):
        print(f"warning: {len(groups)} groups but {len(COLORS)} colours; narrow with --where or --group")
    cols = min(len(facets), 3)
    rows_n = (len(facets) + cols - 1) // cols
    fig, axs = plt.subplots(rows_n, cols, figsize=(5.2 * cols, 3.9 * rows_n), squeeze=False)
    logy = (yc in LOG_Y or y in LOG_Y) if logy is None else logy
    table = []
    for ax, fv in zip(axs.ravel(), facets):
        _style(ax)
        sub = df if fv == "all" else df[df[facet].astype(str) == fv]
        for g in groups:
            gd = sub[sub["_group"] == g]
            if gd.empty:
                continue
            runs = [r for _, r in gd.groupby("run_id")] if "run_id" in gd else [gd]
            xs, med, lo, hi, n = _on_grid(runs, xc, yc, integer=xc == "step")
            if logy:
                med, lo, hi = (np.where(v > 0, v, np.nan) for v in (med, lo, hi))
            lab = f"{g}  (n={len(runs)})"
            ax.plot(xs, med, color=colour[g], lw=2, label=lab, marker="o" if len(xs) == 1 else None)
            if len(runs) > 1:
                ax.fill_between(xs, lo, hi, color=colour[g], alpha=0.18, lw=0)
            for xi, m, l, h, k in zip(xs, med, lo, hi, n):
                table.append(
                    {
                        facet or "facet": fv,
                        "group": g,
                        x: xi,
                        f"{y}_median": m,
                        f"{y}_q25": l,
                        f"{y}_q75": h,
                        "n_runs": int(k),
                    }
                )
        if logy:
            ax.set_yscale("log")
        if logx:
            ax.set_xscale("symlog", linthresh=1.0)
        if yc == "m_err" and "kind" in sub and (sub["kind"] == "molecule").any():
            ax.axhline(1.6e-3, color=MUTED, ls=":", lw=1)  # chemical accuracy
        ax.set_title(fv, loc="left", fontsize=10, color=INK)
        ax.set_xlabel(x)
        ax.set_ylabel(y)
        ax.legend(fontsize=7.5, frameon=False)
    for ax in axs.ravel()[len(facets) :]:
        ax.axis("off")
    nrun = df["run_id"].nunique() if "run_id" in df else len(df)
    import textwrap

    head = (
        title
        or f"{y} vs {x}  ·  grouped by {', '.join(group)}  ·  {nrun} runs  ·  line = median, band = 25-75 % over runs"
    )
    head = "\n".join(textwrap.wrap(head, width=int(fig.get_figwidth() * 13)))
    fig.suptitle(head, fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.045 * (head.count("\n") + 1) * 3.9 / fig.get_figheight()))
    out = out or f"plot_{y}_vs_{x}.png"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=130)
    if out.endswith(".png"):
        fig.savefig(out[:-4] + ".pdf")
    plt.close(fig)
    pd.DataFrame(table).to_csv(os.path.splitext(out)[0] + ".csv", index=False)
    return out


def plot_main(a):
    out = plot(
        a.paths,
        x=a.x,
        y=a.y,
        group=a.group.split(","),
        facet=None if a.facet == "none" else a.facet,
        where=a.where,
        out=a.out,
        title=a.title,
        logy={"yes": True, "no": False}.get(a.log),
        logx=a.logx,
    )
    print("figure:", out, "\ndata:  ", os.path.splitext(out)[0] + ".csv")


def add_parser(sub):
    p = sub.add_parser(
        "plot",
        help="combine runs from several directories / CSVs into one figure",
        description=__doc__,
        formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
    )
    p.add_argument("paths", nargs="+", help="result directories (recursive), run JSONs, or CSVs from `hpcqc export`")
    p.add_argument("--x", default="step")
    p.add_argument("--y", default="r")
    p.add_argument("--group", default="method,pool", help="columns that define a curve (comma list)")
    p.add_argument("--facet", default="problem", help="one panel per value of this column ('none' for one panel)")
    p.add_argument("--where", action="append", help="filter: col=a,b (exact) or col~text (contains); repeatable")
    p.add_argument("--log", choices=["auto", "yes", "no"], default="auto", help="log y axis")
    p.add_argument("--logx", action="store_true", help="log x axis (symlog, so 0 stays visible)")
    p.add_argument("--title")
    p.add_argument("--out", help="figure path (.png; a .pdf and the plotted .csv are written next to it)")
    p.set_defaults(f=plot_main)
    return p
