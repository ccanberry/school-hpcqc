"""Read and compare results: tables on the console, straight from the run JSONs.

  hpcqc results results/my_exp                          one row per run: quality, steps, budget, algebra, time
  hpcqc results results/my_exp --where method=adapt_qaoa --sort final_budget
  hpcqc compare results/my_exp                          one row per problem x method (x pool): medians over seeds
  hpcqc compare results/a results/b --by method,problem --csv cmp.csv

Quality is shown in the problem's own terms: energy error (mHa for molecules, with chemical accuracy 1.6 mHa) or
approximation ratio r and P(optimal) for cost problems, P(feasible) for constrained ones. "to target" columns are
the step / measurement budget at which the run first reached its target (empty = never). Everything is read from
the run JSONs (hpcqc.analysis.export.run_row), so the same tables work on runs from any machine or shard.
"""

from __future__ import annotations

import math

from hpcqc.analysis.export import _load, find_runs, run_row

# column -> (header, format); shown when present in the data
RUN_COLS = [
    ("method", "method", "s"),
    ("pool", "pool", "s"),
    ("problem", "problem", "s"),
    ("seed", "seed", "d"),
    ("final_m_err_mHa", "err mHa", ".3g"),
    ("final_m_err_E", "err", ".3g"),
    ("final_m_r", "r", ".4f"),
    ("final_m_p_opt", "P(opt)", ".3f"),
    ("final_m_feas", "P(feas)", ".3f"),
    ("final_steps", "steps", "d"),
    ("first_hit_step", "hit@step", "d"),
    ("final_budget", "budget", "d"),
    ("first_hit_budget", "hit@budget", "d"),
    ("final_n_params", "params", "d"),
    ("final_cnots", "CNOTs", "d"),
    ("final_dla_dim", "dim g", "d"),
    ("final_metric_rank", "rank", "d"),
    ("final_wall_s", "wall s", ".3g"),
    ("final_stop_reason", "stop", "s"),
]
CMP_METRICS = [  # (column, header, aggregation)
    ("final_m_err_mHa", "err mHa", "median"),
    ("final_m_err_E", "err", "median"),
    ("final_m_r", "r", "median"),
    ("final_m_p_opt", "P(opt)", "median"),
    ("final_m_feas", "P(feas)", "median"),
    ("reached", "reached", "rate"),
    ("first_hit_step", "hit@step", "median"),
    ("first_hit_budget", "hit@budget", "median"),
    ("final_budget", "budget", "median"),
    ("final_n_params", "params", "median"),
    ("final_cnots", "CNOTs", "median"),
    ("final_dla_dim", "dim g", "median"),
    ("final_wall_s", "wall s", "median"),
]


def _folder_runs(p):
    """One row (dict) per run of a result folder, from the disk cache when no run file changed."""
    from hpcqc.analysis import cache, export

    files = find_runs([p])

    def build():
        rows = []
        for f in files:
            js = _load(f)
            if js is not None:
                rows.append({**run_row(js), "path": f})
        return rows

    return cache.cached("runs", p, files, cache.code_key(export), build)


def load(paths, where=None):
    """All runs under `paths` as a DataFrame (one row per run), filtered by `where` (k=v[,v2] or k~substring)."""
    import pandas as pd

    df = pd.DataFrame([r for p in paths for r in _folder_runs(p)])
    if df.empty:
        return df
    if "final_m_err" in df:
        mol = df["kind"] == "molecule"
        df["final_m_err_mHa"] = (df["final_m_err"] * 1e3).where(mol)  # molecules: mHa (chemical accuracy 1.6)
        df["final_m_err_E"] = df["final_m_err"].where(~mol)  # others: in the problem's energy units
    df["reached"] = df["first_hit_step"].notna()
    from hpcqc.analysis.plot import _filter

    return _filter(df, where)


def _cell(v, fmt):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if fmt == "d":
        try:
            return str(int(round(float(v))))
        except (TypeError, ValueError):
            return str(v)
    if fmt == "s":
        return str(v)
    try:
        return format(float(v), fmt)
    except (TypeError, ValueError):
        return str(v)


def render(headers, rows, aligns=None, max_width=48) -> str:
    """Plain-text table (no extra dependency): numbers right-aligned, text left-aligned, long text cut."""
    rows = [[c if len(c) <= max_width else c[: max_width - 1] + "…" for c in r] for r in rows]
    w = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]
    aligns = aligns or ["<"] * len(headers)
    line = lambda cells: "  ".join(f"{c:{a}{n}}" for c, a, n in zip(cells, aligns, w))  # noqa: E731
    return "\n".join([line(headers), "  ".join("-" * n for n in w)] + [line(r) for r in rows])


def results_cells(df, sort=None, cols=None):
    """(headers, rows of formatted cells, aligns): the per-run table, for the console and the GUI."""
    use = [(c, h, f) for c, h, f in RUN_COLS if c in df and df[c].notna().any() and (not cols or c in cols)]
    if sort:
        df = df.sort_values(sort, na_position="last")
    rows = [[_cell(r[c], f) for c, _, f in use] for _, r in df.iterrows()]
    return [h for _, h, _ in use], rows, [">" if f != "s" else "<" for _, _, f in use]


def results_table(df, sort=None, cols=None) -> str:
    if df.empty:
        return "no runs found"
    return render(*results_cells(df, sort, cols))


def compare(df, by=("problem", "method", "pool")):
    """Group runs (over seeds) and aggregate: n, success rate, medians (with [q25, q75] for the quality columns)."""
    import pandas as pd

    by = [b for b in by if b in df and df[b].notna().any()]
    out = []
    for key, g in df.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = {b: k for b, k in zip(by, key)}
        row["runs"] = len(g)
        for c, _, agg in CMP_METRICS:
            if c not in g or g[c].isna().all():
                continue
            s = pd.to_numeric(g[c], errors="coerce") if c != "reached" else g[c].astype(float)
            if agg == "rate":
                row[c] = s.mean()
            else:
                row[c] = s.median()
                if c.startswith("final_m_") and s.notna().sum() > 1:
                    row[c + "_iqr"] = (s.quantile(0.25), s.quantile(0.75))
        out.append(row)
    return pd.DataFrame(out), by


def compare_cells(cmp, by):
    """(headers, rows of formatted cells, aligns): the comparison table, for the console and the GUI."""
    heads, cols = list(by) + ["runs"], [(b, "s") for b in by] + [("runs", "d")]
    for c, h, agg in CMP_METRICS:
        if c in cmp and cmp[c].notna().any():
            heads.append(h + (" %" if agg == "rate" else ""))
            cols.append((c, agg))
    rows = []
    for _, r in cmp.iterrows():
        cells = []
        for c, kind in cols:
            v = r.get(c)
            if kind == "s":
                cells.append(_cell(v, "s"))
            elif kind == "d":
                cells.append(_cell(v, "d"))
            elif kind == "rate":
                cells.append("" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{100 * v:.0f}")
            else:
                txt = _cell(v, ".4g")
                iqr = r.get(c + "_iqr")
                if isinstance(iqr, tuple) and txt:
                    txt += f" [{_cell(iqr[0], '.3g')}, {_cell(iqr[1], '.3g')}]"
                cells.append(txt)
        rows.append(cells)
    return heads, rows, ["<" if k == "s" else ">" for _, k in cols]


def compare_table(cmp, by) -> str:
    if cmp.empty:
        return "no runs found"
    return render(*compare_cells(cmp, by))


def results_main(a):
    df = load(a.paths, a.where)
    if a.csv:
        df.to_csv(a.csv, index=False)
        print(f"{len(df)} runs -> {a.csv}")
    print(results_table(df, a.sort, a.cols.split(",") if a.cols else None))


def compare_main(a):
    df = load(a.paths, a.where)
    cmp, by = compare(df, tuple(a.by.split(",")))
    if a.csv:
        cmp.to_csv(a.csv, index=False)
        print(f"{len(cmp)} groups -> {a.csv}")
    print(compare_table(cmp, by))
    if not cmp.empty:
        print(
            "\nmedians over runs; [q25, q75] for quality columns; reached % = runs that hit the target; "
            "hit@ = step / budget at the first hit"
        )


def add_parsers(sub):
    import argparse

    p = sub.add_parser(
        "results",
        help="one row per run: quality, steps, budget, algebra, time",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("paths", nargs="+", help="result directories or run JSONs (searched recursively)")
    p.add_argument("--where", action="append", help="filter: key=value[,value2] or key~substring (repeatable)")
    p.add_argument("--sort", help="column to sort by, e.g. final_budget or final_m_r")
    p.add_argument("--cols", help="comma list of columns to show")
    p.add_argument("--csv", help="also write the full table (all columns) to this CSV")
    p.set_defaults(f=results_main)
    p = sub.add_parser(
        "compare",
        help="compare methods: medians over seeds per group",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("paths", nargs="+")
    p.add_argument(
        "--by",
        default="problem,method,pool",
        help="group columns (default problem,method,pool; also optimizer, method_params, seed, config, ...)",
    )
    p.add_argument("--where", action="append")
    p.add_argument("--csv")
    p.set_defaults(f=compare_main)
