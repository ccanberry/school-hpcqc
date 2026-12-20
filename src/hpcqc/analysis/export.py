"""Flatten run JSONs into CSV, for your own plots or for merging runs from different places.

  hpcqc export results/demo/random_adapt                       -> results/demo/random_adapt/steps.csv
  hpcqc export results/demo results/probe/p3 --out all.csv     one long table over every run found (recursive)
  hpcqc export results/demo --runs --out runs.csv              one row per run (final values) instead of per step

The JSON stays the source of truth (plan rule 5); the CSV is a derived view and can always be rebuilt from it.
Steps table: one row per (run, step). Run columns repeat on every row, so tables from different directories can
simply be concatenated (pandas.concat, or `cat` without the header lines) and grouped by method / problem / seed.
"""

from __future__ import annotations

import csv
import glob
import json
import os

RUN_COLS = [
    "run_id",
    "config",
    "method",
    "family",
    "pool",
    "seed",
    "method_params",
    "optimizer",
    "problem",
    "kind",
    "n_qubits",
    "dim_space",
    "E_exact",
    "device",
    "stop_reason",
    "stall",
]
STEP_COLS = [
    "step",
    "E",
    "dE",
    "dH",
    "sel_dH",
    "s_chosen",
    "n_params",
    "n_layers",
    "n_cost_layers",
    "cnots",
    "budget",
    "budget_step",
    "budget_sel",
    "wall_s",
    "chosen",
    "score_top",
    "score_2nd",
    "sel_margin",
    "dla_dim",
    "dla_lower_bound",
    "dla_status",
    "dla_block_size",
    "dla_dim_block",
    "metric_rank",
    "n_generators",
    "reached",
    "pruned",
    "feedback_beta",
    "feedback_A",
]


def find_runs(paths):
    out = []
    for p in paths:
        if os.path.isfile(p):
            out.append(p)
            continue
        for f in sorted(glob.glob(os.path.join(p, "**", "*.json"), recursive=True)):
            b = os.path.basename(f)
            if b in ("status.json", "walls.json") or "/traces/" in f:
                continue
            out.append(f)
    return out


def _load(f):
    try:
        js = json.load(open(f, encoding="utf-8"))
    except Exception:  # noqa: BLE001 - skip half-written or foreign JSON
        return None
    return js if isinstance(js, dict) and "steps" in js and "method" in js else None


def run_info(js):
    from hpcqc.methods.registry import REGISTRY, load_methods

    load_methods()
    m, pr = js["method"], js.get("problem") or {}
    params = dict(m.get("params") or {})
    name = m.get("name")
    return {
        "run_id": js.get("run_id"),
        "config": js.get("config_name"),
        "method": name,
        "family": REGISTRY[name].family if name in REGISTRY else m.get("family"),
        "pool": params.get("pool"),
        "seed": params.get("seed", 0),
        "method_params": json.dumps(
            {k: v for k, v in params.items() if k not in ("pool", "seed")}, sort_keys=True, default=str
        ),
        "optimizer": (js.get("optimizer") or {}).get("name"),
        "problem": pr.get("name"),
        "kind": pr.get("kind"),
        "n_qubits": pr.get("n"),
        "dim_space": pr.get("d"),
        "E_exact": pr.get("E0"),
        "device": (js.get("backend") or {}).get("device_used") or (js.get("backend") or {}).get("device"),
        "stop_reason": (js.get("final") or {}).get("stop_reason"),
        "stall": ((js.get("final") or {}).get("stall") or {}).get("wall"),
    }


def step_rows(js):
    base = run_info(js)
    rows = []
    E_prev = None
    for s in js["steps"]:
        selinfo = s.get("selection") or {}
        sel = selinfo.get("top") or []
        t1 = abs(sel[0][1]) if sel and sel[0][1] is not None else None
        t2 = abs(sel[1][1]) if len(sel) > 1 and sel[1][1] is not None else None
        E = s.get("E")
        dla = s.get("dla") or {}
        fb = s.get("feedback") or {}
        beta = fb.get("beta_next")
        r = dict(base)
        r.update(
            {
                "step": s.get("step"),
                "E": E,
                "dE": (E_prev - E) if (E_prev is not None and E is not None) else None,
                "dH": s.get("dH"),
                "sel_dH": selinfo.get("dH"),
                "s_chosen": selinfo.get("s_chosen"),
                "n_params": s.get("n_params"),
                "n_layers": s.get("n_layers"),
                "cnots": s.get("cnots"),
                "n_cost_layers": s.get("n_cost_layers"),
                "budget": s.get("budget"),
                "budget_step": s.get("budget_step"),
                "budget_sel": s.get("budget_sel"),
                "wall_s": s.get("wall_s"),
                "chosen": " ".join(map(str, s.get("chosen") or [])),
                "score_top": sel[0][1] if sel else None,
                "score_2nd": sel[1][1] if len(sel) > 1 else None,
                "sel_margin": (t1 - t2) / t1 if (t1 and t2 is not None) else None,
                "dla_dim": dla.get("dim"),
                "dla_lower_bound": dla.get("lower_bound"),
                "dla_status": dla.get("status"),
                "dla_block_size": dla.get("block_size"),
                "dla_dim_block": dla.get("dim_block"),
                "metric_rank": s.get("metric_rank"),
                "n_generators": s.get("n_generators"),
                "reached": s.get("reached"),
                "pruned": bool((s.get("prune") or {}).get("removed")),
                "feedback_beta": beta if not isinstance(beta, list) else None,
                "feedback_A": fb.get("A", fb.get("A_max")),
            }
        )
        for k, v in (s.get("metrics") or {}).items():  # r, p_opt, err, feas, leak, ... as m_<key>
            if not isinstance(v, (list, dict)):
                r[f"m_{k}"] = v
        rows.append(r)
        E_prev = E if E is not None else E_prev
    return rows


def run_row(js):
    r = run_info(js)
    fin = js.get("final") or {}
    for k in ("E", "steps", "n_params", "n_layers", "stop_reason", "reached", "wall_s", "total_wall_s"):
        r[f"final_{k}"] = fin.get(k)
    b = fin.get("budget")
    r["final_budget"] = b.get("total", b.get("used")) if isinstance(b, dict) else b
    if isinstance(b, dict) and isinstance(b.get("by_event"), dict):
        r["final_budget_selection"] = (
            b["by_event"].get("pool_candidate", 0)
            + b["by_event"].get("metric_element", 0)
            + b["by_event"].get("metric_diag", 0)
        )
    fh = fin.get("first_hit") or {}
    r["first_hit_step"], r["first_hit_budget"] = fh.get("step"), fh.get("budget")
    df = fin.get("dla_final") or {}
    last = (js.get("steps") or [{}])[-1]
    ld = last.get("dla") or {}
    r["final_dla_dim"], r["final_dla_status"] = df.get("dim", ld.get("dim")), df.get("status", ld.get("status"))
    r["final_cnots"], r["final_metric_rank"] = last.get("cnots"), last.get("metric_rank")
    for k, v in (fin.get("metrics") or {}).items():
        if not isinstance(v, (list, dict)):
            r[f"final_m_{k}"] = v
    return r


def write_csv(rows, out):
    if not rows:
        return None
    first = RUN_COLS + STEP_COLS
    keys = [k for k in first if any(k in r for r in rows)]
    keys += sorted({k for r in rows for k in r} - set(keys))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    return out


def export(paths, out=None, runs=False):
    files = find_runs(paths)
    rows, n = [], 0
    for f in files:
        js = _load(f)
        if js is None:
            continue
        n += 1
        rows += [run_row(js)] if runs else step_rows(js)
    if out is None:
        d = paths[0] if os.path.isdir(paths[0]) else os.path.dirname(paths[0])
        out = os.path.join(d, "runs.csv" if runs else "steps.csv")
    return write_csv(rows, out), n, len(rows)


def export_main(a):
    out, n, nr = export(a.paths, a.out, a.runs)
    if out is None:
        raise SystemExit("no run JSON found under " + ", ".join(a.paths))
    print(f"{n} runs, {nr} rows -> {out}")


def add_parser(sub):
    p = sub.add_parser(
        "export",
        help="flatten run JSONs into one CSV",
        description=__doc__,
        formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
    )
    p.add_argument("paths", nargs="+", help="run JSON files or directories (searched recursively)")
    p.add_argument("--out", help="CSV path (default: steps.csv / runs.csv in the first directory)")
    p.add_argument("--runs", action="store_true", help="one row per run with final values")
    p.set_defaults(f=export_main)
    return p
