"""Data for the GUI's Explore view: every logged metric as a column, so any metrics can go on the x and y axes.

    explore_data(paths, where)   step table (one row per run and step) and run table (one row per run), columnar,
                                 with a label and an explanation per column; built from the run JSONs only.
                                 Column "experiment" = the result folder a run came from (to compare experiments),
                                 "experiment_method" = both together, "method_pool" = method and pool.

Derived step columns (added here, not logged): dH_rel = dH / dH at step 0 (the energy spread relative to the start),
redundant = parameters - metric rank, budget_sel_share = selection measurements / all measurements of the step,
dE_rel = dE / |E_0 - E_exact|.
"""

from __future__ import annotations

import math
import os

# key -> (label, explanation). Columns not listed here are shown with their key and no explanation.
METRICS = {
    "step": ("step", "growth step (layer for feedback methods, round for search methods)"),
    "budget": ("measurements (budget units)", "measurement budget spent so far, selection included (spec 5.3)"),
    "wall_s": ("wall time (s)", "seconds since the run started"),
    "E": ("energy <H>", "expectation value of the Hamiltonian"),
    "m_r": ("approximation ratio r", "expected cost / optimum (MaxCut <C>/C_max; TSP L_opt / E[L | feasible])"),
    "m_err": ("energy error", "E - E_exact (Ha for molecules)"),
    "m_p_opt": ("success probability", "probability that one measurement returns an optimal solution"),
    "m_feas": ("feasibility", "probability of a valid solution (constrained problems)"),
    "m_leak": ("leak", "probability outside the right electron number / spin sector (molecules)"),
    "dE": ("energy gain of the step", "E_{k-1} - E_k: how much the step lowered the energy"),
    "dE_rel": ("relative energy gain", "dE / |E_0 - E_exact|: the step's share of the total gap"),
    "dH": ("energy spread dH", "sqrt(<H^2> - <H>^2) of the state after the step; 0 exactly at an eigenstate"),
    "dH_rel": ("dH / dH_0", "energy spread relative to the start: -> 0 when converging to an eigenstate"),
    "sel_dH": ("dH at selection", "energy spread at the state the candidates were scored at"),
    "s_chosen": ("s of chosen operator", "|g| / (2 dH ||G||) in [0, 1]: how much of the possible slope the chosen "
                 "operator sees (FINDINGS 3.12); small s with large dH = stall"),
    "score_top": ("best selection score", "|g| (gradient) or the method's own score of the chosen candidate"),
    "score_2nd": ("2nd selection score", "score of the runner-up candidate"),
    "sel_margin": ("selection margin", "(|best| - |2nd|) / |best|: near 0 = a near tie"),
    "n_params": ("parameters", "number of variational parameters"),
    "n_layers": ("layers", "number of layers / operators in the circuit"),
    "n_cost_layers": ("cost layers", "number of exp(-i g H_C) layers"),
    "cnots": ("CNOTs", "CNOT count of the circuit (Pauli gadgets / compiled TSP circuits, all-to-all)"),
    "metric_rank": ("metric rank", "rank of the quantum Fisher (Fubini-Study) metric: independent directions"),
    "redundant": ("redundant parameters", "parameters - metric rank: angles that add no new direction"),
    "dla_dim": ("dim(DLA)", "exact dimension of the Lie algebra of the circuit's generators"),
    "dla_lower_bound": ("dim(DLA) lower bound", "when the exact closure hit its time / size cap"),
    "dla_block_size": ("reachable block size", "dimension of the subspace the state can reach"),
    "dla_dim_block": ("block algebra dim", "dimension of the algebra restricted to the reachable block"),
    "n_generators": ("distinct generators", "number of distinct operators in the circuit"),
    "budget_step": ("measurements this step", "budget units spent in this step"),
    "budget_sel": ("selection measurements", "budget units spent on scoring candidates in this step"),
    "budget_sel_share": ("selection share", "selection measurements / all measurements of the step"),
    "feedback_beta": ("feedback beta", "next feedback angle beta = -A (FALQON type)"),
    "feedback_A": ("feedback signal A", "<i[H_d, H_p]> (FALQON type)"),
    "n_qubits": ("qubits", "problem size in qubits"),
    "dim_space": ("Hilbert space dim", "dimension of the simulated space"),
    "seed": ("seed", "method seed"),
    "experiment": ("experiment", "the result folder the run came from"),
    "experiment_method": ("experiment · method", "result folder and method together"),
    "method_pool": ("method · pool", "method and operator pool together (variants of one method)"),
    # run table
    "steps": ("steps", "steps the run made"),
    "final_budget": ("final measurements", "budget used by the whole run"),
    "final_E": ("final energy", ""),
    "final_quality": ("final quality", "r (combinatorial) or |error| (molecules, spins)"),
    "target_step": ("step to target", "first step at the target (empty: never)"),
    "target_budget": ("measurements to target", "convergence cost: budget at the first step at the target"),
    "final_n_params": ("final parameters", ""),
    "final_cnots": ("final CNOTs", ""),
    "dla_final": ("final dim(DLA)", ""),
    "dla_sat_step": ("DLA saturation step", "step where dim(DLA) stops growing"),
}
CATEGORICAL = [
    "experiment", "experiment_method", "method_pool", "method", "family", "pool", "problem", "kind", "optimizer",
    "seed", "run_id", "config", "stop_class", "stall", "stop_reason", "dla_status", "chosen", "device", "method_params",
]  # fmt: skip


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _derive(df):
    import pandas as pd

    df = df.sort_values(["run_id", "step"]).copy()
    num = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else None  # noqa: E731
    if "dH" in df:
        d0 = df.groupby("run_id")["dH"].transform(lambda s: pd.to_numeric(s, errors="coerce").iloc[0])
        df["dH_rel"] = num("dH") / d0.where(d0 > 0)
    if "n_params" in df and "metric_rank" in df:
        df["redundant"] = num("n_params") - num("metric_rank")
    if "budget_sel" in df and "budget_step" in df:
        bs = num("budget_step")
        df["budget_sel_share"] = num("budget_sel") / bs.where(bs > 0)
    if "dE" in df and "E_exact" in df:
        e0 = df.groupby("run_id")["E"].transform(lambda s: pd.to_numeric(s, errors="coerce").iloc[0])
        gap = (e0 - num("E_exact")).abs()
        df["dE_rel"] = num("dE") / gap.where(gap > 0)
    return df


def _columnar(df, cats):
    cols, data = [], {}
    for c in df.columns:
        if c.startswith("_"):
            continue
        s = df[c]
        is_cat = c in cats
        if not is_cat:
            v = [_num(x) for x in s.tolist()]
            if all(x is None for x in v):
                if s.notna().any() and s.astype(str).str.len().gt(0).any():
                    is_cat = True
                else:
                    continue
        if is_cat:
            v = ["" if (x is None or (isinstance(x, float) and math.isnan(x))) else str(x) for x in s.tolist()]
            if not any(v):
                continue
        lab, desc = METRICS.get(c, (c[2:] if c.startswith("m_") else c, ""))
        cols.append({"key": c, "label": lab, "desc": desc, "kind": "cat" if is_cat else "num",
                     "n": len(set(v)) if is_cat else sum(x is not None for x in v)})  # fmt: skip
        data[c] = v
    return {"cols": cols, "data": data, "n": len(df)}


def _names(paths):
    """Short experiment name per folder: the leaf name, or parent/leaf when two leaves are equal."""
    names = [os.path.basename(os.path.normpath(p)) for p in paths]
    if len(set(names)) < len(names):
        names = [os.path.join(*os.path.normpath(p).split(os.sep)[-2:]) for p in paths]
    return names


def explore_data(paths, where=None) -> dict:
    import pandas as pd

    from hpcqc.analysis.figures import load, load_stalls, run_table

    frames = []
    for p, name in zip(paths, _names(paths)):  # one folder at a time: the same run id may exist in two experiments
        try:
            d, _ = load([p], where, ("method", "pool"))
        except SystemExit:
            continue
        d["experiment"] = name
        frames.append(d)
    if not frames:
        raise ValueError("no runs in " + ", ".join(paths))
    df = pd.concat(frames, ignore_index=True)
    stalls = load_stalls(paths)
    if df.groupby("run_id")["experiment"].nunique().max() > 1:  # keep the runs of different experiments apart
        stalls = {f"{e}/{r}": w for r, w in stalls.items() for e in df["experiment"].unique()}
        df["run_id"] = df["experiment"] + "/" + df["run_id"].astype(str)
    df["experiment_method"] = df["experiment"] + " · " + df["method"].astype(str)
    df["method_pool"] = df["method"].astype(str)
    if "pool" in df:
        pool = df["pool"].fillna("").astype(str)
        df["method_pool"] += (" · " + pool).where(pool != "", "")
    runs = run_table(df, stalls)
    info = df.drop_duplicates("run_id").set_index("run_id")
    for c in ("experiment", "experiment_method", "method_pool", "family", "pool", "kind", "optimizer", "n_qubits"):
        if c in info and c not in runs:
            runs[c] = runs["run_id"].map(info[c])
    df = _derive(df)
    if len(runs) and "stop_class" in runs:
        df["stop_class"] = df["run_id"].map(runs.set_index("run_id")["stop_class"])
    return {"steps": _columnar(df, set(CATEGORICAL)), "runs": _columnar(runs, set(CATEGORICAL))}


def _pack(table):
    """The same table in a compact form for the page: a number column as base64 little-endian float32 (float64 when
    float32 would change large integers), NaN = missing; a text column as its distinct values plus one index per row
    (a run id of 200 characters is sent once, not once per step)."""
    import base64

    import numpy as np

    data = {}
    for c in table["cols"]:
        v = table["data"][c["key"]]
        if c["kind"] == "cat":
            levels = list(dict.fromkeys(v))
            pos = {x: i for i, x in enumerate(levels)}
            ix = np.fromiter((pos[x] for x in v), dtype="<u4", count=len(v))
            data[c["key"]] = {"levels": levels, "ix": base64.b64encode(ix.tobytes()).decode()}
        else:
            a = np.array([math.nan if x is None else x for x in v], dtype="<f8")
            with np.errstate(over="ignore"):
                b = a.astype("<f4")
            ok = ~np.isnan(a)
            whole = ok & (a == np.round(a))
            exact = np.array_equal(b[whole].astype("<f8"), a[whole]) and np.isfinite(b[ok]).all()
            exact = exact and not (ok & (a != 0) & (b == 0)).any()  # tiny values would become 0 (log axes drop them)
            data[c["key"]] = {"f": 4 if exact else 8, "v": base64.b64encode((b if exact else a).tobytes()).decode()}
    return {**table, "data": data}


def explore_json(paths) -> bytes:
    """explore_data of whole folders, packed, as JSON bytes; cached on disk until a run file or this code changes."""
    import json

    from hpcqc.analysis import cache, explore, export, figures, plot

    def build():
        d = explore_data(paths)
        return json.dumps({"packed": True, "steps": _pack(d["steps"]), "runs": _pack(d["runs"])}).encode()

    return cache.cached("explore", "|".join(sorted(map(os.path.realpath, paths))), export.find_runs(paths),
                        cache.code_key(export, figures, plot, explore), build)  # fmt: skip
