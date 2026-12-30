"""`hpcqc probe p1|p2|p3|p4` (plan Section 6) and the feasibility report builder.

Each probe (unless --summarize-only) runs its config in probe_configs/, then reduces the run JSONs to
reports/generated/probe_pX.json. `hpcqc report feasibility` turns those JSONs (and D1) into
reports/generated/feasibility.md.
Figures and tables are built from JSON only.

P1  runtime of the planned E1: every core E1 arm on calibration instances 1090/1091; wall time, budget, steps,
    target reached, DLA overhead; extrapolated to the 1290 E1 runs (spec 10).
P2  DLA walls: `dla_cli.measure` per (family, size, generator set, rung) in isolated subprocesses with caps; a
    rung that timed out (or hit the memory cap) at one size is not tried at larger sizes of the same set.
P3  does the DLA say anything: growth profiles + fixed-depth gradient variance; Spearman correlations.
P4  DLA-in-the-loop quick test: each variant against its base on the same instance.
"""

from __future__ import annotations

import csv
import glob
import json
import math
import os
import time
from collections import defaultdict

import numpy as np

from hpcqc import paths

CFG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_configs")

# spec 10, E1 table: arm -> seeds per instance; instances per size
E1_SEEDS = {"qaoa_layerwise": 3, "random_adapt": 5}
E1_INSTANCES_PER_SIZE = {"maxcut": 10, "tsp_penalty": 10, "tsp_ringxy": 10, "tsp_feasible": 10}


# ---------------------------------------------------------------- run JSON reduction


def load_runs(d):
    out = []
    for f in sorted(glob.glob(os.path.join(d, "*.json"))):
        try:
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
        except Exception:
            continue
        if isinstance(r, dict) and "run_id" in r and "steps" in r:  # run files only (not gradvar.json etc.)
            out.append(r)
    return out


def family_of(r):
    ps = r.get("problem_spec", {})
    pr = r["problem"]
    t = ps.get("type") or ("tsp" if "tsp" in pr.get("tags", []) else pr.get("kind"))
    if t == "tsp" or "tsp" in pr.get("tags", []):
        enc = ps.get("encoding", "feasible" if pr["kind"] == "feasible" else "onehot_penalty")
        return {"feasible": "tsp_feasible", "onehot_penalty": "tsp_penalty", "onehot_ring_xy": "tsp_ringxy"}.get(
            enc, enc
        )
    if "molecule" in pr.get("tags", []) or pr["kind"] == "molecule":
        return "molecule"
    if "chain" in pr.get("tags", []):
        return pr.get("graph", "chain")
    if "maxcut" in pr.get("tags", []):
        return "maxcut"
    return pr.get("kind")


def size_of(r):
    ps = r.get("problem_spec", {})
    return ps.get("cities") or ps.get("n") or r["problem"].get("cities") or r["problem"].get("n")


def arm_of(r):
    p = r["method"].get("params", {})
    lab = r["method"]["name"]
    if r.get("run_id", "").find("adapt_symfilter") >= 0:
        lab = "adapt_symfilter"
    pool = p.get("pool")
    extra = ""
    for k in ("dla_c", "dla_lambda"):
        if (
            k in p
            and r["method"]["name"] in ("adapt_dla_weight", "adapt_algebra_aware")
            and k == {"adapt_dla_weight": "dla_c", "adapt_algebra_aware": "dla_lambda"}[r["method"]["name"]]
        ):
            extra = f"({k.split('_')[1]}={p[k]})"
    return lab + extra + (f":{pool}" if pool else "")


def quality(m):
    for k in ("p1", "r", "err"):
        if k in m:
            return k, m[k]
    return "E", m.get("E")


def reduce_run(r):
    st = r["steps"]
    fin = r["final"]
    dla_s, prev = 0.0, None
    for s_ in st:  # a step that adds no generator repeats the previous result: count once
        dd = s_.get("dla") or {}
        key = (dd.get("seconds"), dd.get("dim"), dd.get("lower_bound"), dd.get("status"), dd.get("n_generators"))
        if dd and key != prev:
            dla_s += dd.get("seconds") or 0
        prev = key
    dims = [(s.get("dla") or {}).get("dim") for s in st]
    stats = [(s.get("dla") or {}).get("status") for s in st]
    fd = fin.get("dla_final") or {}
    k_star = None
    if fd.get("dim") is not None and fd.get("status") in ("exact", "saturated", "exact_late", "saturated_late"):
        k_star = next((s["step"] for s, d in zip(st, dims) if d == fd["dim"]), None)
    qk, qv = quality(fin["metrics"])
    fh = fin.get("first_hit")
    return {
        "run_id": r["run_id"],
        "family": family_of(r),
        "size": size_of(r),
        "instance": r["problem"].get("name"),
        "seed": r.get("problem_spec", {}).get("seed"),
        "arm": arm_of(r),
        "method": r["method"]["name"],
        "wall_s": fin.get("wall_s"),
        "dla_s": round(dla_s, 3),
        "budget": fin["budget"]["used"],
        "budget_sel": sum(
            v for k, v in fin["budget"]["by_event"].items() if k in ("pool_candidate", "metric_element", "metric_diag")
        ),
        "steps": fin["steps"],
        "n_params": fin["n_params"],
        "layers": fin["n_layers"],
        "cost_layers": st[-1].get("n_cost_layers") if st else None,
        "reached": fin["reached"],
        "hit_step": fh["step"] if fh else None,
        "hit_budget": fh["budget"] if fh else None,
        "quality_key": qk,
        "quality": qv,
        "metrics": fin["metrics"],
        "stop": fin.get("stop_reason"),
        "dim_final": fd.get("dim"),
        "dim_status": fd.get("status"),
        "dim_lower": fd.get("lower_bound"),
        "k_star": k_star,
        "dims": dims,
        "dim_statuses": stats,
        "dim_sector": {k: v for k, v in fd.items() if k.startswith("dim_")},
        "block_size": fd.get("block_size"),
        "rank": [s.get("metric_rank") for s in st],
        "E": [s["E"] for s in st],
    }


def _run_cfg(name, a):
    from hpcqc.experiments.runner import run_config

    run_config(os.path.join(CFG_DIR, f"{name}.yaml"), resume=True, jobs=a.jobs, plots=False)


def _save(obj, out, name):
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, f"probe_{name}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_np)
    print("wrote", p)
    return p


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def _hw():
    from hpcqc.experiments.logger import versions
    from hpcqc.experiments.report import _hardware

    return {"hardware": _hardware(), "versions": versions()}


# ---------------------------------------------------------------- P1

P1_UNFINISHED_AFTER_S = 2 * 3600 + 50 * 60  # p1.yaml was stopped after 2 h 50 min with 11 runs unfinished


def p1(a, out):
    """P1 = p1.yaml (inline exact DLA) + p1_nodla.yaml (same runs, DLA off). Wall times per arm from both; runs of
    p1.yaml that never finished are listed as `unfinished` (the DLA wall) and their arm uses the no-DLA time plus a
    lower bound for the DLA part."""
    if not a.summarize_only:
        _run_cfg("p1", a)
        _run_cfg("p1_nodla", a)
    from hpcqc.experiments.config import expand, load_config

    runs = [reduce_run(r) for r in load_runs(paths.results("probe", "p1"))]
    nod = {x["run_id"]: x for x in (reduce_run(r) for r in load_runs(paths.results("probe", "p1_nodla")))}
    expected, _ = expand(load_config(os.path.join(CFG_DIR, "p1.yaml")))
    done = {x["run_id"] for x in runs}
    unfinished = sorted(r["run_id"] for r in expected if r["run_id"] not in done)
    groups = defaultdict(list)
    for x in runs:
        groups[(x["family"], x["size"], x["arm"])].append(x)
    for rid in unfinished:  # arms whose DLA run did not finish: keep them with the no-DLA run
        if rid in nod:
            x = nod[rid]
            groups.setdefault((x["family"], x["size"], x["arm"]), [])
    rows = []
    for (fam, n, arm), xs in sorted(groups.items(), key=lambda t: (t[0][0], t[0][1], t[0][2])):
        ids = [
            r["run_id"]
            for r in expected
            if (lambda y: y and (y["family"], y["size"], y["arm"]) == (fam, n, arm))(
                nod.get(r["run_id"]) or next((z for z in runs if z["run_id"] == r["run_id"]), None)
            )
        ]
        nx = [nod[i] for i in ids if i in nod]
        w = [x["wall_s"] for x in xs]
        ds = [x["dla_s"] for x in xs]
        ref = xs or nx
        if not ref:
            continue
        rows.append(
            {
                "family": fam,
                "size": n,
                "arm": arm,
                "runs": len(xs),
                "unfinished": [i for i in ids if i in unfinished],
                "wall_mean_s": float(np.mean(w)) if w else None,
                "wall_max_s": float(np.max(w)) if w else None,
                "dla_mean_s": float(np.mean(ds)) if ds else None,
                "nodla_mean_s": float(np.mean([x["wall_s"] for x in nx]))
                if nx
                else float(np.mean([a_ - b for a_, b in zip(w, ds)])),
                "nodla_measured": bool(nx),
                "budget_mean": float(np.mean([x["budget"] for x in ref])),
                "steps_mean": float(np.mean([x["steps"] for x in ref])),
                "reached": sum(1 for x in ref if x["reached"]),
                "quality_key": ref[0]["quality_key"],
                "quality_mean": float(np.mean([x["quality"] for x in ref])),
                "dim_final": [x["dim_final"] for x in xs],
                "dim_status": [x["dim_status"] for x in xs],
            }
        )
        if rows[-1]["unfinished"]:  # lower bound for the DLA arm: the probe's elapsed time
            rows[-1]["wall_mean_s"] = max(rows[-1]["wall_mean_s"] or 0.0, P1_UNFINISHED_AFTER_S)
    # extrapolation to E1 (spec 10)
    ext = defaultdict(lambda: {"runs": 0, "core_s": 0.0, "core_s_nodla": 0.0})
    for row in rows:
        meth = row["arm"].split(":")[0]
        mult = E1_SEEDS.get(meth, 1) * E1_INSTANCES_PER_SIZE.get(row["family"], 10)
        blk = {"maxcut": "maxcut", "tsp_penalty": "tsp_qubit", "tsp_ringxy": "tsp_qubit"}.get(
            row["family"], row["family"]
        )
        e = ext[blk]
        e["runs"] += mult
        e["core_s"] += mult * row["wall_mean_s"]
        e["core_s_nodla"] += mult * row["nodla_mean_s"]
    tot = {
        "runs": sum(e["runs"] for e in ext.values()),
        "core_s": sum(e["core_s"] for e in ext.values()),
        "core_s_nodla": sum(e["core_s_nodla"] for e in ext.values()),
    }
    for e in list(ext.values()) + [tot]:
        e["core_h"] = e["core_s"] / 3600
        e["core_h_nodla"] = e["core_s_nodla"] / 3600
        e["laptop_h_jobs20"] = e["core_h"] / 20
    res = {
        "probe": "P1",
        **_hw(),
        "n_runs": len(runs),
        "n_runs_nodla": len(nod),
        "unfinished": unfinished,
        "rows": rows,
        "e1_extrapolation": dict(ext),
        "e1_total": tot,
        "note": "core-hours = sum over arms of mean wall time x seeds x 10 instances per size (spec 10 E1 "
        "table); runs were executed 8 in parallel on the laptop, so wall times include contention.",
    }
    _save(res, out, "p1")


# ---------------------------------------------------------------- P2

P2_PLAN = {  # family: (sizes for all rungs, extra sizes for the fast rungs only)
    "tsp": ([4, 5, 6, 7], []),
    "ring": ([4, 6, 8, 10, 12], [16, 20]),
    "path": ([4, 6, 8, 10, 12], [16, 20]),
    "maxcut": ([6, 8, 10], []),
    "molecule": ([2, 4, 10], []),
}
P2_CAPS = {"R1": 600, "R12": 600}  # old-structure baselines: shorter cap; others use --time-cap
FAST_RUNGS = ("R5", "R6", "RS")


def p2(a, out):
    from hpcqc.experiments.dla_study import RUNGS, gen_sets, measure

    cap = 120 if a.quick else (getattr(a, "time_cap", None) or 3600)
    mem = 4 if a.quick else (getattr(a, "mem_cap", None) or 10)
    rdir = paths.results("probe", "p2")
    os.makedirs(rdir, exist_ok=True)
    fams = a.families.split(",") if getattr(a, "families", None) else list(P2_PLAN)
    if not a.summarize_only:
        for fam in fams:
            sizes, extra = P2_PLAN[fam]
            if a.quick:
                sizes, extra = sizes[:2], []
            path = os.path.join(rdir, f"dla_scaling_{fam}.csv")
            done = set()
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    for row in csv.DictReader(f):
                        done.add((int(row["size"]), row["set"], row["rung"]))
            new = not os.path.exists(path)
            with open(path, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(
                        [
                            "family",
                            "size",
                            "set",
                            "rung",
                            "dim",
                            "status",
                            "seconds",
                            "peak_mb",
                            "steps",
                            "step_seconds",
                            "extra",
                        ]
                    )
                dead = set()  # (set, rung) that already failed at a smaller size
                for n in sizes + extra:
                    try:
                        cases = gen_sets(fam, n)
                    except Exception as e:
                        print(f"[p2] {fam} n={n}: cannot build ({e!r})")
                        continue
                    for name, pr, gens in cases:
                        for rung in RUNGS:
                            if n in extra and rung not in FAST_RUNGS:
                                continue
                            if (n, name, rung) in done:
                                continue
                            if (name, rung) in dead:
                                w.writerow(
                                    [fam, n, name, rung, None, "skipped (failed at smaller size)", 0, 0, None, [], None]
                                )
                                continue
                            r = measure(rung, pr, gens, min(P2_CAPS.get(rung, cap), cap) if not a.quick else cap, mem)
                            st = r.get("status") or "?"
                            if st not in ("exact", "saturated"):
                                dead.add((name, rung))
                            w.writerow(
                                [
                                    fam,
                                    n,
                                    name,
                                    rung,
                                    r.get("dim"),
                                    st,
                                    round(r.get("seconds", 0), 3),
                                    round(r.get("peak_mb", 0) or 0, 1),
                                    r.get("steps"),
                                    [round(x, 3) for x in r.get("step_seconds", [])],
                                    r.get("extra"),
                                ]
                            )
                            f.flush()
                            print(
                                f"[p2] {fam:8s} n={n:<3d} {name:10s} {rung:5s} dim={r.get('dim')} {st:10s} "
                                f"{r.get('seconds', 0):8.2f}s {r.get('peak_mb', 0) or 0:7.0f} MB",
                                flush=True,
                            )
    rows = []
    for path in sorted(glob.glob(os.path.join(rdir, "dla_scaling_*.csv"))):
        with open(path, encoding="utf-8") as f:
            rows += list(csv.DictReader(f))
    largest = {}
    for row in rows:
        if row["status"] not in ("exact", "saturated"):
            continue
        k = (row["family"], row["set"], row["rung"])
        if k not in largest or int(row["size"]) > largest[k]["size"]:
            largest[k] = {"size": int(row["size"]), "dim": row["dim"], "seconds": float(row["seconds"])}
    res = {
        "probe": "P2",
        **_hw(),
        "caps": {"default_s": cap, "per_rung_s": P2_CAPS, "mem_gb": mem},
        "rows": rows,
        "largest_exact": [{"family": k[0], "set": k[1], "rung": k[2], **v} for k, v in sorted(largest.items())],
    }
    _save(res, out, "p2")
    _p2_figure(rows, out)


def _p2_figure(rows, out):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig, ax = plt.subplots(figsize=(7, 5))
    by = defaultdict(list)
    for r in rows:
        if r["status"] in ("exact", "saturated") and r["dim"] not in (None, "", "None") and float(r["seconds"]) > 0:
            by[r["rung"]].append((int(float(r["dim"])), float(r["seconds"])))
    for rung, pts in sorted(by.items()):
        pts = sorted(pts)
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], "o", label=rung, alpha=0.7, ms=4)
    ax.set_xlabel("dim g (exact)")
    ax.set_ylabel("seconds")
    ax.set_title("P2: closure time vs algebra dimension per rung")
    ax.legend()
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    fig.savefig(os.path.join(out, "figures", "p2_time_vs_dim.png"), dpi=130, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- P3


def _spearman(x, y):
    from scipy.stats import spearmanr

    pts = [(a_, b) for a_, b in zip(x, y) if a_ is not None and b is not None and np.isfinite(a_) and np.isfinite(b)]
    if len(pts) < 4:
        return {"rho": None, "p": None, "n": len(pts)}
    rho, p = spearmanr([q[0] for q in pts], [q[1] for q in pts])
    return {"rho": float(rho), "p": float(p), "n": len(pts)}


def p3(a, out):
    from hpcqc.diagnostics.gradvar import fixed_depth
    from hpcqc.problems import make_problem

    if not a.summarize_only:
        _run_cfg("p3", a)
    runs = [reduce_run(r) for r in load_runs(paths.results("probe", "p3"))]
    # fixed-depth gradient variance per (instance, pool)
    gv = {}
    gv_path = paths.results("probe", "p3", "gradvar.json")
    if os.path.exists(gv_path):
        with open(gv_path, encoding="utf-8") as f:
            gv = json.load(f)
    specs = []
    for n in (4, 5, 6):
        for sd in (1090, 1091):
            specs.append(
                ({"type": "tsp", "encoding": "feasible", "cities": n, "seed": sd}, ["city", "pos", "adj", "G_all"])
            )
    for n in (6, 8):
        specs.append(({"type": "ring", "n": n}, ["x_single", "x_plus"]))
    specs.append(({"preset": "h4"}, ["fermionic", "qubit"]))
    depths = (4, 16) if a.quick else (4, 16, 64)
    S = 100 if a.quick else 400
    for spec, pools in specs:
        pr = make_problem(spec)
        for pool in pools:
            key = f"{pr.name}|{pool}"
            if key in gv and all(str(d) in gv[key] for d in depths):
                continue
            try:
                gens = pr.pool(pool)
            except Exception:
                continue
            gv.setdefault(key, {})
            for d in depths:
                if str(d) in gv[key]:
                    continue
                t0 = time.time()
                r = fixed_depth(pr, gens, d, S=S, seed=0)
                r["seconds"] = round(time.time() - t0, 2)
                gv[key][str(d)] = r
                print(f"[p3] gradvar {key} d={d}: var_norm={r['var_norm']:.3e} ({r['seconds']}s)", flush=True)
            os.makedirs(os.path.dirname(gv_path), exist_ok=True)
            with open(gv_path, "w", encoding="utf-8") as f:
                json.dump(gv, f, indent=1)
    # per run: attach the variance of its pool at d = 16
    for x in runs:
        pool = x["arm"].split(":")[-1]
        g = gv.get(f"{x['instance']}|{pool}", {}).get("16")
        x["gradvar16"] = g["var_norm"] if g else None
    tsp = [x for x in runs if x["family"] == "tsp_feasible"]

    def logd(x):
        return math.log(x["dim_final"]) if x["dim_final"] else None

    corr = {
        "logdim_vs_hit_budget": _spearman([logd(x) for x in tsp], [x["hit_budget"] for x in tsp]),
        "logdim_vs_hit_step": _spearman([logd(x) for x in tsp], [x["hit_step"] for x in tsp]),
        "gradvar_vs_hit_budget": _spearman([x["gradvar16"] for x in tsp], [x["hit_budget"] for x in tsp]),
        "kstar_vs_hit_step": _spearman([x["k_star"] for x in tsp], [x["hit_step"] for x in tsp]),
        "rank_final_vs_quality": _spearman([x["rank"][-1] for x in tsp], [x["quality"] for x in tsp]),
    }
    # Pooled over sizes, the correlations are dominated by size (larger instances: larger algebra AND more budget).
    # Within-size statistics remove that confound: Spearman per size, and the correlation of within-size ranks.
    from scipy.stats import rankdata

    within = {}
    for key, fx in (("logdim_vs_hit_budget", logd), ("gradvar_vs_hit_budget", lambda x: x["gradvar16"])):
        per, ra, rb = {}, [], []
        for n in sorted({x["size"] for x in tsp}):
            pts = [(fx(x), x["hit_budget"]) for x in tsp if x["size"] == n]
            pts = [q for q in pts if q[0] is not None and q[1]]
            per[n] = _spearman([q[0] for q in pts], [q[1] for q in pts])
            if len(pts) >= 4 and len({q[0] for q in pts}) > 1:
                a_ = rankdata([q[0] for q in pts]) / len(pts)
                b_ = rankdata([q[1] for q in pts]) / len(pts)
                ra += list(a_ - a_.mean())
                rb += list(b_ - b_.mean())
        within[key] = {
            "per_size": per,
            "pooled_within_size_rank_corr": float(np.corrcoef(ra, rb)[0, 1]) if len(ra) > 3 else None,
            "n": len(ra),
        }
    corr["within_size"] = within
    corr["note"] = (
        "tsp_feasible runs only; runs whose final DLA is not exact (abandoned / timeout) are excluded "
        "from the dim correlations; hit_budget = budget units at the first step reaching the target"
    )
    # pilot expectations
    pilot = {}
    for n in (4, 5, 6):
        for sel in ("adapt_qaoa", "random_adapt"):
            c = [x for x in tsp if x["size"] == n and x["method"] == sel and x["arm"].endswith(":city")]
            p_ = [x for x in tsp if x["size"] == n and x["method"] == sel and x["arm"].endswith(":pos")]
            hc = [x["hit_budget"] for x in c if x["hit_budget"]]
            hp = [x["hit_budget"] for x in p_ if x["hit_budget"]]
            pilot[f"{sel}_n{n}_hit_budget_city_vs_pos"] = {
                "city_median": float(np.median(hc)) if hc else None,
                "city_reached": f"{len(hc)}/{len(c)}",
                "pos_median": float(np.median(hp)) if hp else None,
                "pos_reached": f"{len(hp)}/{len(p_)}",
            }
    vr = []  # normalised gradient variance, city / pos pool, depth 16
    for k in gv:
        if k.endswith("|city"):
            inst = k[:-5]
            if f"{inst}|pos" in gv and "16" in gv[k] and "16" in gv[f"{inst}|pos"]:
                vr.append((inst, gv[k]["16"]["var_norm"] / gv[f"{inst}|pos"]["16"]["var_norm"]))
    pilot["gradvar_ratio_city_pos_d16"] = vr
    h4 = [x for x in runs if x["family"] == "molecule"]
    pilot["h4_blocks"] = {
        x["arm"]: {"block_size": x["block_size"], "dim_final": x["dim_final"], "sector": x["dim_sector"]} for x in h4
    }
    res = {"probe": "P3", **_hw(), "runs": runs, "gradvar": gv, "correlations": corr, "pilot_checks": pilot}
    _save(res, out, "p3")


# ---------------------------------------------------------------- P4


def p4(a, out):
    if not a.summarize_only:
        _run_cfg("p4", a)
    runs = [reduce_run(r) for r in load_runs(paths.results("probe", "p4"))]
    base_name = {"molecule": "adapt_vqe"}
    by = defaultdict(dict)
    for x in runs:
        pool = x["arm"].split(":")[-1]
        by[(x["instance"], pool)][x["arm"].split(":")[0]] = x
    rows = []
    for (inst, pool), arms in sorted(by.items()):
        fam = next(iter(arms.values()))["family"]
        base = arms.get(base_name.get(fam, "adapt_qaoa"))
        for arm, x in sorted(arms.items()):
            row = {
                "instance": inst,
                "pool": pool,
                "arm": arm,
                "reached": x["reached"],
                "hit_budget": x["hit_budget"],
                "hit_step": x["hit_step"],
                "budget": x["budget"],
                "quality_key": x["quality_key"],
                "quality": x["quality"],
                "layers": x["layers"],
                "steps": x["steps"],
                "dla_s": x["dla_s"],
                "wall_s": x["wall_s"],
                "dim_final": x["dim_final"],
                "stop": x["stop"],
            }
            if base is not None and base is not x:
                row["cost_ratio_vs_base"] = (
                    (x["hit_budget"] / base["hit_budget"]) if (x["hit_budget"] and base["hit_budget"]) else None
                )
                row["quality_base"] = base["quality"]
            rows.append(row)
    res = {"probe": "P4", **_hw(), "rows": rows}
    _save(res, out, "p4")


def probe_main(a):
    out = a.out or str(paths.GENERATED)
    a.summarize_only = getattr(a, "summarize_only", False)
    {"p1": p1, "p2": p2, "p3": p3, "p4": p4}[a.which](a, out)


# ---------------------------------------------------------------- feasibility.md


def _load(out, name):
    p = os.path.join(out, name)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _fmt(v, nd=3):
    if v is None:
        return "–"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.2e}"
        return f"{v:.{nd}f}"
    return str(v)


def feasibility_markdown(out=None):
    out = out or str(paths.GENERATED)
    d1 = _load(out, "d1_dla_before_after.json")
    P = {k: _load(out, f"probe_{k}.json") for k in ("p1", "p2", "p3", "p4")}
    verdicts = None
    vp = str(paths.REPORTS / "feasibility_verdicts.md")  # hand-written
    if os.path.exists(vp):
        with open(vp, encoding="utf-8") as f:
            verdicts = f.read()
    L = [
        "# Feasibility report (plan Section 6)",
        "",
        "Generated by `hpcqc report feasibility` from `reports/generated/probe_p*.json` and "
        "`reports/generated/d1_dla_before_after.json`. "
        "The verdicts in Sections 7 and 8 come from `reports/feasibility_verdicts.md` (written by hand from these "
        "tables).",
        "",
    ]
    hw = next((p for p in P.values() if p), d1)
    L += ["## 1. Hardware and versions", ""]
    if hw:
        L += [f"- hardware: `{hw.get('hardware')}`", f"- versions: `{hw.get('versions')}`", ""]
    L += ["## 2. D1: seminar float closure vs exact tracker", ""]
    if d1:
        L += [
            "| problem | pool | steps (distinct) | final dim exact | legacy | legacy s | exact s | flagged | "
            "selection step legacy / exact s |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for c in d1["cases"]:
            st = c["steps"]
            last = st[-1] if st else {}
            ss = c.get("selection_step") or {}
            L.append(
                f"| {c['problem']} | {c['pool']} | {c['adapt_steps']} ({c['distinct']}) | {last.get('exact_dim')} | "
                f"{last.get('legacy_dim')} ({last.get('legacy_status')}) | "
                f"{sum(x['legacy_s'] or 0 for x in st):.1f} | {sum(x['exact_s'] or 0 for x in st):.2f} | "
                f"{sum(1 for x in st if x['flag'])}/{len(st)} | {ss.get('legacy_s')} / {ss.get('exact_s')} |"
            )
        L.append("")
    else:
        L += ["(not run)", ""]
    L += ["## 3. P1: runtime of E1", ""]
    p = P["p1"]
    if p:
        L += [
            "| family | size | arm | runs | wall mean s | DLA s | without DLA s | budget | steps | reached | quality |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in p["rows"]:
            wall = _fmt(r["wall_mean_s"], 1) + (" (≥, unfinished)" if r.get("unfinished") else "")
            L.append(
                f"| {r['family']} | {r['size']} | {r['arm']} | {r['runs']} | {wall} | "
                f"{_fmt(r['dla_mean_s'], 1)} | {_fmt(r['nodla_mean_s'], 1)} | {_fmt(r['budget_mean'], 0)} | "
                f"{_fmt(r['steps_mean'], 1)} | {r['reached']}/{r['runs']} | {r['quality_key']}={_fmt(r['quality_mean'])} |"  # noqa: E501
            )
        L += [
            "",
            "Extrapolation to the E1 core (spec 10):",
            "",
            "| block | runs | core-hours | core-hours without DLA | laptop hours (20 jobs) |",
            "|---|---|---|---|---|",
        ]
        for k, e in list(p["e1_extrapolation"].items()) + [("total", p["e1_total"])]:
            L.append(
                f"| {k} | {e['runs']} | {_fmt(e['core_h'], 1)} | {_fmt(e['core_h_nodla'], 1)} | "
                f"{_fmt(e['laptop_h_jobs20'], 1)} |"
            )
        L += ["", p.get("note", ""), ""]
        if p.get("unfinished"):
            L += [
                f"Runs with the inline exact DLA that did not finish within {P1_UNFINISHED_AFTER_S / 3600:.1f} h "
                "(their arm's wall time is a lower bound; the without-DLA column comes from p1_nodla.yaml):",
                "",
            ]
            L += [f"- `{u}`" for u in p["unfinished"]] + [""]
    else:
        L += ["(not run)", ""]
    L += ["## 4. P2: DLA walls", ""]
    p = P["p2"]
    if p:
        L += [
            f"Caps: {p['caps']}. Figure: `reports/generated/figures/p2_time_vs_dim.png`.",
            "",
            "Largest exact case per family, generator set and rung:",
            "",
            "| family | set | rung | largest size | dim | seconds |",
            "|---|---|---|---|---|---|",
        ]
        for r in p["largest_exact"]:
            L.append(
                f"| {r['family']} | {r['set']} | {r['rung']} | {r['size']} | {r['dim']} | {_fmt(r['seconds'], 2)} |"
            )
        L += [
            "",
            "Cases that did not finish:",
            "",
            "| family | size | set | rung | status | lower bound | seconds |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in p["rows"]:
            if r["status"] not in ("exact", "saturated") and not r["status"].startswith("skipped"):
                L.append(
                    f"| {r['family']} | {r['size']} | {r['set']} | {r['rung']} | {r['status']} | {r['dim']} | "
                    f"{r['seconds']} |"
                )
        L.append("")
    else:
        L += ["(not run)", ""]
    L += ["## 5. P3: does the DLA say anything?", ""]
    p = P["p3"]
    if p:
        L += [
            "| run | arm | final dim (status) | k* | steps to target | budget to target | quality | var(16) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for x in p["runs"]:
            L.append(
                f"| {x['instance']} | {x['arm']} | {x['dim_final']} ({x['dim_status']}) | {x['k_star']} | "
                f"{x['hit_step']} | {x['hit_budget']} | {x['quality_key']}={_fmt(x['quality'])} | "
                f"{_fmt(x.get('gradvar16'))} |"
            )
        L += ["", "Spearman correlations (feasible TSP runs):", "", "| pair | rho | p | n |", "|---|---|---|---|"]
        for k, c in p["correlations"].items():
            if isinstance(c, dict) and "rho" in c:
                L.append(f"| {k} | {_fmt(c['rho'])} | {_fmt(c['p'])} | {c['n']} |")
        ws = p["correlations"].get("within_size")
        if ws:
            L += [
                "",
                "Within one size (cities), the size effect removed:",
                "",
                "| pair | per size: rho (p, n) | pooled within-size rank corr. | n |",
                "|---|---|---|---|",
            ]
            for k, c in ws.items():
                per = "; ".join(f"{sz}: {_fmt(v['rho'])} ({_fmt(v['p'])}, {v['n']})" for sz, v in c["per_size"].items())
                L.append(f"| {k} | {per} | {_fmt(c['pooled_within_size_rank_corr'])} | {c['n']} |")
        if p["correlations"].get("note"):
            L += ["", f"Note: {p['correlations']['note']}"]
        L += [
            "",
            "Fixed-depth gradient variance (normalised by ||A||_HS^2):",
            "",
            "| instance / pool | " + " | ".join(f"d={d}" for d in ("4", "16", "64")) + " |",
            "|---|---|---|---|",
        ]
        for k, v in p["gradvar"].items():
            L.append(f"| {k} | " + " | ".join(_fmt(v.get(d, {}).get("var_norm")) for d in ("4", "16", "64")) + " |")
        L += ["", "Pilot checks:", "", "```", json.dumps(p["pilot_checks"], indent=1, default=str), "```", ""]
    else:
        L += ["(not run)", ""]
    L += ["## 6. P4: DLA in the loop", ""]
    p = P["p4"]
    if p:
        L += [
            "| instance | pool | arm | reached | budget to target | ratio vs base | quality (base) | layers | "
            "DLA s | wall s |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in p["rows"]:
            L.append(
                f"| {r['instance']} | {r['pool']} | {r['arm']} | {'y' if r['reached'] else 'n'} | "
                f"{r['hit_budget']} | {_fmt(r.get('cost_ratio_vs_base'), 2)} | {r['quality_key']}="
                f"{_fmt(r['quality'])} ({_fmt(r.get('quality_base'))}) | {r['layers']} | {_fmt(r['dla_s'], 1)} | "
                f"{_fmt(r['wall_s'], 1)} |"
            )
        L.append("")
    else:
        L += ["(not run)", ""]
    L += ["## 6b. Method walls (wall study, `reports/generated/walls.md`)", ""]
    wp = os.path.join(out, "walls.json")
    if os.path.exists(wp):
        with open(wp, encoding="utf-8") as f:
            W = json.load(f)
        L += [
            "Laptop (RTX 4070 Laptop 8 GB); caps 15 min CPU / 10 min GPU per run; one instance per size (seed "
            "1090). Sizes: qubits (TSP: cities). Predicted sizes are fits from `scripts/bench/walls_report.py`; "
            "the A100 factor there is assumed. Details, figures and model caveats in `reports/generated/walls.md` and "
            "FINDINGS Section 4.1.",
            "",
            "| lane | method | largest finished | first not finished | predicted size at 30 min / 24 h |",
            "|---|---|---|---|---|",
        ]
        for lane, ms in W.items():
            for m, v in ms.items():
                c30, c24 = v.get("size_30min"), v.get("size_24h")
                L.append(
                    f"| {lane} | {m} | {v.get('largest_finished') or '-'} | "
                    f"{v.get('first_unfinished') or '-'}{' (' + v['status_unfinished'] + ')' if v.get('status_unfinished') else ''} | "  # noqa: E501
                    f"{f'{c30:.1f}' if c30 else '-'} / {f'{c24:.1f}' if c24 else '-'} |"
                )
        L.append("")
    else:
        L += ["(run `scripts/bench/walls_report.py`)", ""]
    L += ["## 7–8. Verdicts and directions", ""]
    L += [verdicts if verdicts else "(to be written from the tables above: `reports/feasibility_verdicts.md`)", ""]
    return "\n".join(L) + "\n"
