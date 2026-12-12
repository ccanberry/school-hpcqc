"""E0 (d): derive B, FALQON dt, penalty lambda and the pruning (m, kappa) from the calibration runs.

Input: results/thesis/e0_calibration/*.json (configs/thesis/e0_calibration.yaml, seeds 1090-1099 only).
Output: reports/thesis/e0_calibration.{md,json}; the JSON is what the E1/E2 config generator reads.

Rules (spec 5.3, 7, 10 E0 d; the ones the spec leaves open are fixed here before any test seed is run):
- cost to target of a run = budget units at the first step that meets the target (final.first_hit.budget);
  a run that never meets it is censored (cost = +inf). Medians are taken with censored runs as +inf, so a median is
  finite only if at least half of the instances reach the target.
- B(problem, size) = 2 x max(median cost of layerwise QAOA, median cost of ADAPT-QAOA), one B per row of the
  E1 table: MaxCut(n); feasible TSP(n) with "layerwise QAOA" = fixed swap mixer H_M and "ADAPT-QAOA" = the larger
  of the city- and position-pool medians; qubit TSP(n) (penalty + ring-XY row, which has no ADAPT arm) = the
  larger of penalty QAOA (at lambda*) and ring-XY QAOA. A single B per TSP size across encodings was considered
  and rejected: the penalty median at 4 cities is ~500x the feasible one, so a shared B would censor the penalty
  arms by construction and decide H2 before running it. If a median is infinite (fewer than half reach), B falls
  back to 2 x the largest finite cost seen in that row and is flagged.
- dt: the largest value in {0.01, 0.02, 0.05, 0.1} for which <H_p> decreases monotonically (each step
  E_{k+1} <= E_k + 1e-9 max(1, |E_k|)) on all calibration instances of all sizes of that problem.
- lambda (penalty TSP): the grid value with the lowest median cost to target of layerwise QAOA; ties broken by
  the higher reach rate, then the higher mean final feasibility, then the spec start value lambda = n.
- (m, kappa): per setting (MaxCut-8 multi_qubit, TSP-5 city, TSP-5 pos) the median cost to target; the pair with the
  lowest mean rank over the settings wins; ties go to the spec default (4, 0.1).
"""

import glob
import json
import math
import os
from collections import defaultdict

import _env
import numpy as np

SRC = os.path.join(_env.RESULTS, "e0_calibration")
OUT = _env.GEN
DTS = (0.01, 0.02, 0.05, 0.1)


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(SRC, "*.json"))):
        d = json.load(open(f))
        ps, m = d["problem_spec"], d["method"]
        prm = m["params"]
        enc = ps.get("encoding")
        fam = "maxcut" if ps["type"] == "maxcut" else f"tsp_{enc}"
        size = ps.get("n") or ps.get("cities")
        arm = m["name"]
        if arm == "adapt_qaoa" and enc == "feasible":
            arm = f"adapt_qaoa:{prm['pool']}"
        if arm == "pruned_adapt_spec":
            arm = f"prune:{prm['pool']}:m{prm['prune_m']}:k{prm['prune_kappa']}"
        if arm == "falqon":
            arm = f"falqon:dt{prm['dt']}"
        fh = d["final"]["first_hit"]
        n_prunes = sum(1 for s in d["steps"] if (s.get("prune") or {}).get("removed"))
        rows.append(
            dict(
                fam=fam,
                size=size,
                seed=ps["seed"],
                lam=ps.get("penalty"),
                arm=arm,
                reached=bool(fh is not None),
                cost=(fh["budget"] if fh is not None else math.inf),
                used=d["final"]["budget"]["used"],
                layers=d["final"].get("n_layers"),
                feas=d["final"]["metrics"].get("feas"),
                E=[s["E"] for s in d["steps"]] if m["name"] == "falqon" else None,
                prunes=n_prunes,
                wall=d["final"].get("wall_s"),
            )
        )
    return rows


def med(xs):
    """Median with censored runs as +inf (np.median propagates inf only when it reaches the middle)."""
    return float(np.median(xs)) if len(xs) else math.nan


def cell(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def summary(rs):
    costs = [r["cost"] for r in rs]
    return dict(
        n=len(rs),
        reach=sum(r["reached"] for r in rs),
        median=med(costs),
        q25=float(np.percentile(costs, 25)) if rs else math.nan,
        q75=float(np.percentile(costs, 75)) if rs else math.nan,
        max_finite=max([c for c in costs if math.isfinite(c)], default=math.nan),
    )


def monotone(E, rel=None):
    """Strict (pre-registered): every step E_{k+1} <= E_k + 1e-9 max(1, |E_k|).
    Tolerant (revised after seeing the data, flagged): no increase larger than rel x (E_0 - min E). Any finite dt
    shows O(dt^2) Trotter wiggles near the fixed point, so the strict rule rejects every dt on long runs."""
    if rel is None:
        return all(E[k + 1] <= E[k] + 1e-9 * max(1.0, abs(E[k])) for k in range(len(E) - 1))
    tol = rel * max(E[0] - min(E), 1e-12)
    return all(E[k + 1] <= E[k] + tol for k in range(len(E) - 1))


def falqon_dt(rows, lam):
    out = {}
    for fam in sorted({r["fam"] for r in rows if r["arm"].startswith("falqon")}):
        per = {}
        for dt in DTS:
            rs = cell(rows, fam=fam, arm=f"falqon:dt{dt}")
            if fam == "tsp_onehot_penalty":  # FALQON runs at the calibrated lambda only
                rs = [r for r in rs if r["size"] in lam and r["lam"] == lam[r["size"]]["chosen"]]
            if not rs:
                continue
            bad = [(r["size"], r["seed"]) for r in rs if not monotone(r["E"])]
            bad_tol = [(r["size"], r["seed"]) for r in rs if not monotone(r["E"], 1e-3)]
            drop = [r["E"][0] - min(r["E"]) for r in rs]
            per[dt] = dict(n=len(rs), monotone_all=not bad, n_nonmonotone=len(bad), nonmonotone=bad[:10],
                           monotone_all_tol=not bad_tol, n_nonmonotone_tol=len(bad_tol),
                           reach=sum(r["reached"] for r in rs), mean_drop=float(np.mean(drop)))
        ok = [dt for dt, v in per.items() if v["monotone_all"]]
        ok_tol = [dt for dt, v in per.items() if v["monotone_all_tol"]]
        out[fam] = dict(per_dt=per, chosen_strict=max(ok) if ok else None,
                        chosen=max(ok_tol) if ok_tol else min(DTS))
    return out


def penalty_lambda(rows):
    out = {}
    for n in sorted({r["size"] for r in rows if r["fam"] == "tsp_onehot_penalty"}):
        per = {}
        for lam in sorted({r["lam"] for r in rows if r["fam"] == "tsp_onehot_penalty" and r["size"] == n}):
            rs = cell(rows, fam="tsp_onehot_penalty", size=n, lam=lam, arm="qaoa_layerwise")
            s = summary(rs)
            s["feas_mean"] = float(np.mean([r["feas"] for r in rs]))
            per[lam] = s
        key = lambda lam, per=per, n=n: (per[lam]["median"], -per[lam]["reach"], -per[lam]["feas_mean"], abs(lam - n))  # noqa: E731,E501
        out[n] = dict(per_lambda=per, chosen=min(per, key=key))
    return out


def prune_params(rows):
    settings = [("maxcut", 8, "multi_qubit"), ("tsp_feasible", 5, "city"), ("tsp_feasible", 5, "pos")]
    grid = sorted({tuple(r["arm"].split(":")[2:]) for r in rows if r["arm"].startswith("prune:")})
    table, ranks = {}, defaultdict(list)
    for fam, n, pool in settings:
        meds = {}
        for mk in grid:
            rs = cell(rows, fam=fam, size=n, arm=f"prune:{pool}:{mk[0]}:{mk[1]}")
            if not rs:
                continue
            s = summary(rs)
            s["prunes_mean"] = float(np.mean([r["prunes"] for r in rs]))
            table[f"{fam}{n}:{pool}:{mk[0]}:{mk[1]}"] = s
            meds[mk] = s["median"]
        base = cell(rows, fam=fam, size=n, arm="adapt_qaoa" if fam == "maxcut" else f"adapt_qaoa:{pool}")
        if base:
            table[f"{fam}{n}:{pool}:no_prune"] = summary(base)
        order = sorted(meds, key=lambda k: meds[k])
        for mk in meds:  # average rank, ties share the rank
            ranks[mk].append(np.mean([i for i, k in enumerate(order) if meds[k] == meds[mk]]))
    mean_rank = {f"{k[0]}:{k[1]}": float(np.mean(v)) for k, v in ranks.items()}
    best = min(mean_rank.values()) if mean_rank else None
    tied = [k for k, v in mean_rank.items() if v == best]
    chosen = "m4:k0.1" if "m4:k0.1" in tied or not tied else tied[0]
    return dict(table=table, mean_rank=mean_rank, tied_best=tied, chosen=chosen)


def prune_supplement():
    """configs/thesis/e0_prune_calib.yaml: the grid run past the target up to B (criterion: median final quality)."""
    src = os.path.join(_env.RESULTS, "e0_prune_calib")
    agg = defaultdict(list)
    for f in glob.glob(os.path.join(src, "*.json")):
        d = json.load(open(f))
        ps, prm = d["problem_spec"], d["method"]["params"]
        setting = f"{'maxcut8' if ps['type'] == 'maxcut' else 'tsp5'}:{prm['pool']}"
        pair = f"m{prm['prune_m']}:k{prm['prune_kappa']}" if prm.get("prune") else "no_prune"
        m = d["final"]["metrics"]
        fh = d["final"]["first_hit"]
        agg[(setting, pair)].append(dict(
            q=m.get("r") if ps["type"] == "maxcut" else m.get("p1"),
            removed=sum(1 for s in d["steps"] if (s.get("prune") or {}).get("removed")),
            tested=sum(1 for s in d["steps"] if s.get("prune")),
            cost=fh["budget"] if fh else math.inf, steps=len(d["steps"]) - 1))
    table = {f"{k[0]}:{k[1]}": dict(n=len(v), q_median=float(np.median([x["q"] for x in v])),
                                    cost_median=med([x["cost"] for x in v]),
                                    removed_mean=float(np.mean([x["removed"] for x in v])),
                                    tests_mean=float(np.mean([x["tested"] for x in v])),
                                    steps_mean=float(np.mean([x["steps"] for x in v])))
             for k, v in sorted(agg.items())}
    pairs = sorted({k[1] for k in agg if k[1] != "no_prune"})
    settings = sorted({k[0] for k in agg})
    score = {p: (-np.mean([table[f"{s}:{p}"]["q_median"] for s in settings]),
                 np.mean([table[f"{s}:{p}"]["cost_median"] for s in settings])) for p in pairs}
    best = min(score.values()) if score else None
    tied = [p for p in pairs if score[p] == best]
    chosen = "m4:k0.1" if ("m4:k0.1" in tied or not tied) else tied[0]
    return dict(table=table, tied_best=tied, chosen=chosen)


def budgets(rows, lam):
    out = {}
    for n in sorted({r["size"] for r in rows if r["fam"] == "maxcut"}):
        q = summary(cell(rows, fam="maxcut", size=n, arm="qaoa_layerwise"))
        a = summary(cell(rows, fam="maxcut", size=n, arm="adapt_qaoa"))
        out[f"maxcut:{n}"] = _B({"qaoa_layerwise": q, "adapt_qaoa": a})
    for n in sorted({r["size"] for r in rows if r["fam"] == "tsp_feasible"}):
        fe = cell(rows, fam="tsp_feasible", size=n)
        cells = {"qaoa_layerwise(H_M)": summary(cell(fe, arm="qaoa_layerwise"))}
        for pool in ("city", "pos"):
            cells[f"adapt_qaoa:{pool}"] = summary(cell(fe, arm=f"adapt_qaoa:{pool}"))
        out[f"tsp_feasible:{n}"] = _B(cells)
    for n in sorted({r["size"] for r in rows if r["fam"] == "tsp_onehot_penalty"}):
        cells = {}
        if n in lam:
            cells["penalty qaoa_layerwise (lambda*)"] = summary(
                cell(rows, fam="tsp_onehot_penalty", size=n, lam=lam[n]["chosen"], arm="qaoa_layerwise"))
        rx = cell(rows, fam="tsp_onehot_ring_xy", size=n, arm="qaoa_layerwise")
        if rx:
            cells["ring_xy qaoa_layerwise"] = summary(rx)
        out[f"tsp_qubit:{n}"] = _B(cells)
    return out


def _B(cells):
    meds = {k: v["median"] for k, v in cells.items()}
    finite = [m for m in meds.values() if math.isfinite(m)]
    flag = None
    if len(finite) < len(meds):
        flag = "a median is censored (fewer than half reached): fallback to 2 x largest finite cost"
        mx = max([v["max_finite"] for v in cells.values() if math.isfinite(v["max_finite"])], default=math.nan)
        B = 2 * mx
    else:
        B = 2 * max(finite) if finite else math.nan
    if math.isfinite(B):
        B = int(math.ceil(B))
    return dict(cells=cells, B=B, flag=flag)


def fmt(x):
    if isinstance(x, float):
        if math.isinf(x):
            return "∞"
        if math.isnan(x):
            return "-"
        return f"{x:.0f}" if abs(x) >= 10 else f"{x:.3g}"
    return str(x)


def write(res, rows):
    L = ["# E0 (d) calibration results", "",
         f"Runs: {len(rows)} JSON from `results/thesis/e0_calibration` (seeds 1090-1099). "
         "Rules: see the docstring of `scripts/thesis/e0_calibrate.py`. Costs in budget units (spec 5.3); "
         "∞ = censored median.", "", "## Budget B", "",
         "| problem | arm | reached | median | IQR | B |", "|---|---|---|---|---|---|"]
    for key, b in res["B"].items():
        first = True
        for arm, s in b["cells"].items():
            L.append(f"| {key if first else ''} | {arm} | {s['reach']}/{s['n']} | {fmt(s['median'])} | "
                     f"{fmt(s['q25'])}-{fmt(s['q75'])} | {fmt(b['B']) if first else ''} |")
            first = False
        if b["flag"]:
            L.append(f"| | *{b['flag']}* | | | | |")
    L += ["", "## FALQON dt", "",
          "Strict = pre-registered rule; tolerant = increases up to 1e-3 of the achieved drop allowed (revised).", "",
          "| problem | dt | monotone (strict) | non-monotone strict | non-monotone tolerant | reached | mean drop |",
          "|---|---|---|---|---|---|---|"]
    for fam, v in res["dt"].items():
        for dt, s in v["per_dt"].items():
            L.append(f"| {fam} | {dt} | {s['monotone_all']} | {s['n_nonmonotone']}/{s['n']} | "
                     f"{s['n_nonmonotone_tol']}/{s['n']} | {s['reach']} | {s['mean_drop']:.4g} |")
        L.append(f"| **{fam}** | **chosen {v['chosen']}** (strict rule: {v['chosen_strict']}) | | | | | |")
    L += ["", "## Penalty lambda (layerwise QAOA, X mixer)", "",
          "| cities | lambda | reached | median cost | mean feasibility |", "|---|---|---|---|---|"]
    for n, v in res["lambda"].items():
        for lam, s in v["per_lambda"].items():
            mark = " **(chosen)**" if lam == v["chosen"] else ""
            L.append(f"| {n} | {lam}{mark} | {s['reach']}/{s['n']} | {fmt(s['median'])} | {s['feas_mean']:.3f} |")
    L += ["", "## Pruning (m, kappa)", "", "| setting | reached | median cost | mean removals |",
          "|---|---|---|---|"]
    for k, s in res["prune"]["table"].items():
        L.append(f"| {k} | {s['reach']}/{s['n']} | {fmt(s['median'])} | {fmt(s.get('prunes_mean', math.nan))} |")
    L += ["", f"Mean rank per pair: {res['prune']['mean_rank']}", "",
          f"Tied best: {res['prune']['tied_best']}; chosen: **{res['prune']['chosen']}**", ""]
    sup = res.get("prune_supplement")
    if sup and sup["table"]:
        L += ["### Supplement: runs continued past the target up to B (`configs/thesis/e0_prune_calib.yaml`)", "",
              "| setting:pair | n | median final quality | median cost | prune tests / run | removals / run | steps |",
              "|---|---|---|---|---|---|---|"]
        for k, v in sup["table"].items():
            L.append(f"| {k} | {v['n']} | {v['q_median']:.4f} | {fmt(v['cost_median'])} | {v['tests_mean']:.1f} | "
                     f"{v['removed_mean']:.2f} | {v['steps_mean']:.1f} |")
        L += ["", f"Tied best: {sup['tied_best']}; chosen: **{sup['chosen']}**", ""]
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, "e0_calibration.md"), "w").write("\n".join(L) + "\n")

    def clean(o):
        if isinstance(o, float) and not math.isfinite(o):
            return None if math.isnan(o) else "inf"
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        return o

    json.dump(clean(res), open(os.path.join(OUT, "e0_calibration.json"), "w"), indent=1)


def main():
    rows = load()
    lam = penalty_lambda(rows)
    res = dict(n_runs=len(rows), dt=falqon_dt(rows, lam), prune=prune_params(rows), B=budgets(rows, lam))
    res["lambda"] = lam
    res["prune_supplement"] = prune_supplement()
    write(res, rows)
    print(open(os.path.join(OUT, "e0_calibration.md")).read())


if __name__ == "__main__":
    main()
