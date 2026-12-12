"""Replay ADAPT stop rules on logged trajectories (probe P8, configs/probe/p8_stoprule.yaml; FINDINGS 3.12).

A stop rule does not change a trajectory before it fires, so the P8 runs go to p_max with the stop disabled and log,
at every selection k (taken at the state after k - 1 layers): max|g|, max s = max_j |g_j| / (2 dH ||G_j||) and dH.
Rules replayed:
    abs        stop before step k if max|g|_k < eps                                         (eps grid, units of H)
    relative   stop before step k if dH_k / dH0 < delta ("converged") or max s_k < tau ("stalled")
A stop before step k returns the state after k - 1 layers; its budget is budget_(k-1) + the selection scan of step k.

Reference point of a run: k_ref(rho) = the first step whose energy has realised a share 1 - rho of the run's own
achievable gain, (E_k - E_min) / (E_0 - E_min) <= rho, with E_min the lowest energy of the full (p_max) trajectory.
Per run and rule: premature = stop before k_ref (step-0 stops included); overshoot = budget at stop / budget at k_ref;
plus whether the problem's own target (P(opt) >= 0.5, r >= target, chemical accuracy) holds at the stop.

A threshold WORKS on a family if premature <= 10 % of its runs and the median overshoot <= 3 (rho = 1e-2 main,
1e-3 sensitivity). Claim tested: one (delta, tau) works on every family, while the working eps windows of the
families do not overlap. Scale invariance: share of TSP (instance, pool) cases whose stop step is identical at
cost_scale 0.1, 1, 10.
Revision note (2026-12-08): the first version used the first hit of the problem's target as the reference and
overshoot <= 2. A look at the first 120 TSP-5 runs showed that reference is degenerate: P(opt) >= 0.5 is met after a
few layers while the energy keeps falling for 10-20 more, so every rule that converges looked like a 20x overshoot.
The run's own gain point replaced it before the full results were read; the target column is kept as secondary.

Usage: python scripts/bench/p8_stoprule_replay.py [--dir results/probe/p8_stoprule]
       [--out reports/generated/p8_stoprule_replay.md]
"""

import argparse
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _env import header  # noqa: E402

EPS = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6]
DELTA = [0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0]
TAU = [0.0, 0.003, 0.01, 0.03, 0.1]
PREMATURE_MAX, OVERSHOOT_MAX = 0.10, 3.0
RHOS = (1e-2, 1e-3)


def family(run):
    rid, spec = run["run_id"], run.get("problem_spec") or {}
    m = re.search(r"tsp_cities(\d+)", rid)
    if m:
        return f"TSP-{m.group(1)}", spec.get("seed"), float(spec.get("cost_scale", 1.0))
    m = re.search(r"maxcut_(?:[a-z0-9]+_)*?n(\d+)", rid)  # maxcut_n6 (probes) and maxcut_graph3regular_n6 (E1)
    if m:
        return f"MaxCut-{m.group(1)}", spec.get("seed"), 1.0
    m = re.search(r"molecule_([A-Za-z0-9]+)", rid)
    if m:
        return m.group(1), spec.get("bond"), 1.0
    m = re.search(r"(ring\d+)", rid)
    return m.group(1), 0, 1.0


def arm(run):
    """g0 abs: Zhu 2022 (gamma0 = 0.01 in the units of H); g0/dH0: trial angle scaled only (P8); scale-free: trial
    angle, cost angles and inner objective in units of dH0 (P8b). VQE: vqe / vqe scale-free (objective E / dH0)."""
    p = run["method"]["params"]
    sf = p.get("opt_unit") == "dH0"
    if run["method"]["name"] == "adapt_vqe":
        return "vqe scale-free" if sf else "vqe"
    if sf:
        return "scale-free"
    return "g0/dH0" if p.get("gamma0_unit") == "dH0" else "g0 abs"


def trajectory(run):
    st_ = run["steps"]
    sel = [None] + [s.get("selection") or {} for s in st_[1:]]
    rows = []
    for k in range(len(st_)):
        rows.append({
            "E": st_[k]["E"],
            "budget": st_[k]["budget"],
            "budget_sel": st_[k].get("budget_sel", 0) if k else 0,
            "reached": bool(st_[k].get("reached")),
            "max_grad": sel[k].get("max_grad") if k else None,
            "max_rel": sel[k].get("max_rel") if k else None,
            "dH": sel[k].get("dH") if k else None,
        })  # fmt: skip
    dH0 = next((r["dH"] for r in rows if r["dH"]), None)
    return rows, dH0


def stop_at(rows, fires):
    """Number of layers at the stop and the budget spent; the run's own end if the rule never fires."""
    for k in range(1, len(rows)):
        if fires(rows[k]):
            return k - 1, rows[k - 1]["budget"] + rows[k]["budget_sel"]
    return len(rows) - 1, rows[-1]["budget"]


def k_ref(rows, rho):
    E0, Emin = rows[0]["E"], min(r["E"] for r in rows)
    gain = E0 - Emin
    if gain <= 1e-12 * max(1.0, abs(E0)):
        return 0
    return next(j for j in range(len(rows)) if rows[j]["E"] - Emin <= rho * gain)


def evaluate(rows, k, b, rho):
    kr = k_ref(rows, rho)
    E0, Emin = rows[0]["E"], min(r["E"] for r in rows)
    out = {"k": k, "step0": k == 0, "target": rows[k]["reached"],
           "frac": b / rows[-1]["budget"] if rows[-1]["budget"] else 1.0,
           "rel_err": (rows[k]["E"] - Emin) / (E0 - Emin) if E0 > Emin else 0.0}  # fmt: skip
    if k < kr:
        return {**out, "premature": True}
    rb = rows[kr]["budget"]
    return {**out, "premature": False, "over": b / rb if rb > 0 else None}


def rules():
    for e in EPS:
        yield ("abs", f"eps={e:g}"), (lambda r, e=e: r["max_grad"] is not None and r["max_grad"] < e)
    for d in DELTA:
        for t in TAU:
            if d == 0 and t == 0:
                continue
            yield ("relative", f"delta={d:g} tau={t:g}"), None


def rel_fn(d, t, dH0):
    def f(r):
        if r["max_rel"] is None:
            return False
        return (dH0 and r["dH"] < d * dH0) or r["max_rel"] < t

    return f


def summarise(res):
    ov = [x["over"] for x in res if not x["premature"] and x.get("over")]
    return {
        "n": len(res),
        "premature": sum(x["premature"] for x in res) / len(res),
        "step0": sum(x["step0"] for x in res) / len(res),
        "overshoot": st.median(ov) if ov else None,
        "target": sum(x["target"] for x in res) / len(res),
        "frac": st.median(x["frac"] for x in res),
    }


def works(s):
    return s["premature"] <= PREMATURE_MAX and (s["overshoot"] is None or s["overshoot"] <= OVERSHOOT_MAX)


def _f(x, pct=False):
    if x is None:
        return "-"
    return f"{100 * x:.0f}%" if pct else f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/probe/p8_stoprule")
    ap.add_argument("--out", default="reports/generated/p8_stoprule_replay.md")
    a = ap.parse_args()
    header("p8_stoprule_replay")
    from hpcqc.paths import resolve

    runs = []
    for f in sorted(f for d in a.dir.split(",") for f in glob.glob(os.path.join(str(resolve(d)), "*.json"))):
        r = json.load(open(f))
        fam, inst, scale = family(r)
        rows, dH0 = trajectory(r)
        runs.append({"fam": fam, "inst": inst, "scale": scale, "pool": r["method"]["params"]["pool"], "arm": arm(r),
                     "rows": rows, "dH0": dH0, "met_at_start": rows[0]["reached"]})  # fmt: skip
    # the scale-free method = relative rule on the g0/dH0 arm; the paper's = abs rule on the g0-abs arm; VQE has one arm
    table = defaultdict(list)  # (rho, rule kind, threshold, arm, family) -> [evaluation]
    stops = defaultdict(dict)  # (rule kind, threshold, arm, family, inst, pool) -> {scale: k}
    why = defaultdict(lambda: defaultdict(int))  # (threshold, family, pool) -> {converged | stalled | end: runs}
    for (kind, thr), fn in rules():
        for r in runs:
            if kind == "relative":
                d, t = (float(x.split("=")[1]) for x in thr.split())
                fn_r = rel_fn(d, t, r["dH0"])
            else:
                fn_r = fn
            k, b = stop_at(r["rows"], fn_r)
            for rho in RHOS:
                table[(rho, kind, thr, r["arm"], r["fam"])].append(evaluate(r["rows"], k, b, rho))
            stops[(kind, thr, r["arm"], r["fam"], r["inst"], r["pool"])][r["scale"]] = k
            if kind == "relative" and r["arm"] in ("scale-free", "vqe scale-free"):
                nxt = r["rows"][k + 1] if k + 1 < len(r["rows"]) else None
                w = "end" if nxt is None else ("converged" if r["dH0"] and nxt["dH"] < d * r["dH0"] else "stalled")
                why[(thr, r["fam"], r["pool"])][w] += 1
    fams = sorted({r["fam"] for r in runs}, key=lambda s: (s.rstrip("0123456789"), len(s), s))
    L = ["# Probe P8: replaying ADAPT stop rules on logged trajectories", "",
         f"{len(runs)} runs. Rule definitions, reference point and criteria: scripts/bench/p8_stoprule_replay.py "
         "(docstring, including the revision note).", "",
         f"A threshold works on a family if premature stops (before the run's own 1 - rho gain point) <= "
         f"{100 * PREMATURE_MAX:.0f} % and the median overshoot (budget at stop / budget at the gain point) <= "
         f"{OVERSHOOT_MAX:g}.", ""]  # fmt: skip
    summary, windows = {}, defaultdict(dict)
    for rho in RHOS:
        L += [f"# rho = {rho:g}", ""]
        for kind, arms in (("abs", ("g0 abs", "g0/dH0", "scale-free", "vqe", "vqe scale-free")),
                           ("relative", ("scale-free", "g0/dH0", "g0 abs", "vqe scale-free", "vqe"))):
            thrs = [thr for (k, thr), _ in rules() if k == kind]
            for arm_ in arms:
                fam_here = [f for f in fams if (rho, kind, thrs[0], arm_, f) in table]
                if not fam_here:
                    continue
                L += [f"## {kind} rule, trial angle {arm_} (rho = {rho:g})", "",
                      "| threshold | " + " | ".join(fam_here) + " | works on |",
                      "|---|" + "---|" * (len(fam_here) + 1)]  # fmt: skip
                for thr in thrs:
                    cells, ok = [], []
                    for f in fam_here:
                        sm = summarise(table[(rho, kind, thr, arm_, f)])
                        summary[f"{rho:g}|{kind}|{arm_}|{thr}|{f}"] = sm
                        w = works(sm)
                        if w:
                            ok.append(f)
                            windows[(rho, kind, arm_)].setdefault(f, []).append(thr)
                        cells.append(f"{_f(sm['premature'], True)} / {_f(sm['overshoot'])} / {_f(sm['target'], True)}"
                                     + (" ✓" if w else ""))  # fmt: skip
                    L.append(f"| {thr} | " + " | ".join(cells) + f" | {len(ok)} of {len(fam_here)} |")
                L += ["", "Cells: premature / median overshoot / problem target met at the stop; ✓ = works.", ""]
    # working windows: does one threshold work on every family? Methods combine a QAOA arm with a VQE arm (H4).
    METHODS = [("as published: abs eps, gamma0 = 0.01", "abs", ("g0 abs", "vqe")),
               ("scale-free units, abs eps", "abs", ("scale-free", "vqe scale-free")),
               ("relative stop, units of H", "relative", ("g0 abs", "vqe")),
               ("scale-free: relative stop + units of dH0", "relative", ("scale-free", "vqe scale-free"))]  # fmt: skip
    L += ["## Working windows: thresholds that work on every family", "",
          "| rho | method | families | thresholds working on every family | families each threshold works on |",
          "|---|---|---|---|---|"]  # fmt: skip
    for rho in RHOS:
        for label, kind, arms in METHODS:
            order = [thr for (k, thr), _ in rules() if k == kind]
            fam_arm = {f: a_ for a_ in arms for f in fams if (rho, kind, order[0], a_, f) in table}
            if not fam_arm:
                continue
            ok = {thr: [f for f, a_ in fam_arm.items() if thr in windows[(rho, kind, a_)].get(f, [])] for thr in order}
            common = [thr for thr in order if len(ok[thr]) == len(fam_arm)]
            best = max(order, key=lambda t: len(ok[t]))
            L.append(f"| {rho:g} | {label} | {len(fam_arm)} | {', '.join(common) or 'none'} | "
                     f"best: {best} ({len(ok[best])} of {len(fam_arm)}) |")  # fmt: skip
            summary[f"window|{rho:g}|{label}"] = {"families": list(fam_arm), "common": common,
                                                   "per_threshold": ok}  # fmt: skip
    L.append("")
    # scale invariance on the TSP
    L += ["## Scale invariance (TSP, cost_scale 0.1 / 1 / 10)", "",
          "| rule | arm | threshold | (instance, pool) cases | same stop step at all scales |", "|---|---|---|---|---|"]
    for kind, arm_, thr in (("abs", "g0 abs", "eps=0.001"), ("abs", "g0 abs", "eps=1e-05"),
                            ("abs", "scale-free", "eps=1e-05"), ("relative", "g0 abs", "delta=0.01 tau=0.01"),
                            ("relative", "g0/dH0", "delta=0.01 tau=0.01"),
                            ("relative", "scale-free", "delta=0.01 tau=0.01"),
                            ("relative", "scale-free", "delta=0.03 tau=0.03")):  # fmt: skip
        cases = [v for (k, t, ar, f, *_), v in stops.items() if k == kind and t == thr and ar == arm_
                 and f.startswith("TSP") and len(v) == 3]  # fmt: skip
        same = sum(len(set(v.values())) == 1 for v in cases)
        L.append(f"| {kind} | {arm_} | {thr} | {len(cases)} | {same} ({100 * same / max(1, len(cases)):.0f}%) |")
    # what the relative rule says at the stop
    L += ["", "## Stop diagnosis of the relative rule (delta = 0.01, tau = 0.01; scale-free arms)", "",
          "| family | pool | converged | stalled | ran to p_max |", "|---|---|---|---|---|"]
    for (thr, f, pool), c in sorted(why.items(), key=lambda kv: (fams.index(kv[0][1]), kv[0][2])):
        if thr == "delta=0.01 tau=0.01":
            L.append(f"| {f} | {pool} | {c['converged']} | {c['stalled']} | {c['end']} |")
    out = str(resolve(a.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    open(out, "w").write("\n".join(L) + "\n")
    json.dump(summary, open(out.replace(".md", ".json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
