"""E2 (b): algebra and metric-rank profiles of the E1 runs (no extra runs; spec 10 E2 b, 8.1, 8.2).

For every adaptive run of the preserving TSP (4, 5 cities: every step, full feasible space and both R sectors;
6 cities: city-pool arms in the R sectors only) and of MaxCut n = 6, the generator set {H_C, A_j1, ..., A_jk} of each
step is rebuilt from the logged selections and its exact GF(p) dimension computed with the harness tracker
(generic weights, so one value per structure and set: cached). Fixed arms (QAOA, FALQON) have one value.

Per run: dim g_k per step, the saturation step k* (first step at the final dimension), the first step at the target,
whether saturation precedes the target, and the check rank <= min(p, dim g_k) on the logged metric rank.
Output: reports/thesis/e2_profiles.{json,md}.
"""

import glob
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import _env
import numpy as np

CACHE = {}


def gens_for(pr, d):
    from hpcqc.problems import pools as P

    m = d["method"]
    if m["name"] in ("qaoa_layerwise", "falqon"):
        mix = pr.mixer if pr.kind == "feasible" else P.sum_x(pr.n)
        return "fixed", [("HC", pr.H), (mix.name, mix)]
    pool = {g.name: g for g in pr.pool(m["params"]["pool"])}
    return "grow", pool


def profile(path):
    from hpcqc.dla import AlgebraTracker
    from hpcqc.problems import make_problem

    d = json.load(open(path))
    ps = d["problem_spec"]
    pr = make_problem(ps)
    kind, pool = gens_for(pr, d)
    n = ps.get("cities") or ps.get("n")
    six = ps["type"] == "tsp" and n == 6
    spaces = ("sector:R",) if six else ("auto",)
    t = AlgebraTracker(pr, spaces=spaces, time_cap_s=3600, dim_cap=None, mem_cap_gb=6)
    struct = ps["type"] if ps["type"] == "tsp" else json.dumps(d["problem"]["edges"])
    out = []

    def res(key):
        if key in CACHE:
            return CACHE[key]
        r = dict(t.current())
        # with spaces = ("sector:R",) the tracker reports the R+ sector as dim (space "sector:R+") and R- as
        # dim_sector_Rm; with "auto" (full feasible space) both sectors come as dim_sector_Rp / _Rm
        v = dict(dim=r.get("dim") if not six else None, status=r.get("status"),
                 Rp=r.get("dim") if six else r.get("dim_sector_Rp"), Rm=r.get("dim_sector_Rm"))
        CACHE[key] = v
        return v

    if kind == "fixed":
        for gid, g in pool:
            t.add(gid, g)
        v = res((struct, n, frozenset(g for g, _ in pool)))
        return dict(path=os.path.basename(path), row=ps.get("encoding", "maxcut"), size=n, arm=d["method"]["name"],
                    fixed=True, dims=[v], k_star=0, steps=len(d["steps"]) - 1)
    t.add("HC", pr.H)
    present = Counter()
    for s in d["steps"]:
        for c in s.get("chosen") or []:
            if present[c] == 0:
                t.add(c, pool[c])
            present[c] += 1
        pr_ = s.get("prune") or {}
        if pr_.get("removed"):
            c = pr_["candidate"]
            present[c] -= 1
            if present[c] == 0:
                t.remove(c)
        key = (struct, n, frozenset(k for k, v in present.items() if v > 0))
        v = res(key)
        out.append(dict(step=s["step"], budget=s["budget"], rank=s.get("metric_rank"), p=s.get("n_params"),
                        reached=bool(s.get("reached")), **v))
    main = "Rp" if six else "dim"
    dims = [o[main] for o in out]
    final = dims[-1]
    k_star = next((o["step"] for o in out if o[main] == final), None)
    hit = next((o["step"] for o in out if o["reached"]), None)
    # spec 8.2 bounds: rank <= min(p, dim g_k); in the R+ sector (dimension D = F/2) also rank <= 2D - 2
    bound = (lambda o: min(o["p"], 2 * (pr.d // 2) - 2)) if six else (lambda o: min(o["p"], o["dim"]))  # noqa: E731
    viol = [o["step"] for o in out if o["rank"] is not None and o[main] is not None and o["rank"] > bound(o)]
    return dict(path=os.path.basename(path), row=ps.get("encoding", "maxcut"), size=n,
                arm=d["method"]["name"], pool=d["method"]["params"].get("pool"), fixed=False, profile=out,
                k_star=k_star, final_dim=final, target_step=hit, steps=len(out) - 1, rank_violations=viol)


def main():
    files = []
    for n in (4, 5, 6):
        for f in glob.glob(os.path.join(_env.RESULTS, "e1_tsp_feasible", f"*cities{n}_*.json")):
            if n == 6 and not ("poolcity" in f or "qaoa_layerwise" in f or "falqon" in f):
                continue
            files.append(f)
    files += glob.glob(os.path.join(_env.RESULTS, "e1_maxcut", "*_n6_*.json"))
    nj = int(os.environ.get("PROFILE_JOBS", "6"))
    with ProcessPoolExecutor(nj) as ex:
        res = list(ex.map(profile, sorted(files), chunksize=4))
    json.dump(res, open(os.path.join(_env.GEN, "e2_profiles.json"), "w"), indent=1)
    report(res)


def report(res):
    L = ["# E2 (b) algebra profiles of the E1 runs", "",
         "dim g_k exact (GF(p), generic weights). TSP 4-5: full feasible space; TSP 6: R+ sector, city pool only. "
         "k* = first step at the run's final dimension; 'sat. before target' = k* < first step meeting the target.", "",
         "| row | size | arm | pool | runs | final dim (median) | k* median | target step median | sat. before target "
         "| rank violations |", "|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in res:
        groups.setdefault((r["row"], r["size"], r["arm"], r.get("pool")), []).append(r)
    for (row, size, arm, pool), rs in sorted(groups.items(), key=lambda kv: tuple(map(str, kv[0]))):
        if rs[0]["fixed"]:
            v = rs[0]["dims"][0]
            L.append(f"| {row} | {size} | {arm} | fixed | {len(rs)} | {v['dim'] or v['Rp']} | 0 | - | - | - |")
            continue
        fd = np.median([r["final_dim"] for r in rs if r["final_dim"] is not None] or [np.nan])
        ks = np.median([r["k_star"] for r in rs if r["k_star"] is not None] or [np.nan])
        ts = [r["target_step"] for r in rs if r["target_step"] is not None]
        before = sum(1 for r in rs if r["target_step"] is not None and r["k_star"] is not None
                     and r["k_star"] < r["target_step"])
        nv = sum(len(r["rank_violations"]) for r in rs)
        L.append(f"| {row} | {size} | {arm} | {pool} | {len(rs)} | {fd:.0f} | {ks:.1f} | "
                 f"{np.median(ts) if ts else float('nan'):.1f} | {before}/{len(ts)} | {nv} |")
    open(os.path.join(_env.GEN, "e2_profiles.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
