"""E2 (d) and the gradient-variance part of E2 (f): fixed-depth gradient variance (spec 8.3, H4, H7).

TSP (test instances, 4/5/6 cities, 10 each): pools city, pos, and for reference H_M, adj, G_all; depths 4, 16, 64;
S = 400 random circuits per (instance, pool, depth); derivative w.r.t. the middle mixer angle; variance normalised by
||A||_HS^2 in the feasible subspace (`hpcqc.diagnostics.gradvar.fixed_depth`).
Molecules (H4 and LiH (2e,5o), four geometries each): pools fermionic and qubit, no cost layer, same depths and S;
normalised by the squared HS norm of the generator restricted to the reachable block of the pool from HF (spec E2 f);
the full-space normalisation is reported as well.

Output: reports/thesis/e2_gradvar.{json,md}. H4 expectation: var_norm(city) / var_norm(pos) ~ 2 at large depth.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import _env
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stats as S  # noqa: E402

DEPTHS = (4, 16, 64)
NS = 400


def inst(family, **kw):
    d = json.load(open(os.path.join(_env.ROOT, "data", "instances", f"{family}.json")))
    return [i["spec"] for i in d["instances"] if all(i["spec"].get(k) == v for k, v in kw.items())]


def reachable_block(pr, pool):
    """Basis states reachable from the start state through the nonzero entries of the pool generators (BFS)."""
    start = set(np.flatnonzero(np.abs(pr.psi0) > 1e-12).tolist())
    seen, frontier = set(start), list(start)
    e = np.zeros(pr.d, dtype=complex)
    while frontier:
        nxt = []
        for k in frontier:
            e[:] = 0
            e[k] = 1
            for g in pool:
                for j in np.flatnonzero(np.abs(g.matvec(e)) > 1e-12).tolist():
                    if j not in seen:
                        seen.add(j)
                        nxt.append(j)
        frontier = nxt
    return np.array(sorted(seen))


def hs2_block(g, block, d):
    tot = 0.0
    e = np.zeros(d, dtype=complex)
    for k in block:
        e[:] = 0
        e[k] = 1
        v = g.matvec(e)[block]
        tot += float(np.vdot(v, v).real)
    return tot


def task(args):
    from hpcqc.diagnostics.gradvar import fixed_depth
    from hpcqc.problems import make_problem

    spec, pool_name, depth, seed = args
    pr = make_problem(spec)
    pool = [pr.mixer] if pool_name == "H_M" else pr.pool(pool_name)
    r = fixed_depth(pr, pool, depth, S=NS, seed=seed)
    out = dict(spec=spec, pool=pool_name, pool_size=len(pool), **r)
    if spec["type"] == "molecule":
        block = reachable_block(pr, pool)
        hs_b = np.mean([hs2_block(g, block, pr.d) for g in pool])
        hs_f = r["hs2_mean"]
        out.update(block_size=len(block), hs2_block_mean=float(hs_b),
                   var_norm_block=float(r["var"] / hs_b) if hs_b else None, hs2_full_mean=hs_f)
    return out


def main():
    jobs = []
    for n in (4, 5, 6):
        for spec in inst("tsp", cities=n):
            s = dict(spec, encoding="feasible")
            for pool in ("city", "pos", "H_M", "adj", "G_all"):
                for dpt in DEPTHS:
                    jobs.append((s, pool, dpt, 0))
    for spec in inst("molecules"):
        if spec["name"] in ("H4", "LiH"):
            for pool in ("fermionic", "qubit"):
                for dpt in DEPTHS:
                    jobs.append((spec, pool, dpt, 0))
    nj = int(os.environ.get("GRADVAR_JOBS", "6"))
    out_path = os.path.join(_env.GEN, "e2_gradvar.json")
    with ProcessPoolExecutor(nj) as ex:
        res = list(ex.map(task, jobs, chunksize=1))
    json.dump(res, open(out_path, "w"), indent=1)
    report(res)


def report(res):
    L = ["# E2 (d) fixed-depth gradient variance", "",
         f"S = {NS} circuits per (instance, pool, depth); derivative w.r.t. the middle mixer angle; normalised by the "
         "squared HS norm of the differentiated generator (TSP: feasible subspace; molecules: reachable block).", "",
         "## TSP: normalised variance, median over instances [IQR]; ratio city / pos per instance", "",
         "| cities | depth | city | pos | H_M | adj | G_all | city/pos median [95 % CI] |",
         "|---|---|---|---|---|---|---|---|"]
    for n in (4, 5, 6):
        for dpt in DEPTHS:
            cell = {}
            for pool in ("city", "pos", "H_M", "adj", "G_all"):
                cell[pool] = {r["spec"]["seed"]: r["var_norm"] for r in res if r["spec"]["type"] == "tsp"
                              and r["spec"]["cities"] == n and r["depth"] == dpt and r["pool"] == pool}
            common = sorted(set(cell["city"]) & set(cell["pos"]))
            ratio = [cell["city"][s] / cell["pos"][s] for s in common]
            lr = np.log(ratio)
            m, lo, hi = S.boot_median_diff(lr, np.zeros_like(lr))
            f = (lambda x: "{:.3g} [{:.3g}, {:.3g}]".format(*S.med_iqr(list(x.values()))))  # noqa: E731
            L.append(f"| {n} | {dpt} | {f(cell['city'])} | {f(cell['pos'])} | {f(cell['H_M'])} | {f(cell['adj'])} | "
                     f"{f(cell['G_all'])} | {np.exp(m):.3g} [{np.exp(lo):.3g}, {np.exp(hi):.3g}] |")
    L += ["", "## Molecules (VQE twin): normalised on the reachable block", "",
          "| molecule | bond | depth | pool | block | var (raw) | var / HS² block | var / HS² full |",
          "|---|---|---|---|---|---|---|---|"]
    for r in sorted([r for r in res if r["spec"]["type"] == "molecule"],
                    key=lambda r: (r["spec"]["name"], r["spec"]["bond"], r["depth"], r["pool"])):
        L.append(f"| {r['spec']['name']} | {r['spec']['bond']} | {r['depth']} | {r['pool']} | {r['block_size']} | "
                 f"{r['var']:.3g} | {r['var_norm_block']:.3g} | {r['var_norm']:.3g} |")
    open(os.path.join(_env.GEN, "e2_gradvar.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
