"""Does dim(g) predict the variance in our P3 experiments? Ragone et al. 2024 (arXiv:2309.09342), Theorem 1.

For every P3 gradient-variance case (problem x pool; the ensemble of gradvar.fixed_depth: random pool operator
per layer, plus a cost layer for QAOA-type problems):
  1. exact dim g of Lie<H_C, pool> (GF(p) closure, tracker), sector / block dimensions;
  2. deep-circuit prediction of the loss variance and the mid-gradient variance (hpcqc/diagnostics/lie_variance.py):
     Theorem 1 where O in i g (cost-layer problems: O = H_C is a generator), the exact SO(N)-sphere formula for the
     molecular pools (O = H is not in i g there, so Theorem 1 does not apply);
  3. empirical variances of the same ensemble at depths 2 ... 256 (S circuits each);
  4. depth L* from which the empirical loss variance stays within 15 % of the prediction.
Output: reports/generated/ragone_check.{json,md}, reports/generated/ragone/*.png|pdf.
Raw log: reports/generated/bench/ragone_check.txt.
Usage: python scripts/bench/ragone_check.py [--S 300] [--depths 2,4,...] [--cases tsp4,tsp5,tsp6,ring,h4]
"""

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from _env import header  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def cases(which):
    out = []
    if "tsp4" in which or "tsp5" in which:
        for n in (4, 5):
            if f"tsp{n}" not in which:
                continue
            for sd in (1090, 1091):
                for pool in ("city", "pos", "adj", "G_all"):
                    out.append(({"type": "tsp", "encoding": "feasible", "cities": n, "seed": sd}, pool))
    if "tsp6" in which:
        for pool in ("city", "pos"):
            out.append(({"type": "tsp", "encoding": "feasible", "cities": 6, "seed": 1090}, pool))
    if "ring" in which:
        for n in (6, 8):
            for pool in ("x_single", "x_plus"):
                out.append(({"type": "ring", "n": n}, pool))
    if "h4" in which:
        for pool in ("fermionic", "qubit"):
            out.append(({"preset": "h4"}, pool))
    return out


def exact_info(pr, gens, cap):
    from hpcqc.dla import AlgebraTracker

    t = AlgebraTracker(pr, time_cap_s=cap, dim_cap=10**6, mem_cap_gb=6, hint_gens=gens)
    r = None
    for g in gens:
        r = t.add(g.name, g)
    r = dict(r.refresh()) if hasattr(r, "refresh") else dict(r)
    t.close()
    return r


def analyse(spec, pool_name, depths, S, cap):
    from hpcqc.diagnostics import lie_variance as LV
    from hpcqc.diagnostics.gradvar import _hs2
    from hpcqc.dla.spaces import block_bfs
    from hpcqc.problems import make_problem
    from hpcqc.problems.base import default_cost_layer

    pr = make_problem(spec)
    pool = pr.pool(pool_name)
    cost = default_cost_layer(pr)
    gens = ([pr.HC] if cost else []) + list(pool)
    t0 = time.time()
    ex = exact_info(pr, gens, cap)
    t_exact = time.time() - t0
    d = pr.d
    mats = [LV.dense(g, d) for g in gens]
    pmats = [LV.dense(g, d) for g in pool]
    hs2 = [_hs2(g, d) for g in pool]
    O = LV.dense(pr.H, d)
    psi = np.asarray(pr.psi0, dtype=complex)
    res = {
        "problem": pr.name,
        "pool": pool_name,
        "pool_size": len(pool),
        "cost_layer": bool(cost),
        "d": d,
        "dim_exact": ex.get("dim"),
        "dim_status": ex.get("status"),
        "exact_s": round(t_exact, 1),
        "dim_sector": {k: v for k, v in ex.items() if k.startswith("dim_sector") or k in ("block_size", "dim_block")},
    }
    t1 = time.time()
    if pr.kind == "molecule":
        hf = int(np.flatnonzero(np.abs(psi) > 0.5)[0])
        blk = block_bfs(hf, [np.abs(m) > 1e-12 for m in mats])
        N = len(blk)
        res["theorem1_applies"] = False
        res["why"] = (
            "molecular pool: generators i*(real antisymmetric), HF start and H real -> O has zero "
            "projection onto i so(N); deep limit from the uniform real sphere instead"
        )
        res["block"] = N
        full = ex.get("dim_block") == N * (N - 1) // 2
        res["block_algebra_is_so(N)"] = bool(full)
        if not full:
            res["prediction"] = None
        else:
            Ob = O[np.ix_(blk, blk)]
            Pb = [m[np.ix_(blk, blk)] for m in pmats]
            res["prediction"] = LV.predict_orthogonal(Ob, Pb, hs2)
            # what Theorem 1 would say (projection of O onto i so(N) is zero -> variance 0)
            res["theorem1_would_predict"] = 0.0
    else:
        res["theorem1_applies"] = bool(cost)  # O = H = H_C is a generator -> O in i g
        sectors, full = [np.eye(d)], [ex.get("dim") == d * d]
        perm = None
        if pr.kind == "feasible" and "R" in (pr.dla or {}):
            perm = np.asarray(pr.dla["R"])
        elif "chain" in pr.tags or pr.kind in ("qubit", "chain"):
            perm = np.arange(d) ^ (d - 1)  # global X parity (bit complement)
        if perm is not None and all(LV.commutes_with_perm(m, perm) for m in mats):
            sectors = LV.involution_sectors(perm)
            fs = []
            for j, Sj in enumerate(sectors):
                key = "dim_sector_Rp" if j == 0 else "dim_sector_Rm"
                v = ex.get(key)
                fs.append(v is not None and v == Sj.shape[1] ** 2)
            full = fs
            res["sectors"] = [S_.shape[1] for S_ in sectors]
        try:
            res["prediction"] = LV.predict_unitary(
                mats, O, psi, pmats, hs2, sectors, full, max_basis=max(ex.get("dim") or 0, 1) + 5
            )
        except Exception as e:  # noqa: BLE001
            res["prediction"] = None
            res["prediction_error"] = repr(e)
    res["predict_s"] = round(time.time() - t1, 1)
    from hpcqc.diagnostics.lie_variance import sample_deep

    emp = []
    for L in depths:
        t2 = time.time()
        r = sample_deep(pr, pool, L, S=S, seed=0, cost_layer=cost)
        r["seconds"] = round(time.time() - t2, 1)
        emp.append(r)
    res["empirical"] = emp
    p = res.get("prediction")
    if p:
        for r in emp:
            r["ratio_loss"] = r["var_loss"] / p["var_loss"] if p["var_loss"] else None
            r["ratio_grad"] = r["var_grad"] / p["var_grad"] if p["var_grad"] else None
        Ls = None
        for i, r in enumerate(emp):
            if all(x.get("ratio_loss") is not None and abs(x["ratio_loss"] - 1) < 0.15 for x in emp[i:]):
                Ls = r["depth"]
                break
        res["L_star_loss"] = Ls
        Lg = None
        for i, r in enumerate(emp):
            if all(x.get("ratio_grad") is not None and abs(x["ratio_grad"] - 1) < 0.2 for x in emp[i:]):
                Lg = r["depth"]
                break
        res["L_star_grad"] = Lg
    return res


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, (int, np.integer)):
        return str(x)
    return f"{x:.{nd}g}"


def figures(results, od):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(od, exist_ok=True)
    panels = [
        ("TSP-4 feasible (cost layer + pool)", lambda r: r["problem"].startswith("tsp4")),
        ("TSP-5 feasible", lambda r: r["problem"].startswith("tsp5")),
        ("TSP-6 feasible", lambda r: r["problem"].startswith("tsp6")),
        ("ring (cost layer + pool)", lambda r: r["problem"].startswith("ring")),
        ("H4 (pool only, HF start)", lambda r: r["problem"].startswith("h4")),
    ]
    # colour = pool (fixed order), line style = instance (seed / size)
    pools = ["city", "pos", "adj", "G_all", "x_single", "x_plus", "fermionic", "qubit"]
    pcol = {p_: COLORS[i] for i, p_ in enumerate(pools)}
    for kind in ("loss", "grad"):
        fig, axes = plt.subplots(1, 5, figsize=(19, 3.9), sharey=True)
        for ax, (title, sel) in zip(axes, panels):
            rs = [r for r in results if sel(r) and r.get("prediction")]
            insts = sorted({r["problem"] for r in rs})
            for r in rs:
                ls = "-" if insts.index(r["problem"]) == 0 else (0, (4, 2))
                xs = [e["depth"] for e in r["empirical"]]
                ys = [e.get(f"ratio_{kind}") for e in r["empirical"]]
                ax.plot(
                    xs,
                    ys,
                    marker="o",
                    ls=ls,
                    color=pcol.get(r["pool"], INK2),
                    lw=1.5,
                    ms=4,
                    mec="white",
                    label=f"{r['problem']} | {r['pool']} (dim {r['dim_exact']})",
                )
            ax.axhline(1, color=INK, lw=0.8)
            ax.axhspan(0.85, 1.15, color="#eeeeee", zorder=0)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_title(title, fontsize=10, color=INK, loc="left")
            ax.set_xlabel("circuit depth (layers)", color=INK2)
            ax.grid(True, color=GRID, lw=0.6)
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            ax.legend(fontsize=6, frameon=False)
        axes[0].set_ylabel(f"measured / predicted Var[{'loss' if kind == 'loss' else 'mid gradient'}]", color=INK2)
        fig.suptitle(
            ("Loss" if kind == "loss" else "Mid-circuit gradient") + " variance vs the deep-circuit "
            "prediction from the Lie algebra (1 = Ragone Thm 1, or the SO(N) sphere formula for H4; grey "
            "band ±15 %; colour = pool, dashed = second instance)",
            fontsize=10,
            color=INK,
            x=0.01,
            ha="left",
        )
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(od, f"ratio_{kind}.{ext}"), dpi=160)
        plt.close(fig)
    fams = [
        ("TSP feasible (cost layer + pool)", lambda r: r["problem"].startswith("tsp")),
        ("ring (cost layer + pool)", lambda r: r["problem"].startswith("ring")),
        ("H4 (pool only, HF start)", lambda r: r["problem"].startswith("h4")),
    ]
    # deep-limit variance vs dim g (prediction and measured at the largest depth)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, (title, sel) in enumerate(fams):
        rs = [r for r in results if sel(r) and r.get("prediction") and r.get("dim_exact")]
        if not rs:
            continue
        x = [r["dim_exact"] for r in rs]
        ax.plot(
            x,
            [r["empirical"][-1]["var_loss"] for r in rs],
            "o",
            color=COLORS[i],
            ms=7,
            mec="white",
            label=f"{title}: measured (deepest)",
        )
        ax.plot(
            x,
            [r["prediction"]["var_loss"] for r in rs],
            "D",
            color=COLORS[i],
            ms=5,
            mfc="white",
            label=f"{title}: predicted",
        )
    np.logspace(0.5, 4.3, 50)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("dim g (exact)", color=INK2)
    ax.set_ylabel("deep-circuit Var[loss]", color=INK2)
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=6, frameon=False)
    ax.set_title("Deep-circuit loss variance vs dim g (purities make the spread)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(od, f"var_vs_dim.{ext}"), dpi=160)
    plt.close(fig)


def markdown(results):
    L = [
        "# Does dim(g) predict the variance in the P3 experiments? (Ragone et al. 2024)",
        "",
        "Generated by `scripts/bench/ragone_check.py`. Ensemble = P3 `gradvar.fixed_depth` (random pool operator per "
        "layer; QAOA-type problems add a cost layer). Prediction = deep-circuit limit (Theorem 1 of Ragone et al. "
        "2024 where O ∈ ig; the SO(N) sphere formula for the molecular pools, where Theorem 1 does not apply). "
        "L* = depth from which the measured variance stays within 15 % (loss) / 20 % (gradient) of the prediction.",
        "",
        "![loss ratio](ragone/ratio_loss.png)",
        "",
        "![grad ratio](ragone/ratio_grad.png)",
        "",
        "![var vs dim](ragone/var_vs_dim.png)",
        "",
        "| problem | pool | dim g | Thm 1 applies | ideals (dim: P(ρ), P(O)) | pred. Var[loss] | meas. at 4 / 16 / 64 / max depth | L* loss | pred. Var[grad] | meas. grad at 4 / 64 / max | L* grad |",  # noqa: E501
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        p = r.get("prediction") or {}
        emp = {e["depth"]: e for e in r["empirical"]}
        last = r["empirical"][-1]
        ideals = (
            "; ".join(f"{i['dim']}: {fmt(i['P_rho'])}, {fmt(i['P_O'])}" for i in p.get("ideals", []))
            if "ideals" in p
            else (f"so({p['N']}) sphere" if p else r.get("prediction_error", "-"))
        )
        L.append(
            f"| {r['problem']} | {r['pool']} | {r['dim_exact']} ({r['dim_status']}) | "
            f"{'yes' if r['theorem1_applies'] else 'no'} | {ideals} | {fmt(p.get('var_loss'))} | "
            + " / ".join(fmt(emp[k]["var_loss"]) if k in emp else "-" for k in (4, 16, 64))
            + f" / {fmt(last['var_loss'])} (d={last['depth']}) | {fmt(r.get('L_star_loss'))} | "
            f"{fmt(p.get('var_grad'))} | "
            + " / ".join(fmt(emp[k]["var_grad"]) if k in emp else "-" for k in (4, 64))
            + f" / {fmt(last['var_grad'])} | {fmt(r.get('L_star_grad'))} |"
        )
    L.append("")
    for r in results:
        p = r.get("prediction") or {}
        for n in p.get("notes", []):
            L.append(f"- {r['problem']}|{r['pool']}: {n}")
        if r.get("why"):
            L.append(
                f"- {r['problem']}|{r['pool']}: {r['why']}; block N = {r.get('block')}, so(N) = "
                f"{r.get('block_algebra_is_so(N)')}"
            )
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=300)
    ap.add_argument("--depths", default="2,4,8,16,32,64,128,256")
    ap.add_argument("--cases", default="tsp4,tsp5,ring,h4,tsp6")
    ap.add_argument("--cap", type=float, default=1200)
    a = ap.parse_args()
    header(f"ragone_check S={a.S} depths={a.depths} cases={a.cases}")
    depths = [int(x) for x in a.depths.split(",")]
    out_json = os.path.join(ROOT, "reports", "ragone_check.json")
    results = json.load(open(out_json)) if os.path.exists(out_json) else []
    done = {(r["problem"], r["pool"]) for r in results}
    for spec, pool in cases(a.cases.split(",")):
        from hpcqc.problems import make_problem

        name = make_problem(spec).name
        if (name, pool) in done:
            continue
        t0 = time.time()
        try:
            r = analyse(spec, pool, depths, a.S, a.cap)
        except Exception as e:  # noqa: BLE001
            print(f"{name}|{pool}: FAILED {e!r}", flush=True)
            continue
        results.append(r)
        p = r.get("prediction") or {}
        print(
            f"{name}|{pool}: dim {r['dim_exact']} ({r['dim_status']}), Thm1 {r['theorem1_applies']}, "
            f"pred loss {fmt(p.get('var_loss'))} grad {fmt(p.get('var_grad'))}; measured loss "
            + ", ".join(f"{e['depth']}:{fmt(e['var_loss'])}" for e in r["empirical"])
            + f"; L*loss={r.get('L_star_loss')} L*grad={r.get('L_star_grad')} ({time.time() - t0:.0f}s)",
            flush=True,
        )
        json.dump(results, open(out_json, "w"), indent=1, default=float)
    figures(results, os.path.join(ROOT, "reports", "ragone"))
    open(os.path.join(ROOT, "reports", "ragone_check.md"), "w").write(markdown(results))
    print("wrote reports/generated/ragone_check.md", flush=True)


if __name__ == "__main__":
    main()
