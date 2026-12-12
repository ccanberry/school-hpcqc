"""E0 (b): algebra census of every generator set used later (spec §10 E0 b, §8.1).

Exact GF(p) closures through the harness tracker (rung RS = sparse + bounds + early stop), each in a forked
subprocess with a time cap. The dimension depends only on the structure and the generator set (generic weights
are replaced by random integers mod p), so the calibration instance (seed 1090) stands for every TSP instance.

Rows: family, size, set, dim (full / feasible space), sector or block dims, status, seconds.
Writes reports/thesis/e0_census.{json,md} and tables/res-e0-census.tex.

    python scripts/thesis/e0_census.py [--cap 1800] [--only tsp,chain,maxcut,molecule]
"""

import argparse
import json
import time
from pathlib import Path

import _env  # noqa: F401
import networkx as nx

from hpcqc.experiments.dla_study import adapt_sequence, measure
from hpcqc.problems import make_problem
from hpcqc.problems import pools as P
from hpcqc.problems.maxcut import make_graph

GEN = Path(_env.GEN)
ROOT = Path(_env.ROOT)
GEN.mkdir(parents=True, exist_ok=True)

# pilot / spec §8.1 reference values (structure, set) -> expected dims
REF = {
    ("tsp", 3, "HC+HM"): 2,
    ("tsp", 3, "HC+city"): 2,
    ("tsp", 3, "HC+pos"): 2,
    ("tsp", 3, "HC+adj"): 2,
    ("tsp", 3, "HC+G"): 2,
    ("tsp", 4, "HC+HM"): 18,
    ("tsp", 4, "HC+city"): 18,
    ("tsp", 4, "HC+pos"): 36,
    ("tsp", 4, "HC+adj"): 36,
    ("tsp", 4, "HC+G"): 36,
    ("tsp", 5, "HC+HM"): 145,
    ("tsp", 5, "HC+city"): 145,
    ("tsp", 5, "HC+pos"): 576,
    ("tsp", 5, "HC+adj"): 576,
    ("tsp", 5, "HC+G"): 576,
    ("tsp", 4, "G only"): 15,
    ("tsp", 5, "G only"): 276,
    ("tsp", 4, "pos only"): 4,
    ("tsp", 5, "pos only"): 12,
    ("tsp", 6, "HC+HM"): 7199,
    ("tsp", 6, "HC+city"): 7199,
}


def tsp_rows(sizes, cap):
    for n in sizes:
        pr = make_problem({"type": "tsp", "cities": n, "encoding": "feasible", "seed": 1090})
        sets = [
            ("HC+HM", [pr.H, pr.mixer]),
            ("HC+city", [pr.H] + pr.pool("city")),
            ("HC+pos", [pr.H] + pr.pool("pos")),
            ("HC+adj", [pr.H] + pr.pool("adj")),
            ("HC+G", [pr.H] + pr.pool("G_all")),
        ]
        if n in (4, 5):
            sets += [("G only", pr.pool("G_all")), ("pos only", pr.pool("pos"))]
        for name, gens in sets:
            pool_size = len(gens) - (0 if "only" in name else 1)
            yield dict(family="tsp", size=n, set=name, pool_size=pool_size, F=pr.d), pr, gens, cap


def chain_rows(sizes, cap):
    for fam in ("ring", "path"):
        for n in sizes:
            for w in (False, True):
                pr = make_problem({"type": fam, "n": n, "weighted": w, "seed": 9200})
                tag = "w" if w else "u"
                for name, gens in (
                    (f"QAOA-{tag}", [pr.H, P.sum_x(n)]),
                    (f"PX-{tag}", [pr.H] + P.x_single(n)),
                    (f"PX+-{tag}", [pr.H] + P.x_plus(n)),
                ):
                    yield dict(family=fam, size=n, set=name, pool_size=len(gens) - 1), pr, gens, cap


def maxcut_rows(cap):
    prism = nx.circular_ladder_graph(3)
    k33 = nx.complete_bipartite_graph(3, 3)
    for seed in (1000, 1001):  # the two 3-regular graphs on 6 vertices (pilot seeds; structure only)
        G = nx.Graph(make_graph(6, "3regular", seed))
        label = "prism" if nx.is_isomorphic(G, prism) else ("K33" if nx.is_isomorphic(G, k33) else f"s{seed}")
        pr = make_problem({"type": "maxcut", "n": 6, "weighted": True, "seed": seed})
        seq = adapt_sequence(pr, 8)
        yield dict(family="maxcut", size=6, set=f"{label}: QAOA", pool_size=1), pr, [pr.H, P.sum_x(6)], cap
        yield (dict(family="maxcut", size=6, set=f"{label}: HC + first 8 ADAPT ops", pool_size=8,
                    ops=[g.name for g in seq]), pr, [pr.H] + seq, cap)
        mq = P.multi_qubit(6)
        meta = dict(family="maxcut", size=6, set=f"{label}: HC + multi_qubit pool", pool_size=len(mq))
        yield meta, pr, [pr.H] + mq, cap


def molecule_rows(cap):
    geoms = {"H2": [0.74], "H4": [0.75, 1.0, 1.5, 2.0], "LiH": [1.2, 1.57, 2.4, 3.2]}
    for name, bonds in geoms.items():
        for b in bonds:
            pr = make_problem({"type": "molecule", "name": name, "bond": b})
            for pool in ("fermionic", "qubit"):
                gens = pr.pool(pool)
                yield (dict(family="molecule", size=pr.n, set=f"{name} {b} {pool}", pool_size=len(gens)),
                       pr, gens, cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=float, default=1800)
    ap.add_argument("--only", default="tsp,chain,maxcut,molecule")
    a = ap.parse_args()
    only = set(a.only.split(","))
    out_json = GEN / "e0_census.json"
    rows = json.loads(out_json.read_text()) if out_json.exists() else []
    done = {(r["family"], r["size"], r["set"]) for r in rows if r.get("status") in ("exact", "saturated")}
    gens_iter = []
    if "tsp" in only:
        gens_iter.append(tsp_rows([3, 4, 5, 6], a.cap))
    if "chain" in only:
        gens_iter.append(chain_rows([4, 6, 8, 10, 12], a.cap))
    if "maxcut" in only:
        gens_iter.append(maxcut_rows(a.cap))
    if "molecule" in only:
        gens_iter.append(molecule_rows(a.cap))
    for it in gens_iter:
        for meta, pr, gens, cap in it:
            key = (meta["family"], meta["size"], meta["set"])
            if key in done:
                continue
            t0 = time.time()
            r = measure("RS", pr, gens, cap)
            row = dict(meta, dim=r.get("dim"), status=r.get("status"), seconds=round(time.time() - t0, 2),
                       peak_mb=round(r.get("peak_mb", 0)), **(r.get("extra") or {}))
            ref = REF.get(key)
            if ref is not None:
                row["ref"] = ref
                row["match"] = row["dim"] == ref
            rows = [x for x in rows if (x["family"], x["size"], x["set"]) != key] + [row]
            out_json.write_text(json.dumps(rows, indent=1))
            print(f"{key} dim={row['dim']} {row['status']} {row['seconds']}s "
                  f"{ {k: v for k, v in row.items() if k.startswith(('dim_', 'block'))} }"
                  + (f" ref={ref} {'OK' if row['match'] else 'MISMATCH'}" if ref else ""), flush=True)
    write_tables(rows)


def write_tables(rows):
    def sec(r):
        parts = []
        for k in ("dim_sector_Rp", "dim_sector_Rm", "dim_sector", "block_size", "dim_block"):
            if r.get(k) is not None:
                parts.append(f"{k.replace('dim_', '')}={r[k]}")
        return ", ".join(parts)

    lines = ["# E0 (b) algebra census", "",
             "Exact GF(p) closures (rung RS), generic weights; one forked process per set with a time cap.",
             "`status` = exact | saturated (hit the known upper bound) | timeout (dim is a lower bound).", ""]
    tex = [r"\begin{tabular}{llrrlll}", r"\toprule",
           r"Family & Set & $n$ & pool & $\dim\mathfrak g$ & sectors / block & status \\", r"\midrule"]
    for fam in ("tsp", "ring", "path", "maxcut", "molecule"):
        rs = sorted([r for r in rows if r["family"] == fam], key=lambda r: (r["size"], r["set"]))
        if not rs:
            continue
        lines += [f"## {fam}", "", "| size | set | pool | dim | sectors / block | status | s | ref |",
                  "|---|---|---|---|---|---|---|---|"]
        for r in rs:
            ref = "" if "ref" not in r else (f"{r['ref']} ✓" if r["match"] else f"{r['ref']} ✗")
            lines.append(f"| {r['size']} | {r['set']} | {r.get('pool_size', '')} | {r['dim']} | {sec(r)} | "
                         f"{r['status']} | {r['seconds']} | {ref} |")
            esc = r"\_"
            dim = r["dim"] if r["status"] != "timeout" else "$\\geq$" + str(r["dim"])
            set_tex = r["set"].replace("_", esc)
            sec_tex = sec(r).replace("_", esc)
            tex.append(f"{fam} & {set_tex} & {r['size']} & {r.get('pool_size', '')} & {dim} & {sec_tex} & "
                       f"{r['status']} \\\\")
        lines.append("")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "e0_census.md").write_text("\n".join(lines) + "\n")
    tdir = ROOT / "reports" / "thesis" / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "res-e0-census.tex").write_text("\n".join(tex) + "\n")


if __name__ == "__main__":
    main()
