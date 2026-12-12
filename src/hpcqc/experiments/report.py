"""`hpcqc report d1|feasibility`: reports built from JSON only.

d1  (plan Section 6, benchmark D1): the frozen seminar float closure (`legacy_float`) vs the exact incremental
    tracker on the generator sequences that ADAPT-VQE actually selects.
    Cases (D1_CASES): spin models x pools hea_pauli/exchange, H2/H4 qubit pool (HF start), weighted MaxCut-6
    ADAPT-QAOA (generic float weights in H_C).
    Per case:
      1. one ADAPT run (no DLA during the run) -> ordered list of distinct selected operators;
      2. per step k: legacy closure of the first k operators (recomputed from scratch, cap 60 s, as the seminar
         code did) vs the exact tracker (incremental, GF(p) / Pauli backend); time, dimension, status;
      3. pool algebra (the seminar computed it for n <= 4): legacy vs exact;
      4. the cost of one `dla_weight` selection step (seminar: one legacy closure per pool candidate, cap 1.5 s)
         vs the exact `delta(mode="full")`, at step k = min(3, K); how many candidate deltas disagree.
    Flags: legacy timed out (the old code returns the partial count as the dimension); legacy != exact.
    Writes reports/generated/d1_dla_before_after.json, then the markdown from that JSON.

feasibility: collects reports/generated/probe_*.json (written by `hpcqc probe`) and d1 into
             reports/generated/feasibility.md.
"""

from __future__ import annotations

import json
import os
import platform
import time

from hpcqc import paths

D1_CASES = [
    ("h2", "qubit", "adapt_vqe"),
    ("tfim4", "hea_pauli", "adapt_vqe"),
    ("tfim4", "exchange", "adapt_vqe"),
    ("heis6", "hea_pauli", "adapt_vqe"),
    ("heis6", "exchange", "adapt_vqe"),
    ("maxcut6", "multi_qubit", "adapt_qaoa"),
    ("h4", "qubit", "adapt_vqe"),
    ("heis8", "hea_pauli", "adapt_vqe"),
    ("heis8", "exchange", "adapt_vqe"),
]


def _hardware():
    import psutil

    out = {
        "cpu": platform.processor() or platform.machine(),
        "cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "platform": platform.platform(),
    }
    try:
        import subprocess

        g = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        out["gpu"] = g.stdout.strip() or None
    except Exception:
        out["gpu"] = None
    return out


def _exact_view(pr, gens):
    from hpcqc.dla.tracker import gen_is_unit_string

    if all(gen_is_unit_string(g) for g in gens):
        return "pauli"
    if pr.n >= 7:
        return "sentence"
    return "full"


def _tracker(pr, gens):
    from hpcqc.dla import AlgebraTracker

    return AlgebraTracker(
        pr, spaces=(_exact_view(pr, gens),), backend="auto", time_cap_s=600, dim_cap=None, worker=False, hint_gens=gens
    )


def d1_case(preset, pool, method="adapt_vqe", legacy_cap=60.0, p_max=30, cand_cap=1.5, log=print):
    """Each problem keeps its own start state (HF for molecules, preset start for spin models, |+>^n for MaxCut).
    With a cost layer (adapt_qaoa) the generator set is {H_C} + selected operators (spec 8.1); H_C has generic
    float weights, which is where a float closure with a 1e-10 cut can miscount."""
    from hpcqc.core.generators import to_pennylane
    from hpcqc.core.policy import Ctx, grow
    from hpcqc.dla.legacy_float import legacy_dla_dim
    from hpcqc.methods.registry import make_policy
    from hpcqc.problems import make_problem

    pr = make_problem({"preset": preset})
    pool_gens = pr.pool(pool)
    t0 = time.time()
    pol = make_policy(method, pool=pool, p_max=p_max)
    s = grow(pol, Ctx(pr, diagnostics={"metric_rank": False}))
    adapt_s = time.time() - t0
    byname = {g.name: g for g in pool_gens}
    cost = getattr(pol, "cost_layer", False)
    seq, seen = ([pr.HC] if cost else []), set()
    for L in s.layers:
        if L.name not in seen:
            seen.add(L.name)
            seq.append(byname[L.name])
    case = {
        "problem": preset,
        "pool": pool,
        "method": method,
        "cost_layer": bool(cost),
        "n": pr.n,
        "pool_size": len(pool_gens),
        "adapt_steps": len(s.layers),
        "distinct": len(seq),
        "adapt_seconds": round(adapt_s, 2),
        "E": s.E,
        "E0": pr.E0,
        "view": _exact_view(pr, seq or pool_gens),
        "steps": [],
    }
    log(
        f"[d1] {preset}/{pool}/{method}: ADAPT {len(s.layers)} steps ({len(seq)} distinct) in {adapt_s:.1f}s, "
        f"view {case['view']}"
    )
    tr = _tracker(pr, seq)
    legacy_timeouts = 0
    for k, g in enumerate(seq, 1):
        t1 = time.time()
        r = dict(tr.add(g.name, g).refresh())
        ex_s = time.time() - t1
        row = {"k": k, "op": g.name, "exact_dim": r["dim"], "exact_status": r["status"], "exact_s": round(ex_s, 4)}
        if legacy_timeouts >= 2:
            row.update(legacy_dim=None, legacy_status="skipped (2 timeouts before)", legacy_s=None)
        else:
            ld, to, ls = legacy_dla_dim([to_pennylane(x) for x in seq[:k]], timeout_s=legacy_cap)
            legacy_timeouts = legacy_timeouts + 1 if to else 0
            row.update(
                legacy_dim=ld,
                legacy_status="timeout" if to else ("error" if ld is None else "done"),
                legacy_s=round(ls, 4),
            )
        row["flag"] = _flag(row)
        case["steps"].append(row)
        log(
            f"   k={k:2d} {g.name:10s} exact {r['dim']} ({r['status']}, {ex_s:.3f}s)  legacy "
            f"{row['legacy_dim']} ({row['legacy_status']}, {row['legacy_s']}s) {row['flag']}"
        )
    tr.close()
    # pool algebra (seminar: only for n <= 4)
    if pr.n <= 4:
        t1 = time.time()
        tp = _tracker(pr, pool_gens)
        r = None
        for g in pool_gens:
            r = tp.add(g.name, g)
        r = dict(r.refresh())
        ex_s = time.time() - t1
        ld, to, ls = legacy_dla_dim([to_pennylane(x) for x in pool_gens], timeout_s=legacy_cap)
        case["pool_algebra"] = {
            "exact_dim": r["dim"],
            "exact_status": r["status"],
            "exact_s": round(ex_s, 4),
            "legacy_dim": ld,
            "legacy_status": "timeout" if to else "done",
            "legacy_s": round(ls, 4),
        }
        case["pool_algebra"]["flag"] = _flag(case["pool_algebra"])
    # one dla_weight scoring step
    k = min(3, len(seq))
    if k:
        base = seq[:k]
        tb = _tracker(pr, base + pool_gens)
        for g in base:
            tb.add(g.name, g)
        cur_exact = tb.current()["dim"]
        t1 = time.time()
        ld0, _, _ = legacy_dla_dim([to_pennylane(x) for x in base], timeout_s=legacy_cap)
        leg = []
        for c in pool_gens:
            d, to, _ = legacy_dla_dim([to_pennylane(x) for x in base + [c]], timeout_s=cand_cap)
            leg.append((None if d is None or ld0 is None else d - ld0, to))
        leg_s = time.time() - t1
        t1 = time.time()
        exd = [tb.delta(c, mode="full", time_cap_s=30.0) for c in pool_gens]
        ex_s = time.time() - t1
        tb.close()
        dis = sum(1 for (a, _), (b, st) in zip(leg, exd) if st == "exact" and a is not None and a != b)
        case["selection_step"] = {
            "k": k,
            "candidates": len(pool_gens),
            "base_dim_exact": cur_exact,
            "base_dim_legacy": ld0,
            "legacy_s": round(leg_s, 3),
            "legacy_timeouts": sum(1 for _, to in leg if to),
            "exact_s": round(ex_s, 3),
            "exact_not_exact": sum(1 for _, st in exd if st != "exact"),
            "delta_disagreements": dis,
            "legacy_deltas": [a for a, _ in leg],
            "exact_deltas": [b for b, _ in exd],
        }
        log(
            f"   selection step k={k}: legacy {leg_s:.2f}s ({case['selection_step']['legacy_timeouts']} timeouts), "
            f"exact {ex_s:.2f}s, delta disagreements {dis}/{len(pool_gens)}"
        )
    return case


def _flag(row):
    if row.get("legacy_status") == "timeout":
        return "LEGACY TIMEOUT (partial count reported as dim)"
    if row.get("legacy_status", "").startswith("skipped"):
        return "legacy skipped"
    if row.get("legacy_dim") is None:
        return "legacy error"
    if row.get("exact_status") not in ("exact", "saturated"):
        return f"exact {row.get('exact_status')}"
    if row["legacy_dim"] != row["exact_dim"]:
        return "MISMATCH"
    return ""


def d1(quick=False, out=None):
    out = out or str(paths.GENERATED)
    from hpcqc.experiments.logger import versions

    cases = D1_CASES[:6] if quick else D1_CASES
    os.makedirs(out, exist_ok=True)
    res = {
        "benchmark": "D1",
        "versions": versions(),
        "hardware": _hardware(),
        "legacy_cap_s": 60.0,
        "cand_cap_s": 1.5,
        "cases": [],
    }
    t0 = time.time()
    path = os.path.join(out, "d1_dla_before_after.json")
    if os.path.exists(path):  # resume: keep finished cases
        with open(path, encoding="utf-8") as f:
            res["cases"] = json.load(f).get("cases", [])
    done = {(c["problem"], c["pool"], c.get("method", "adapt_vqe")) for c in res["cases"]}
    for pre, pool, meth in cases:
        if (pre, pool, meth) in done:
            continue
        res["cases"].append(d1_case(pre, pool, meth))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, default=str)
    res["wall_s"] = round(time.time() - t0, 1)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    md = d1_markdown(path)
    with open(os.path.join(out, "d1_dla_before_after.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("wrote", path, "and", os.path.join(out, "d1_dla_before_after.md"))


def d1_markdown(path):
    with open(path, encoding="utf-8") as f:
        res = json.load(f)
    L = [
        "# D1: seminar float DLA closure vs exact tracker",
        "",
        f"Generated by `hpcqc report d1` from `{os.path.basename(path)}`. Hardware: {res['hardware']}. "
        f"Legacy cap {res['legacy_cap_s']} s per closure (seminar default), {res['cand_cap_s']} s per candidate "
        "in the `dla_weight` selection step.",
        "",
        "The legacy closure (`core/adapt_vqe.py:_compute_dla_dim`, frozen in `legacy_float.py`) brackets every pair "
        "of basis elements in floating point with a 1e-10 cut and is recomputed from scratch at every step. The "
        "exact tracker works over GF(p) (or as a Pauli-string set closure for single unit strings), brackets only "
        "with the generators, and is incremental.",
        "",
        "## Summary",
        "",
        "| problem | pool | n | ADAPT steps (distinct) | final dim exact | final dim legacy | legacy time total (s) "
        "| exact time total (s) | flagged steps | pool algebra exact / legacy | selection step legacy / exact (s) "
        "| delta disagreements |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in res["cases"]:
        st = c["steps"]
        lt = sum(x["legacy_s"] or 0 for x in st)
        et = sum(x["exact_s"] or 0 for x in st)
        nf = sum(1 for x in st if x["flag"])
        last = st[-1] if st else {}
        pa = c.get("pool_algebra")
        pas = (
            f"{pa['exact_dim']} / {pa['legacy_dim']}{' (timeout)' if pa['legacy_status'] == 'timeout' else ''}"
            if pa
            else "n/a (n > 4)"
        )
        ss = c.get("selection_step")
        sss = f"{ss['legacy_s']} ({ss['legacy_timeouts']} t/o) / {ss['exact_s']}" if ss else ""
        sd = f"{ss['delta_disagreements']}/{ss['candidates']}" if ss else ""
        L.append(
            f"| {c['problem']} | {c['pool']} | {c['n']} | {c['adapt_steps']} ({c['distinct']}) | "
            f"{last.get('exact_dim')} | {last.get('legacy_dim')} ({last.get('legacy_status')}) | {lt:.1f} | "
            f"{et:.2f} | {nf}/{len(st)} | {pas} | {sss} | {sd} |"
        )
    L += ["", "## Per-step tables", ""]
    for c in res["cases"]:
        L += [
            f"### {c['problem']} / {c['pool']} (exact view: {c['view']}, {c.get('method')}, generators {'H_C + ' if c.get('cost_layer') else ''}selected)",  # noqa: E501
            "",
            "| k | operator | exact dim | status | s | legacy dim | legacy status | s | flag |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for x in c["steps"]:
            L.append(
                f"| {x['k']} | {x['op']} | {x['exact_dim']} | {x['exact_status']} | {x['exact_s']} | "
                f"{x['legacy_dim']} | {x['legacy_status']} | {x['legacy_s']} | {x['flag']} |"
            )
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- feasibility


def feasibility(out=None):
    out = out or str(paths.GENERATED)
    from hpcqc.experiments.probes import feasibility_markdown

    md = feasibility_markdown(out)
    with open(os.path.join(out, "feasibility.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print("wrote", os.path.join(out, "feasibility.md"))


def report_main(a):
    out = getattr(a, "out", None) or str(paths.GENERATED)
    if a.which == "d1":
        d1(quick=a.quick, out=out)
    else:
        feasibility(out=out)
