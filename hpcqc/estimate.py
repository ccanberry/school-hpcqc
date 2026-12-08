"""Time and memory estimates per method and problem, before a run starts ("will this finish?").

  hpcqc estimate adapt_qaoa --problem maxcut8                 one method on a preset
  hpcqc estimate adapt_vqe --type molecule --size 16 --dla    by problem type and size (qubits; cities for TSP)
  hpcqc estimate --table                                      family x problem type x size grid (RTX and A100)
  hpcqc estimate --config configs/learn/group_B.yaml --jobs 6 every run of a config, summed

Where the numbers come from (measured on this laptop, not taken from papers):
- reports/walls_measured.json: the measured time after every round of every wall-study run (snapshot of
  results/walls/*.jsonl, `hpcqc estimate --refresh`). At a measured size the estimate is the measured time to the
  round limit; between measured sizes it is interpolated; above the largest measured size the fit below is used.
- reports/walls.json, the wall study of 2026-12-08 (`scripts/bench/walls_report.py`). Each method on MaxCut
  (qubit problems), molecules, feasible TSP and the Family 4 search was run up the size ladder until it hit 15 min
  (CPU) or 10 min (GPU). The fit gives the time of the first K rounds against size, the rounds needed against size,
  and the memory per amplitude. Methods it did not run use the nearest measured method of the same family
  ("proxy" in the output).
- One-hot TSP (n_cities^2 qubits with penalty or ring-XY): measured anchors from probe P1 (3–5 cities). The ring-XY
  mixer is a dense sparse-matrix exponential, so the MaxCut model does not apply (5 cities: 69 min vs 5 s for
  MaxCut at 18 qubits).
- DLA overhead: P1 with vs without the DLA (same runs, same seeds) as added seconds per run, separately for fixed
  generator sets (QAOA, FALQON) and growing ADAPT sets; the largest exact closures of P2 say where dim g is exact.
- A100: time = RTX time / 6 for runs that use the GPU (>= 15 qubits). This is an ASSUMED factor (memory bandwidth
  2.0 vs 0.26 TB/s, minus overheads), NOT measured. Small CPU-bound runs get no speed-up. Memory: 80 GB.

Rounds: the wall study ran ADAPT methods to 200 rounds and FALQON to 2000 layers. Estimates are rescaled to the
round limit of the run (p_max / layers, or the method default: 40 rounds, 60 for TSP, 80 for qubit-ADAPT on
molecules, 400 FALQON layers), with the measured growth of the time per round. A run that reaches its target and
stops early takes less time than this.
Labels: "≈" model value, "≥" lower bound (a measured run already took longer), "≫" beyond every measurement.
All values carry the contention of the measuring runs (several lanes in parallel): treat them as ±2x.
"""
from __future__ import annotations

import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WALLS = os.path.join(ROOT, "reports", "walls.json")
A100_SPEEDUP = 6.0                       # ASSUMED, not measured (see module docstring)
RTX = {"name": "RTX 4070 Laptop", "gpu_gb": 8.0, "ram_gb": 15.0}
A100 = {"name": "A100 80 GB", "gpu_gb": 80.0}
GPU_FROM_QUBITS = 15                     # device auto: the engine moves to the GPU from 2^15 amplitudes
MOLECULE_QUBITS = {"H2": 4, "H4": 8, "LiH": 10, "LiH_full": 12, "H6": 12, "BeH2": 14, "H8": 16}
FAMILY4 = {"rl_qas", "crlqas", "tensorrl_qas", "gqe", "conditional_gqe", "dqas", "evqe", "quantumnas"}

# one-hot TSP anchors (probe P1, laptop, no DLA): cities -> {method: seconds for the default round limit}
ONEHOT = {
    3: {"qaoa_layerwise": 0.2, "falqon": 2.9, "_any": 3.0},
    4: {"qaoa_layerwise": 26.0, "falqon": 52.0, "_any": 60.0},
    5: {"qaoa_layerwise": 4164.0, "falqon": 3 * 3600.0, "_any": 4164.0},   # falqon: >= 3 h, unfinished (lower bound)
}
ONEHOT_LOWER = {(5, "falqon")}

# DLA cost measured in P1 (same runs with and without the DLA logger, cap 30 s per request), as ADDED seconds per
# run: lane -> class -> size -> (lo, hi) over the methods of that class. "fixed" = a fixed generator set {H_C, mixers}
# (QAOA, layerwise QAOA, FALQON, FQA, dropout): one hard closure, retried while it is capped; "grow" = ADAPT-type
# sets that grow by one generator per step (cheap while small, expensive once the algebra is large).
DLA_ADD = {
    "maxcut": {"fixed": {6: (27, 28), 8: (40, 40), 10: (62, 65), 12: (249, 260)},
               "grow": {6: (1, 9), 8: (7, 15), 10: (23, 650), 12: (33, 3500)}},
    "tsp": {"fixed": {4: (0, 4), 5: (0, 1), 6: (34, 53)},
            "grow": {4: (0, 1), 5: (0, 1), 6: (180, 240)}},
    "onehot": {"fixed": {3: (0, 1), 4: (30, 60)}},
}
FIXED_SET = {"qaoa", "qaoa_layerwise", "falqon", "fqa", "fqa_multi", "fqa_pool", "falqon_c", "quantum_dropout",
             "hea_vqe"}
# the same, per method where P1 measured it (seconds added by the DLA logger, mean of seeds 1090/1091)
DLA_METHOD = {
    "maxcut": {"adapt_qaoa": {6: 0.9, 8: 7.4, 10: 25, 12: 36}, "pruned_adapt": {6: 0.9, 8: 10, 10: 23, 12: 33},
               "geo_adapt_diag": {6: 6.1, 8: 10.5, 10: 140, 12: 3476}, "random_adapt": {6: 8.9, 8: 15, 10: 647},
               "qaoa_layerwise": {6: 28, 8: 40, 10: 62, 12: 249}, "falqon": {6: 27, 8: 40, 10: 65, 12: 259}},
    "tsp": {"adapt_qaoa": {4: 0, 5: 0.2, 6: 224}, "geo_adapt": {6: 196}, "pruned_adapt": {6: 218},
            "random_adapt": {6: 224}, "qaoa_layerwise": {6: 34}, "falqon": {4: 4, 5: 0.3, 6: 53}},
    "onehot": {"falqon": {3: 0, 4: 45}, "qaoa_layerwise": {3: 0, 4: 32}},
}
# largest size with an exact dim g in seconds (P2, best rung); beyond it the logger returns lower bounds
DLA_EXACT = {
    "maxcut": (10, "ADAPT generator sets exact to n = 10 (0.4 s); the QAOA set {H_C, sum X} only to n = 6 (21 s)"),
    "chain": (20, "ring / path closures exact to n = 20 in < 1 s"),
    "molecule": (10, "reachable block / sector exact to 10 qubits (LiH, 20 s); full-space qubit pool to 10 q"),
    "tsp": (5, "feasible subspace exact to 5 cities; 6 cities via R-sectors takes hours (7199 / 14 400)"),
    "onehot": (3, "one-hot TSP: exact only at 3 cities; 4 cities already times out at 30 s"),
    "search": (12, "gate-level rule, computed once at the end"),
}

# methods without a wall-study run -> measured method used instead, per lane
PROXY = {
    "maxcut": {"qaoa": "qaoa_layerwise", "hea_vqe": "qaoa_layerwise", "adapt_vqe": "adapt_qaoa[multi_qubit]",
               "qubit_adapt": "adapt_qaoa[multi_qubit]", "adapt_dla_weight": "adapt_qaoa[multi_qubit]",
               "adapt_algebra_aware": "adapt_qaoa[multi_qubit]", "adapt_sat_reuse": "adapt_qaoa[multi_qubit]",
               "adapt_sat_feedback": "adapt_qaoa[multi_qubit]", "algebraic_prune": "pruned_adapt[multi_qubit]",
               "ha_adapt": "pruned_adapt[multi_qubit]", "pect": "quantum_dropout", "vans": "random_adapt[multi_qubit]",
               "fqa": "falqon", "falqon_c": "falqon", "ahwo_qaoa": "adapt_qaoa[multi_qubit]",
               "ahwo_adapt_qaoa": "adapt_qaoa[multi_qubit]", "pruned_adapt_spec": "pruned_adapt[multi_qubit]",
               "ha_adapt_placeholder": "pruned_adapt[multi_qubit]", "geo_adapt_bfgs": "geo_adapt_diag[multi_qubit]", "geo_adapt_spec": "geo_adapt_diag[multi_qubit]",
               "fqa_pool": "falqon", "fqa_multi": "falqon", "nova_adapt_newton": "adapt_qaoa[multi_qubit]",
               "nova_adapt_linesearch": "adapt_qaoa[multi_qubit]"},
    "molecule": {"random_adapt": "adapt_vqe[fermionic]", "geo_adapt": "qubit_adapt", "geo_adapt_diag": "adapt_vqe[fermionic]",
                 "adapt_dla_weight": "adapt_vqe[fermionic]", "adapt_algebra_aware": "adapt_vqe[fermionic]",
                 "adapt_sat_reuse": "adapt_vqe[fermionic]", "adapt_sat_feedback": "adapt_vqe[fermionic]",
                 "algebraic_prune": "pruned_adapt[fermionic]", "tetris_adapt": "tetris_adapt[fermionic]",
                 "falqon": "fqa", "nova_adapt": "adapt_vqe[fermionic]", "pruned_adapt": "pruned_adapt[fermionic]",
                 "ha_adapt": "adapt_vqe[fermionic]", "adapt_vqe": "adapt_vqe[fermionic]",
                 "ha_adapt_placeholder": "ha_adapt[fermionic]", "pruned_adapt_spec": "pruned_adapt[fermionic]",
                 "ceo_adapt_ovp": "adapt_vqe[fermionic]", "geo_adapt_bfgs": "qubit_adapt", "geo_adapt_spec": "qubit_adapt", "fqa_multi": "fqa",
                 "fqa_pool": "fqa", "nova_adapt_newton": "adapt_vqe[fermionic]",
                 "nova_adapt_linesearch": "adapt_vqe[fermionic]"},
    "tsp": {"qaoa": "qaoa_layerwise", "random_adapt": "adapt_qaoa[{pool}]", "pruned_adapt": "adapt_qaoa[{pool}]",
            "dynamic_adapt_qaoa": "adapt_qaoa[{pool}]", "geo_adapt_diag": "geo_adapt[city]", "geo_adapt": "geo_adapt[city]",
            "tetris_adapt": "adapt_qaoa[{pool}]", "nova_adapt": "adapt_qaoa[{pool}]", "fqa": "falqon",
            "adapt_dla_weight": "adapt_qaoa[{pool}]", "adapt_algebra_aware": "adapt_qaoa[{pool}]",
            "adapt_sat_reuse": "adapt_qaoa[{pool}]", "adapt_sat_feedback": "adapt_qaoa[{pool}]",
            "algebraic_prune": "adapt_qaoa[{pool}]", "quantum_dropout": "qaoa_layerwise", "adapt_vqe": "adapt_qaoa[{pool}]",
            "fqa_pool": "falqon", "pruned_adapt_spec": "adapt_qaoa[{pool}]", "geo_adapt_bfgs": "geo_adapt[city]", "geo_adapt_spec": "geo_adapt[city]",
            "nova_adapt_newton": "adapt_qaoa[{pool}]", "nova_adapt_linesearch": "adapt_qaoa[{pool}]"},
    "search": {"crlqas": "rl_qas", "tensorrl_qas": "rl_qas"},
}


# ------------------------------------------------------------------ wall-study model (same as walls_report.py)

def amps(lane, s):
    return float(math.factorial(int(round(s)) - 1)) if lane == "tsp" else 2.0 ** s


def base_time(fit, s):
    if fit["model"] == "overhead + c·d":
        return fit["alpha"] + fit["beta"] * amps(fit["lane"], s)
    return math.exp(fit["a"] + fit["b"] * s)


def rounds_needed(fit, s):
    R = fit.get("rounds") or {}
    if R.get("icpt") is None:
        return None
    v = max([R["icpt"] + R["slope"] * s, R["min"]] + [n for sz, n in R.get("floor", []) if sz <= s])
    return min(v, R["cap"]) if R.get("cap") else v


def _raw(fit, s, R=None):
    if fit["flat"]:
        if not fit.get("T_last"):
            return None
        return fit["T_last"] * amps(fit["lane"], s) / amps(fit["lane"], fit["s_last"])
    tk = base_time(fit, s)
    if fit["K"] is None:
        return tk
    Rn = R if R is not None else rounds_needed(fit, s)
    return tk * (max(Rn, fit["K"]) / fit["K"]) ** (1 + fit["round_exp"]) if Rn else tk


def predict(fit, s):
    """Wall-study prediction at size s (its own round limit): anchored at the largest finished run and never below
    a capped run at size <= s (then a lower bound). Returns (seconds, is_lower_bound)."""
    raw = _raw(fit, s)
    if raw is None:
        return None, False
    if not fit["flat"] and fit.get("T_last") and fit.get("s_last") is not None and s >= fit["s_last"]:
        r0 = _raw(fit, fit["s_last"])
        raw = fit["T_last"] * raw / r0 if r0 else raw
    floors = []
    for sc, t in (fit.get("floor_T") or {}).items():
        sc = float(sc)
        if sc <= s:
            a, b = _raw(fit, sc), _raw(fit, s)
            floors.append(t * b / a if a and b else t)
    v = max([raw] + floors)
    return v, bool(floors) and max(floors) >= raw


_WALLS = None


def walls():
    global _WALLS
    if _WALLS is None:
        _WALLS = json.load(open(WALLS)) if os.path.exists(WALLS) else {}
    return _WALLS


MEASURED = os.path.join(ROOT, "reports", "walls_measured.json")
_MEAS = None


def _label(r):
    p = {k: v for k, v in r["params"].items() if k not in ("p_max", "layers", "stop_at_target", "budget_evals", "device")}
    return r["method"] + (f"[{','.join(str(v) for v in p.values())}]" if p else "")


def refresh_measured():
    """Snapshot of the wall-study runs (results/walls/<lane>.jsonl, gitignored) into reports/walls_measured.json:
    per lane, method label and size the cumulative time after every round, the status and the peak memory."""
    out = {}
    for lane in ("maxcut", "molecule", "tsp", "search"):
        path = os.path.join(ROOT, "results", "walls", f"{lane}.jsonl")
        if not os.path.exists(path):
            continue
        last = {}
        for line in open(path):
            r = json.loads(line)
            size = r["problem"].get("cities") if lane == "tsp" else r["qubits"]
            last[(_label(r), size)] = r
        for (lab, size), r in last.items():
            t = [x for x in (r.get("step_wall_s") or []) if x is not None]
            if len(t) > 400:                             # keep it small: 400 rounds, evenly spaced, plus the last
                idx = sorted(set([int(round(i)) for i in [k * (len(t) - 1) / 399 for k in range(400)]]))
                t = {str(i): t[i] for i in idx}
            else:
                t = {str(i): v for i, v in enumerate(t)}
            out.setdefault(lane, {}).setdefault(lab, {})[str(size)] = {
                "t": t, "status": r["status"], "wall_s": r.get("wall_s"), "device": r.get("device"),
                "first_hit": (r.get("first_hit") or {}).get("step"), "peak_gpu_mb": r.get("peak_gpu_mem_mb"),
                "peak_rss_mb": r.get("peak_rss_mb"), "budget_evals": r["params"].get("budget_evals")}
    json.dump(out, open(MEASURED, "w"), indent=0)
    return MEASURED


def measured():
    global _MEAS
    if _MEAS is None:
        _MEAS = json.load(open(MEASURED)) if os.path.exists(MEASURED) else {}
    return _MEAS


def _t_at(rec, R):
    """Time to finish R rounds from a measured run: the cumulative time at round R; the full wall time if the run
    stopped earlier by its own rule; a lower bound if it was cut by the cap before R rounds."""
    if R is None:                                        # whole run (one adapter call): its own time
        return rec.get("wall_s"), rec["status"] != "done"
    ks = sorted((int(k), v) for k, v in rec["t"].items())
    if not ks:
        return rec.get("wall_s"), rec["status"] != "done"
    last_k, last_t = ks[-1]
    if R <= last_k:
        for k, v in ks:                                  # first stored round >= R
            if k >= R:
                return v, False
    if rec["status"] == "done":
        return max(last_t, rec.get("wall_s") or 0), False
    return max(last_t, rec.get("wall_s") or 0) * (R / max(last_k, 1)), True


def from_measured(lane, key, size, R):
    """(seconds, lower_bound, basis) from measured runs at this size, or interpolated between measured sizes;
    None above the largest measured size (then the fitted model is used)."""
    M = measured().get(lane, {}).get(key)
    if not M:
        return None
    sizes = sorted(int(k) for k in M)
    if str(size) in M:
        t, lb = _t_at(M[str(size)], R)
        return t, lb, f"measured at this size ({M[str(size)]['device']}, {M[str(size)]['status']})"
    lo = [x for x in sizes if x < size]
    hi = [x for x in sizes if x > size]
    if not lo and hi:                                    # below the smallest measured size: that time as an upper value
        t, lb = _t_at(M[str(hi[0])], R)
        return t, False, f"below the measured range: time at the smallest measured size {hi[0]} (an upper value)"
    if lo and hi:
        a, b = lo[-1], hi[0]
        (ta, la), (tb, lb_) = _t_at(M[str(a)], R), _t_at(M[str(b)], R)
        if ta and tb:
            f = (size - a) / (b - a)
            return ta * (tb / ta) ** f, la or lb_, f"interpolated between measured sizes {a} and {b}"
    return None


# ------------------------------------------------------------------ problem -> lane, size

def problem_shape(spec):
    """(lane, size, qubits, d, label) from a problem spec or preset name. lane: maxcut | chain | molecule | tsp |
    onehot | search-compatible qubit problems use 'maxcut'."""
    from hpcqc.problems.presets import PRESETS
    if isinstance(spec, str):
        spec = dict(PRESETS[spec], preset=spec)
    elif "preset" in spec:
        spec = {**PRESETS[spec["preset"]], **spec}
    t = spec.get("type")
    if t == "molecule":
        q = MOLECULE_QUBITS.get(spec.get("name"), spec.get("qubits", 8))
        return "molecule", q, q, 2 ** q, f"{spec.get('name')} ({q} q)"
    if t == "tsp":
        c = int(spec.get("cities", 4))
        if spec.get("encoding", "feasible") == "feasible":
            return "tsp", c, None, math.factorial(c - 1), f"TSP {c} cities, feasible subspace ({math.factorial(c - 1)} states)"
        q = (c - 1) ** 2                                  # first city fixed (problems/tsp.py)
        return "onehot", c, q, 2 ** q, f"TSP {c} cities one-hot ({q} q)"
    if t in ("ring", "path"):
        n = int(spec.get("n", 6))
        return "chain", n, n, 2 ** n, f"{t} n = {n}"
    if t == "hubbard":
        q = 2 * int(spec.get("nx", 2)) * int(spec.get("ny", 2))
        return "maxcut", q, q, 2 ** q, f"Hubbard ({q} q)"
    n = int(spec.get("n", 6))
    return "maxcut", n, n, 2 ** n, f"{t} n = {n}"


def default_rounds(method, lane, params):
    p = params or {}
    for k in ("p_max", "layers", "iterations", "rounds"):
        if p.get(k):
            return int(p[k])
    if method in ("falqon", "fqa", "fqa_multi", "fqa_pool", "falqon_c"):
        return 400
    if method == "qaoa":
        return 1
    if lane == "molecule":
        return 80 if (p.get("pool") == "qubit" or method == "qubit_adapt") else 40
    if lane in ("tsp", "onehot"):
        return 60
    return 40


def _key(method, lane, params):
    W = walls().get("maxcut" if lane == "chain" else lane, {})
    pool = (params or {}).get("pool")
    cands = []
    if pool:
        cands.append(f"{method}[{pool}]")
    cands += [method] + [k for k in W if k.startswith(method + "[")]
    for k in cands:
        if k in W:
            return k, False
    px = PROXY.get("maxcut" if lane == "chain" else lane, {}).get(method)
    if px:
        px = px.format(pool=pool or "city")
        if px in W:
            return px, True
    return None, True


# ------------------------------------------------------------------ the estimate

def estimate(method, problem, params=None, dla=False, dla_cap=30.0):
    from hpcqc.policy import REGISTRY, load_methods
    load_methods()
    params = dict(params or {})
    lane, size, q, d, label = problem_shape(problem)
    fam = REGISTRY[method].family if method in REGISTRY else None
    out = {"method": method, "family": fam, "problem": label, "lane": lane, "size": size, "qubits": q, "d": d,
           "notes": [], "lower_bound": False}
    if method in ("adapt_dla_weight", "adapt_algebra_aware", "adapt_sat_reuse", "adapt_sat_feedback", "algebraic_prune"):
        dla = True                                       # these methods use the DLA inside the selection
        out["notes"].append("uses the DLA inside the selection: DLA cost always included")
    R = default_rounds(method, lane, params)
    out["rounds"] = R
    T, gpu, mem_gb = None, (q or 0) >= GPU_FROM_QUBITS, None
    if fam == 4 or method in FAMILY4:
        W = walls().get("search", {})
        k, proxy = (method, False) if method in W else (PROXY["search"].get(method), True)
        e = W.get(k) if k else None
        n = q or size
        m = from_measured("search", k, n, None) if k else None      # whole run (one adapter call)
        if m and m[0] is not None:
            T, lb = m[0] * params.get("budget_evals", 20000) / 2000.0, m[1]
            out["lower_bound"] = lb
            out["basis"] = f"wall study ({k}): {m[2]}, 2000 evaluations scaled" + (" [proxy]" if proxy else "")
        elif e and e.get("fit"):
            T, lb = predict({**e["fit"], "flat": False, "K": None}, n)       # search: total time vs size
            T = T * params.get("budget_evals", 20000) / 2000.0      # the wall study used 2000 evaluations
            out["lower_bound"] = lb
            out["basis"] = f"wall study ({k}), measured up to {e['largest_finished']} q" + (" [proxy]" if proxy else "")
            if e.get("first_unfinished") and n >= e["first_unfinished"]:
                out["notes"].append(f"{k} did not finish at {e['first_unfinished']} q ({e['status_unfinished']})")
                out["lower_bound"] = True
        else:
            out["basis"] = "no measurement"
        gpu = params.get("device", "auto") != "cpu"
        out["notes"].append("training cost scales with budget_evals (default 20000; the demo uses 2000)")
    elif lane == "onehot":
        a = ONEHOT.get(size)
        if a:
            T = a.get(method, a["_any"]) * (R / 60 if method not in ("falqon", "fqa", "fqa_multi", "fqa_pool", "falqon_c") else R / 400)
            out["lower_bound"] = (size, method) in ONEHOT_LOWER
            out["basis"] = f"probe P1 one-hot TSP, measured at {size} cities"
        else:
            last = max(ONEHOT)
            T = ONEHOT[last].get(method, ONEHOT[last]["_any"]) * 2.0 ** ((size - 1) ** 2 - (last - 1) ** 2)
            out["lower_bound"] = True
            out["basis"] = f"probe P1 at {last} cities, times 2^(extra qubits): far beyond every measurement"
            out["beyond"] = True
    else:
        k, proxy = _key(method, lane, params)
        e = walls().get("maxcut" if lane == "chain" else lane, {}).get(k) if k else None
        m = from_measured("maxcut" if lane == "chain" else lane, k, size, R) if k else None
        if m and m[0] is not None:
            T, out["lower_bound"] = m[0], m[1]
            out["basis"] = f"wall study ({k}): {m[2]}" + (" [proxy]" if proxy else "")
            mem = e.get("memory") if e else None
            if mem:
                mem_gb = (mem["base_mb"] * 2 ** 20 + mem["bytes_per_amp"] * d) / 2 ** 30
                out["mem_kind"] = "GPU memory" if mem["kind"] == "gpu" else "host RAM"
        elif e and e.get("fit"):
            fit = dict(e["fit"])
            T, lb = predict(fit, size)
            Rw = rounds_needed(fit, size) if fit.get("K") else None
            if T is not None and Rw and R < Rw and not fit["flat"]:
                T *= (R / Rw) ** (1 + fit.get("round_exp", 0.0))
            elif T is not None and fit["flat"] and e.get("round_model"):
                Rm = e["round_model"]["rounds"] or R
                if R < Rm:
                    T *= (R / Rm) ** (1 + max(e["round_model"]["b"], 0))
            out["lower_bound"] = lb
            out["basis"] = (f"wall study ({k}), measured up to size {e['largest_finished']}"
                            + (" [proxy]" if proxy else "") + ("; chain uses the MaxCut model" if lane == "chain" else ""))
            if e.get("first_unfinished") and size >= e["first_unfinished"]:
                out["notes"].append(f"{k} hit the wall-study cap at size {e['first_unfinished']} ({e['status_unfinished']})")
            if size > (e["largest_finished"] or 0) + 4:
                out["beyond"] = True
            m = e.get("memory")
            if m:
                mem_gb = (m["base_mb"] * 2 ** 20 + m["bytes_per_amp"] * d) / 2 ** 30
                out["mem_kind"] = "GPU memory" if m["kind"] == "gpu" else "host RAM"
        else:
            out["basis"] = "no measurement for this method / problem type"
    if mem_gb is None:
        bpa = 128.0 if lane in ("onehot",) else 16.0 * 8        # a few state vectors (complex128)
        mem_gb = (200 * 2 ** 20 + bpa * d) / 2 ** 30
        out.setdefault("mem_kind", "state vectors (rough)")
    out["mem_gb"] = max(mem_gb, (100 * 2 ** 20 + 64.0 * d) / 2 ** 30)   # floor: process + a few state vectors (fits can
    #                                                                  have a negative intercept at small sizes)
    # DLA (added seconds, P1); outside the measured sizes: up to rounds x cap
    if dla and T is not None:
        cls = "fixed" if method in FIXED_SET else "grow"
        exact_to, note = DLA_EXACT.get(lane, (None, ""))
        tab = DLA_ADD.get(lane, {}).get(cls, {})
        own = DLA_METHOD.get(lane, {}).get(method, {})
        if size in own:
            v = own[size]
            out["dla_range_s"] = (T + 0.5 * v, T + 2.0 * v)
            out["dla_basis"] = f"P1, this method at this size: +{v:g} s (shown x0.5-x2)"
        elif size in tab:
            lo, hi = tab[size]
            out["dla_range_s"] = (T + lo, T + hi)
            out["dla_basis"] = f"P1 with vs without the DLA at this size ({cls} generator sets): +{lo:g} to +{hi:g} s"
        elif exact_to is not None and size <= exact_to and lane in ("chain", "molecule"):
            out["dla_range_s"] = (T + 1.0, T + R * 1.0)
            out["dla_basis"] = "exact closures are fast here (P2): about 1 s per step at most"
        else:
            known = [v for k, v in (own or tab).items() if k <= size]
            last = max((v if not isinstance(v, tuple) else v[0] for v in known), default=0.0)
            steps_hard = 10 if cls == "fixed" else R               # a fixed set is closed once (retried while capped)
            hi = max(last, steps_hard * dla_cap)
            out["dla_range_s"] = (T + min(last, hi), T + hi)
            out["dla_basis"] = (f"not measured at this size: + up to {steps_hard} x DLA cap ({dla_cap:g} s); the logger "
                                f"waits at most the cap per request, then records a lower bound")
        # worker mode (the default of demo / learn / run): the run waits at most the cap per round, then logs a lower
        # bound, plus up to 60 s at the end for late answers. P1 ran the DLA inline (soft cap), so its numbers can be
        # higher; they are clipped to this bound. (Methods with the DLA inside the selection pay per candidate.)
        if method not in ("adapt_dla_weight", "adapt_algebra_aware", "adapt_sat_reuse", "adapt_sat_feedback",
                          "algebraic_prune"):
            bound = T + R * dla_cap + 60.0
            lo, hi = out["dla_range_s"]
            out["dla_range_s"] = (min(lo, bound), min(hi, bound))
        out["dla_exact"] = note
        if exact_to is not None and size > exact_to:
            out["notes"].append(f"dim g will be a lower bound here ({note})")
    if T is not None:                                    # start-up: imports, Hamiltonian / pool build (measured 3-15 s)
        T += 15.0 if lane == "molecule" else 5.0
        if out.get("dla_range_s"):
            out["dla_range_s"] = tuple(x + (15.0 if lane == "molecule" else 5.0) for x in out["dla_range_s"])
    out["rtx_s"] = T
    out["a100_s"] = (T / A100_SPEEDUP if (T is not None and gpu) else T)
    if out.get("dla_range_s") and T is not None:           # the DLA is CPU work (GF(p)): no A100 speed-up on it
        out["a100_dla_s"] = out["a100_s"] + (out["dla_range_s"][1] - T)
    out["fits_rtx"] = out["mem_gb"] <= (RTX["gpu_gb"] if gpu else RTX["ram_gb"]) * 0.9
    out["fits_a100"] = out["mem_gb"] <= A100["gpu_gb"] * 0.9
    if not out["fits_rtx"]:
        out["notes"].append(f"needs ~{out['mem_gb']:.1f} GB: does not fit the laptop ({'8 GB GPU' if gpu else '15 GB RAM'})")
    return out


def fmt_t(s, lb=False, beyond=False):
    if s is None:
        return "?"
    pre = "≫" if beyond else ("≥" if lb else "≈")
    for lim, div, u in ((90, 1, "s"), (5400, 60, "min"), (2 * 86400, 3600, "h"), (90 * 86400, 86400, "d")):
        if s < lim:
            return f"{pre} {s / div:.0f} {u}" if s / div >= 10 else f"{pre} {s / div:.1f} {u}"
    return f"{pre} {s / 3.15e7:.1f} y"


def describe(e, dla=False):
    lb, by = e.get("lower_bound"), e.get("beyond")
    lines = [f"{e['method']} (family {e['family']}) on {e['problem']}, {e['rounds']} rounds/layers max",
             f"  RTX 4070 Laptop: {fmt_t(e['rtx_s'], lb, by)}   |   A100: {fmt_t(e['a100_s'], lb, by)}"
             f"{' (assumed x6 on GPU-sized runs)' if e['a100_s'] != e['rtx_s'] else ' (CPU-bound: no A100 gain)'}",
             f"  memory: ≈ {e['mem_gb']:.2f} GB {e.get('mem_kind', '')}   |   fits laptop: {'yes' if e['fits_rtx'] else 'NO'}"
             f"   fits A100 80 GB: {'yes' if e['fits_a100'] else 'NO'}"]
    if e.get("dla_range_s"):
        lo, hi = e["dla_range_s"]
        lines.append(f"  with DLA: {fmt_t(lo, lb, by)} – {fmt_t(hi, lb, by)} on the laptop, up to "
                     f"{fmt_t(e.get('a100_dla_s'), lb, by)} on the A100 (the DLA runs on the CPU)  ({e['dla_basis']})")
    lines.append(f"  basis: {e.get('basis', '?')}")
    lines += [f"  note: {n}" for n in e["notes"]]
    return "\n".join(lines)


def worst_seconds(e):
    return max(e["dla_range_s"]) if e.get("dla_range_s") else (e["rtx_s"] or 0.0)


def guard(method, problem, params, dla, max_time, force=False, dla_cap=30.0, quiet=False):
    """Print the estimate; stop (SystemExit) if it exceeds max_time seconds, unless force."""
    try:
        e = estimate(method, problem, params, dla, dla_cap)
    except Exception as ex:                              # noqa: BLE001 - an estimate must never block a run
        if not quiet:
            print(f"(no estimate: {type(ex).__name__}: {ex})")
        return None
    if not quiet:
        print("estimate: " + describe(e, dla).replace("\n", "\n          "))
    w = worst_seconds(e)
    if max_time and w > max_time and not force:
        raise SystemExit(f"\nstopped: the estimate ({fmt_t(w)}) is above --max-time {max_time:.0f} s. "
                         f"Use a smaller problem, --no-dla, a lower p_max, or --force to run anyway.")
    if not e["fits_rtx"] and not force:
        raise SystemExit("\nstopped: the estimated memory does not fit this laptop. Run it on the A100 nodes "
                         "(scripts/slurm/run_array.sbatch) or use --force.")
    return e


# ------------------------------------------------------------------ table

TABLE = [  # (problem type, spec builder, sizes, representative methods per family)
    ("MaxCut (qubits)", lambda s: {"type": "maxcut", "n": s}, [8, 12, 16, 20, 24],
     {0: "qaoa_layerwise", 1: "adapt_qaoa", 2: "pruned_adapt", 3: "falqon", 4: "rl_qas"},
     {1: ["geo_adapt", "geo_adapt_diag", "tetris_adapt", "random_adapt"], 3: ["nova_adapt"], 4: ["evqe", "gqe", "quantumnas", "dqas"]}),
    ("Molecules (qubits)", lambda s: {"type": "molecule", "name": {8: "H4", 10: "LiH", 12: "H6", 14: "BeH2", 16: "H8"}[s]},
     [8, 10, 12, 14, 16], {0: "hea_vqe", 1: "adapt_vqe", 2: "pect", 3: "fqa"},
     {1: ["qubit_adapt", "ceo_adapt", "qeb_adapt", "tetris_adapt"], 2: ["pruned_adapt", "ha_adapt"], 3: ["nova_adapt"]}),
    ("TSP feasible (cities)", lambda s: {"type": "tsp", "cities": s, "encoding": "feasible"}, [5, 6, 7, 8, 9],
     {0: "qaoa_layerwise", 1: "adapt_qaoa", 3: "falqon"}, {1: ["geo_adapt"]}),
    ("TSP one-hot (cities)", lambda s: {"type": "tsp", "cities": s, "encoding": "onehot_ring_xy"}, [3, 4, 5, 6],
     {0: "qaoa_layerwise", 1: "ahwo_qaoa", 3: "falqon"}, {}),
]


def table_markdown(dla=False):
    lines = ["# Run-time and memory estimates (RTX 4070 Laptop vs A100)", "",
             "Generated by `hpcqc estimate --table" + (" --dla" if dla else "") + "`. Read the method notes in `hpcqc estimate --help`. "
             "A100 times are the RTX time / 6 for GPU-sized runs: an assumption, not a measurement. Values carry ±2x "
             "(contention during the measuring runs). Default round limits (40 / 60 TSP / 400 FALQON layers); a run that "
             "reaches its target stops earlier. Family 4: 2000 training evaluations.", "",
             "Symbols: ≈ model, ≥ lower bound (a measured run already took longer), ≫ far beyond every measurement, "
             "**bold** = over 30 min on the laptop, ✗ = does not fit the laptop's memory. With the DLA: a range "
             "lo–hi on the laptop (P1 measurements; at most rounds x 30 s cap + 60 s in the default worker mode) and "
             "the upper end on the A100.", ""]
    for title, mk, sizes, reps, extra in TABLE:
        lines += [f"## {title}" + (" — with the DLA" if dla else " — without the DLA"), "",
                  "| family | method | " + " | ".join(f"{s}: RTX / A100" for s in sizes) + " |",
                  "|---|---|" + "---|" * len(sizes)]
        for fam in sorted(set(reps) | set(extra)):
            for m in ([reps[fam]] if fam in reps else []) + extra.get(fam, []):
                cells = []
                for s in sizes:
                    try:
                        e = estimate(m, mk(s), {"budget_evals": 2000} if fam == 4 else {}, dla)
                    except Exception:                    # noqa: BLE001
                        cells.append("—")
                        continue
                    if e["rtx_s"] is None:
                        cells.append("— (no data)")
                        continue
                    t = worst_seconds(e)
                    lb, by = e.get("lower_bound"), e.get("beyond")
                    a = e.get("a100_dla_s") or e["a100_s"]
                    c = f"{fmt_t(t, lb, by)} / {fmt_t(a, lb, by)}"
                    if e.get("dla_range_s") and e["dla_range_s"][0] < 0.7 * e["dla_range_s"][1]:
                        c = f"{fmt_t(e['dla_range_s'][0], lb, by)}–{fmt_t(t, lb, by).lstrip('≈≥≫ ')} / {fmt_t(a, lb, by)}"
                    if t > 1800:
                        c = f"**{c}**"
                    if not e["fits_rtx"]:
                        c += " ✗"
                    cells.append(c)
                lines.append(f"| {fam} | `{m}` | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def config_estimate(path, jobs=1, dla=None, max_print=40):
    from hpcqc.runner import expand, load_config
    cfg = load_config(path)
    runs, _ = expand(cfg)
    use_dla = cfg["diagnostics"]["dla"].get("enabled", True) if dla is None else dla
    tot, worst, rows = 0.0, (0.0, None), []
    for r in runs:
        try:
            e = estimate(r["method"]["name"], r["problem"], r["method"]["params"], use_dla,
                         cfg["diagnostics"]["dla"].get("time_cap_s", 30))
        except Exception:                                # noqa: BLE001
            continue
        w = worst_seconds(e)
        tot += w
        rows.append((w, r["run_id"], e))
        if w > worst[0]:
            worst = (w, r["run_id"])
    rows.sort(reverse=True)
    print(f"{len(runs)} runs, DLA {'on' if use_dla else 'off'}: sum ≈ {fmt_t(tot)} of single-core time; "
          f"with --jobs {jobs}: ≈ {fmt_t(tot / max(jobs, 1))} wall (if the longest run allows: {fmt_t(worst[0])}, {worst[1]})")
    for w, rid, e in rows[:max_print]:
        print(f"  {fmt_t(w, e.get('lower_bound'), e.get('beyond')):>10s}  {rid}")
    return tot


def estimate_main(a):
    from hpcqc.cli import _kv
    if a.refresh:
        print("written:", refresh_measured())
        global _MEAS
        _MEAS = None
        if not a.table:
            return
    if a.table:
        md = table_markdown(a.dla)
        out = a.out or os.path.join(ROOT, "reports", "estimates" + ("_dla" if a.dla else "") + ".md")
        open(out, "w").write(md)
        print(md)
        print("written:", out)
        return
    if a.config:
        config_estimate(a.config, a.jobs, True if a.dla else (False if a.no_dla else None))
        return
    if not a.method:
        raise SystemExit("give a method (or --table / --config); see `hpcqc estimate --help`")
    if a.problem:
        prob = a.problem
    elif a.type:
        t = a.type
        if t in ("tsp", "tsp_feasible"):
            prob = {"type": "tsp", "cities": a.size, "encoding": "feasible"}
        elif t in ("onehot", "tsp_onehot"):
            prob = {"type": "tsp", "cities": a.size, "encoding": "onehot_ring_xy"}
        elif t == "molecule":
            names = {v: k for k, v in MOLECULE_QUBITS.items() if k != "LiH_full"}
            prob = {"type": "molecule", "name": names.get(a.size, "H4"), "qubits": a.size}
        else:
            prob = {"type": t, "n": a.size}
    else:
        raise SystemExit("give --problem PRESET or --type TYPE --size N")
    for m in a.method.split(","):
        print(describe(estimate(m, prob, _kv(a.set), a.dla, a.dla_cap), a.dla))
        print()


def add_parser(sub):
    p = sub.add_parser("estimate", help="time / memory estimate on the laptop and the A100 before running",
                       description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("method", nargs="?", help="method or comma list")
    p.add_argument("--problem", help="preset (hpcqc list presets)")
    p.add_argument("--type", help="maxcut | ring | path | tfim | heisenberg | molecule | tsp | onehot")
    p.add_argument("--size", type=int, help="qubits (cities for tsp / onehot)")
    p.add_argument("--set", nargs="*", help="method params k=v (p_max, layers, budget_evals, pool, ...)")
    p.add_argument("--dla", action="store_true", help="include the DLA logger")
    p.add_argument("--no-dla", action="store_true", help="with --config: force the DLA off")
    p.add_argument("--dla-cap", type=float, default=30.0)
    p.add_argument("--refresh", action="store_true", help="re-read results/walls/*.jsonl into reports/walls_measured.json")
    p.add_argument("--table", action="store_true", help="family x problem x size grid -> reports/estimates[_dla].md")
    p.add_argument("--config", help="estimate every run of a YAML config")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out")
    p.set_defaults(f=estimate_main)
    return p
