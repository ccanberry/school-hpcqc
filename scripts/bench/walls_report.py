"""Figures, fits and the markdown summary of the wall study (scripts/bench/walls.py).

Reads results/walls/<lane>.jsonl only. Writes reports/generated/walls/<lane>_{time,rounds,memory}.{png,pdf} and
reports/generated/walls.md + reports/generated/walls.json.

Models (all fitted, never assumed, except the A100 factor):
- time to finish T(size): see fit_time - the time of the first K rounds is fitted against the size (log-linear, last
  <= 3 sizes, one device) and multiplied by the predicted number of rounds; gives the growth factor per size step
  and the size where T crosses 30 min / 24 h. A factor < 1 means the time is not yet set by the size (overheads,
  fewer rounds): no extrapolation is made;
- time per round at the largest finished size: t_k = T_k - T_{k-1}, power law t_k ~ a k^b (rounds = ADAPT steps /
  layers / iterations), gives the time for R more rounds;
- memory: peak GPU memory (GPU runs) and peak RSS vs 2^q; c = bytes per amplitude from the largest run, which gives
  the largest q fitting 8 GB (RTX 4070 Laptop), 40 GB and 80 GB (A100).
A100 time = laptop time / ASSUMED_A100_SPEEDUP for GPU-sized runs (memory-bandwidth ratio, not measured here).
"""

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAP_S = 1800
GPU_GB = 8.0
A100_GB = (40.0, 80.0)
# RTX 4070 Laptop: 256 GB/s, FP64 1/64 rate; A100: 1.56 TB/s (40 GB) - 2.0 TB/s (80 GB), FP64 9.7 TFLOPS. The
# statevector kernels are bandwidth-bound, so the ratio of bandwidths (about 6-8x) is used. ASSUMPTION, not measured.
ASSUMED_A100_SPEEDUP = 6.0

# reference categorical palette (dataviz skill, references/palette.md), fixed order
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

FAMILY = {
    "qaoa": 0,
    "qaoa_layerwise": 0,
    "hea_vqe": 0,
    "random_adapt": 0,
    "adapt_qaoa": 1,
    "dynamic_adapt_qaoa": 1,
    "geo_adapt": 1,
    "geo_adapt_diag": 1,
    "tetris_adapt": 1,
    "adapt_vqe": 1,
    "qubit_adapt": 1,
    "qeb_adapt": 1,
    "ceo_adapt": 1,
    "pruned_adapt": 2,
    "ha_adapt": 2,
    "pect": 2,
    "quantum_dropout": 2,
    "vans": 2,
    "falqon": 3,
    "fqa": 3,
    "nova_adapt": 3,
}
PANELS = {
    0: "controls (fixed ansatz, random)",
    1: "Family 1: grow from a pool",
    2: "Family 2: grow and prune",
    3: "Family 3: feedback / non-variational",
    4: "Family 4: outer search (official code)",
}


# ladder ends (sizes) per lane, for the "beyond the ladder" display of extrapolated crossings
L_PROBS = {
    "maxcut": [{"lane": "maxcut", "qubits": 30, "problem": {}}],
    "search": [{"lane": "search", "qubits": 30, "problem": {}}],
    "molecule": [{"lane": "molecule", "qubits": 16, "problem": {}}],
    "tsp": [{"lane": "tsp", "qubits": 100, "problem": {"cities": 10}}],
}


def label(r):
    p = {k: v for k, v in r["params"].items() if k not in ("p_max", "layers", "stop_at_target", "budget_evals")}
    return r["method"] + (f"[{','.join(str(v) for v in p.values())}]" if p else "")


def size_of(r):
    return r["problem"].get("cities") if r["lane"] == "tsp" else r["qubits"]


def run_time(r):
    if r.get("status") == "killed":  # partial log only covers finished steps; use process wall
        return r["wall_s"]
    w = [x for x in (r.get("step_wall_s") or []) if x is not None]
    return w[-1] if w else r["wall_s"]


def load(lane):
    path = os.path.join(ROOT, "results", "walls", f"{lane}.jsonl")
    if not os.path.exists(path):
        return []
    rows = [json.loads(l) for l in open(path)]
    last = {}
    for r in rows:  # last record per (method, params, size)
        last[(label(r), size_of(r))] = r
    return list(last.values())


FULL_CAP = {"cpu": 900.0, "gpu": 600.0}  # walls.py --cap-cpu / --cap-gpu used for this study


def dev(r):
    return "gpu" if (r.get("device") or "").startswith("gpu") else "cpu"


def deadline_cut(r):
    """A time_limit/killed run whose cap was shortened by the study deadline (both full caps are >= 600 s):
    not a wall, not measured."""
    return (
        r["status"] in ("time_limit", "killed")
        and r.get("cap_s") is not None
        and r["cap_s"] < min(FULL_CAP.values()) - 1
    )


def amps(lane, s):
    """Statevector length at size s: 2^q, TSP feasible (n-1)!."""
    return float(math.factorial(int(round(s)) - 1)) if lane == "tsp" else 2.0**s


def time_to_target(r):
    """(time, round) at which the run first met the problem's target (MaxCut r >= 0.95, TSP p(best tour) >= 0.5,
    molecules |E - E_FCI| < 1.6 mHa), from the per-step wall times; None if never."""
    fh = r.get("first_hit") or {}
    w = [x for x in (r.get("step_wall_s") or []) if x is not None]
    k = fh.get("step")
    return (w[k], k) if k is not None and k < len(w) else None


def n_rounds(r):
    return len([x for x in (r.get("step_wall_s") or []) if x is not None]) - 1


def rounds_cap(r):
    p = r.get("params") or {}
    return p.get("p_max") or p.get("layers")


def fit_time(rs):
    """Size scaling of the time, separated from the number of rounds.

    1. Points: runs that finished or hit their full cap (deadline cuts excluded), on the device of the largest
       such run (the CPU->GPU switch at 15 qubits is a different machine); the last <= 3 sizes.
    2. If all points have >= 3 rounds: T_K(size) = time to finish the first K rounds, K = min rounds over the
       points (<= 20); log T_K linear in size gives the per-size-step factor at fixed rounds.
       Otherwise (one-round methods: search adapters, hea_vqe) T = total time.
    3. Rounds needed R(size): linear in size over the finished runs (>= 2), at least the largest observed, at
       most the method's round cap; rounds exponent from the round model of the largest point
       (t_k ~ k^b => T(R) ~ T_K (R/K)^(1+b), b clipped to [0, 3]).
    Returns None for < 2 usable points."""
    use = [
        r
        for r in rs
        if (r["status"] == "done" or (r["status"] == "time_limit" and not deadline_cut(r))) and r.get("step_wall_s")
    ]
    if not use:
        return None
    top = max(use, key=size_of)
    same = [r for r in use if dev(r) == dev(top)]
    pts = same if len({size_of(r) for r in same}) >= 2 else use
    pts = sorted(pts, key=size_of)[-3:]
    K = min(min(n_rounds(r) for r in pts), 20)
    if K >= 3:
        xs = [(size_of(r), [x for x in r["step_wall_s"] if x is not None][K]) for r in pts]
        mode = f"first {K} rounds"
    else:
        K = None
        xs = [(size_of(r), run_time(r)) for r in pts if r["status"] == "done"]
        mode = "total"
    xs = [(a, t) for a, t in xs if t and t >= 0.5]
    if len(xs) < 2:
        return None
    x = np.array([a for a, _ in xs], float)
    t = np.array([t for _, t in xs])
    y = np.log(t)
    b, a = np.polyfit(x, y, 1)
    lane = top["lane"]
    step = (x[-1] - x[-2]) if len(x) > 1 else 1
    # Each round touches every amplitude at least once, so the asymptotic growth per size step is at least the
    # growth of d. A smaller fitted factor means fixed per-round overheads dominate at these sizes: then fit
    # T = alpha + beta * d (non-negative least squares) instead, which tends to the d growth.
    d_ratio = amps(lane, x[-1]) / amps(lane, x[-1] - step)
    model, alpha, beta = "log-linear", None, None
    if math.exp(b * step) < d_ratio:
        from scipy.optimize import nnls

        D = np.array([amps(lane, v) for v in x])
        sc = D.max()
        (alpha, beta_s), _ = nnls(np.c_[np.ones_like(D), D / sc], t)
        beta = beta_s / sc
        model = "overhead + c·d" if beta > 0 else "no growth"
    fin = sorted([r for r in rs if r["status"] == "done" and r.get("steps")], key=size_of)
    R = {
        "slope": 0.0,
        "icpt": float(fin[-1]["steps"]) if fin else None,
        "min": max([r["steps"] for r in fin] or [0]),
        "cap": rounds_cap(top),
    }
    if len(fin) >= 2:
        f3 = fin[-3:]
        R["slope"], R["icpt"] = (float(v) for v in np.polyfit([size_of(r) for r in f3], [r["steps"] for r in f3], 1))
    # runs stopped at their full cap without reaching the target: the rounds they did are a floor on the rounds
    # needed at that size and above; their time (or estimated total) is a floor on the time at that size
    capped = [r for r in rs if r["status"] in ("time_limit", "killed") and not deadline_cut(r)]
    R["floor"] = [(size_of(r), r.get("steps") or 0) for r in capped if not r.get("reached")]
    floor_T = {}
    for r in capped:
        est = estimate_capped(r, rs)
        floor_T[size_of(r)] = max(run_time(r), est["T"] if est else 0.0)
    rm = round_model(top)
    bexp = float(np.clip(rm["b"], 0, 3)) if rm else 1.0
    fit = {
        "a": float(a),
        "b": float(b),
        "sizes": x.tolist(),
        "K": K,
        "mode": mode,
        "device": dev(top),
        "lane": lane,
        "model": model,
        "alpha": alpha,
        "beta": beta,
        "rounds": R,
        "round_exp": bexp,
        "flat": model == "no growth",
    }
    fit["floor_T"] = floor_T
    fin_top = fin[-1] if fin else None
    fit["T_last"] = run_time(fin_top) if fin_top else None
    fit["s_last"] = size_of(fin_top) if fin_top else None
    s1 = x[-1] + step
    fit["per_step_factor"] = float(base_time(fit, s1) / base_time(fit, x[-1]))
    fit["d_ratio"] = float(d_ratio)
    return fit


def base_time(fit, s):
    if fit["model"] == "overhead + c·d":
        return fit["alpha"] + fit["beta"] * amps(fit["lane"], s)
    return math.exp(fit["a"] + fit["b"] * s)


def rounds_needed(fit, s):
    R = fit["rounds"]
    if R["icpt"] is None:
        return None
    v = max([R["icpt"] + R["slope"] * s, R["min"]] + [n for sz, n in R.get("floor", []) if sz <= s])
    return min(v, R["cap"]) if R["cap"] else v


def predict(fit, s):
    """Predicted total time at size s, anchored at the largest finished run (measured time x model ratio) and
    never below the time already spent (or estimated) by a run that hit its cap at size <= s."""
    raw = _raw_predict(fit, s)
    if raw is None:
        return None
    if not fit["flat"] and fit.get("T_last") and s >= fit["s_last"]:
        r0 = _raw_predict(fit, fit["s_last"])
        raw = fit["T_last"] * raw / r0 if r0 else raw
    return max([raw] + _floors(fit, s))


def _floors(fit, s):
    """Lower bounds at s from runs that hit their cap at size sc <= s: their time (or estimated total) grown with
    the model ratio from sc to s."""
    out = []
    for sc, t in (fit.get("floor_T") or {}).items():
        if sc <= s:
            a, b = _raw_predict(fit, sc), _raw_predict(fit, s)
            out.append(t * b / a if a and b else t)
    return out


def is_floor(fit, s):
    """True if the prediction at s is set by a capped run (so it is a lower bound)."""
    raw = predict(fit, s)
    return bool(_floors(fit, s)) and raw is not None and max(_floors(fit, s)) >= raw


def _raw_predict(fit, s):
    if fit["flat"]:
        # no growth measured: scaled estimate, as if the whole run time scaled with d (same number of rounds;
        # pessimistic per round, but rounds needed may grow with size)
        if not fit.get("T_last"):
            return None
        return fit["T_last"] * amps(fit["lane"], s) / amps(fit["lane"], fit["s_last"])
    tk = base_time(fit, s)
    if fit["K"] is None:
        return tk
    Rn = rounds_needed(fit, s)
    return tk * (max(Rn, fit["K"]) / fit["K"]) ** (1 + fit["round_exp"]) if Rn else tk


def cross(fit, T):
    if fit is None or (fit["flat"] and not fit.get("T_last")):
        return None
    s0 = fit["sizes"][-1]
    for s in np.arange(s0, s0 + 80, 0.1):
        v = predict(fit, s)
        if v is not None and v >= T:
            return float(s)
    return None


def round_model(r):
    w = [x for x in (r.get("step_wall_s") or []) if x is not None]
    if len(w) < 4:
        return None
    t = np.diff(w)[1:]  # drop step 0 -> 1 (contains set-up)
    k = np.arange(2, len(t) + 2, dtype=float)
    ok = t > 0
    if ok.sum() < 3:
        return None
    b, a = np.polyfit(np.log(k[ok]), np.log(t[ok]), 1)
    return {"a": float(a), "b": float(b), "rounds": int(len(w) - 1), "t_last": float(t[-1])}


def estimate_capped(r, rs):
    """Estimated total time of a run that hit its cap: time so far + the remaining rounds, each from the run's own
    round model t_k ~ a k^b; rounds needed = linear fit of rounds vs size over the finished sizes (>= 2), else the
    rounds of the largest finished size. None if it cannot be estimated."""
    rm = round_model(r)
    fin = sorted([x for x in rs if x["status"] == "done" and x.get("steps")], key=size_of)
    if rm is None or not fin:
        return None
    cap = rounds_cap(r)
    if len(fin) >= 2:
        xs = np.array([size_of(x) for x in fin[-3:]], float)
        ys = np.array([x["steps"] for x in fin[-3:]], float)
        bb, aa = np.polyfit(xs, ys, 1)
        need = max(int(round(aa + bb * size_of(r))), fin[-1]["steps"])
        need = min(need, cap) if cap else need
    else:
        need = fin[-1]["steps"]
    done = rm["rounds"]
    T = run_time(r)
    if need <= done:
        return {"T": T, "rounds_needed": need, "rounds_done": done, "lower_bound": True}
    k = np.arange(done + 1, need + 1, dtype=float)
    return {
        "T": float(T + np.sum(np.exp(rm["a"]) * k ** rm["b"])),
        "rounds_needed": need,
        "rounds_done": done,
        "lower_bound": False,
    }


def mem_model(rs):
    """GPU memory = m0 + c * d over the GPU runs (>= 2 sizes): c bytes per amplitude, m0 the CUDA context etc.
    Falls back to host RSS of the CPU runs with d >= 2^12 when there are no GPU runs."""
    for kind, key, ok in (
        ("gpu", "peak_gpu_mem_mb", lambda r: (r.get("device") or "").startswith("gpu")),
        ("rss", "peak_rss_mb", lambda r: (r.get("d") or 0) >= 1 << 12),
    ):
        pts = sorted({(r.get("d") or (1 << r["qubits"]), r[key]) for r in rs if r.get(key) and ok(r)})
        if len(pts) >= 2:
            d = np.array([p[0] for p in pts], float)
            m = np.array([p[1] for p in pts], float) * 2**20
            c, m0 = np.polyfit(d, m, 1)
            if c > 0:
                return {
                    "kind": kind,
                    "bytes_per_amp": float(c),
                    "base_mb": float(m0 / 2**20),
                    "d_max": int(d[-1]),
                    "mb_max": float(m[-1] / 2**20),
                }
    return None


def q_for_bytes(bpa, GB, base_mb=0.0):
    free = GB * 2**30 - max(base_mb, 0) * 2**20
    return math.floor(math.log2(free / bpa)) if free > 0 else None


def fmt_t(s):
    if s is None:
        return "-"
    if s < 120:
        return f"{s:.0f} s"
    if s < 7200:
        return f"{s / 60:.0f} min"
    if s < 172800:
        return f"{s / 3600:.1f} h"
    if s < 3.15e7 * 2:
        return f"{s / 86400:.0f} d"
    return f"{s / 3.15e7:.0e} y"


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def plot_time(lane, rows, fits, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = sorted({label(r) for r in rows}, key=lambda l: (FAMILY.get(l.split("[")[0], 4), l))
    fams = sorted({FAMILY.get(l.split("[")[0], 4) for l in labels})
    color = {l: COLORS[i % len(COLORS)] for i, l in enumerate(labels)}  # fixed per method within the lane
    fig, axes = plt.subplots(1, len(fams), figsize=(max(4.2 * len(fams), 10.5), 3.8), sharey=True, squeeze=False)
    xl = "cities (feasible dim (n-1)!)" if lane == "tsp" else "qubits"
    for ax, f in zip(axes[0], fams):
        for l in [l for l in labels if FAMILY.get(l.split("[")[0], 4) == f]:
            rs = sorted([r for r in rows if label(r) == l], key=size_of)
            fin = [r for r in rs if r["status"] == "done"]
            bad = [r for r in rs if r["status"] != "done"]
            ax.plot(
                [size_of(r) for r in fin],
                [run_time(r) for r in fin],
                "-o",
                color=color[l],
                lw=2,
                ms=6,
                label=l,
                mec="white",
                mew=1,
            )
            for r in [r for r in bad if not deadline_cut(r)]:
                capped = r["status"] in ("time_limit", "killed")
                ax.plot(
                    [size_of(r)],
                    [run_time(r)],
                    marker="^" if capped else "x",
                    color=color[l],
                    ms=9,
                    mfc="white",
                    mew=2,
                    ls="none",
                )
                est = estimate_capped(r, rs) if capped else None
                if est and not est["lower_bound"]:
                    ax.plot([size_of(r), size_of(r)], [run_time(r), est["T"]], color=color[l], lw=1, ls=":")
                    ax.plot([size_of(r)], [est["T"]], marker="D", color=color[l], ms=6, mfc="white", mew=1.5)
            fit = fits.get(l)
            if fit and fin:
                s0 = size_of(fin[-1])
                step = 1 if lane == "tsp" else 2
                xs = np.arange(s0, s0 + 3 * step + 0.1, step)
                ys = [predict(fit, s) for s in xs]
                if None not in ys:
                    ax.plot(xs, ys, ls=(0, (1, 2)) if fit["flat"] else (0, (3, 2)), color=color[l], lw=1.2, alpha=0.8)
        ax.axhline(CAP_S, color=INK2, lw=0.8, ls=":")
        ax.text(ax.get_xlim()[1], CAP_S * 1.15, "30 min", color=INK2, fontsize=8, ha="right")
        ax.axhline(86400, color=INK2, lw=0.8, ls=":")
        ax.text(ax.get_xlim()[1], 86400 * 1.15, "24 h", color=INK2, fontsize=8, ha="right")
        ax.set_yscale("log")
        ax.set_title(PANELS[f], fontsize=10, color=INK, loc="left")
        style(ax, xl, "wall time to finish [s]" if f == fams[0] else "")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(
        f"Wall study, {lane}: time to finish on the laptop (o finished, ^ stopped at its cap, "
        f"◇ estimated total from its time per round, x error;\ndashed = fitted extrapolation, dotted = scaled "
        f"estimate T·d/d_last where no growth was measured)",
        fontsize=9,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}_time.{ext}", dpi=160)
    plt.close(fig)
    return color


def plot_rounds(lane, rows, color, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    any_ = False
    for l in color:
        rs = [r for r in rows if label(r) == l and len(r.get("step_wall_s") or []) > 3]
        if not rs:
            continue
        r = max(rs, key=size_of)
        w = [x for x in r["step_wall_s"] if x is not None]
        ax.plot(range(1, len(w)), np.diff(w), "-", color=color[l], lw=1.5, label=f"{l} @ {size_of(r)}")
        any_ = True
    if not any_:
        plt.close(fig)
        return
    ax.set_yscale("log")
    style(ax, "round k (ADAPT step / layer / iteration)", "time of round k [s]")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.set_title(f"{lane}: time per round at each method's largest run", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}_rounds.{ext}", dpi=160)
    plt.close(fig)


def plot_memory(lane, rows, color, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if lane == "tsp":
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for l in color:
        rs = sorted([r for r in rows if label(r) == l], key=size_of)
        pts = [
            (size_of(r), r["peak_gpu_mem_mb"] / 1024)
            for r in rs
            if r.get("peak_gpu_mem_mb") and (r.get("device") or "").startswith("gpu")
        ]
        if pts:
            ax.plot(*zip(*pts), "-o", color=color[l], lw=2, ms=6, mec="white", label=f"{l} (GPU)")
        pts = [(size_of(r), r["peak_rss_mb"] / 1024) for r in rs if r.get("peak_rss_mb")]
        if pts:
            ax.plot(*zip(*pts), ":", color=color[l], lw=1.2)
    q = np.arange(6, 35)
    ax.plot(q, 16 * 2.0**q / 2**30, color=INK, lw=1, ls="--", label="one complex128 state 16·2^q B")
    for GB, txt in ((GPU_GB, "RTX 4070 Laptop 8 GB"), (40, "A100 40 GB"), (80, "A100 80 GB")):
        ax.axhline(GB, color=INK2, lw=0.8, ls=":")
        ax.text(6.2, GB * 1.12, txt, color=INK2, fontsize=8)
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 400)
    style(ax, "qubits", "peak memory [GB] (solid GPU, dotted host RSS)")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    ax.set_title(f"{lane}: memory", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}_memory.{ext}", dpi=160)
    plt.close(fig)


def main(lanes=("maxcut", "molecule", "tsp", "search")):
    od = os.path.join(ROOT, "reports", "walls")
    os.makedirs(od, exist_ok=True)
    md = [
        "# Wall study: where the laptop stops and an A100 is needed",
        "",
        "Generated by `scripts/bench/walls_report.py` from `results/walls/*.jsonl` (runs by "
        "`scripts/bench/walls.py`). Laptop: RTX 4070 Laptop 8 GB, 22 cores, 15 GB RAM.",
        f"A100 times are laptop GPU times / {ASSUMED_A100_SPEEDUP:g} (memory-bandwidth ratio; an assumption, "
        "not measured). Size = qubits (TSP: cities, feasible dimension (n-1)!).",
        "Caps: 15 min per CPU run, 10 min per GPU run (+2 min grace before a kill). Up to 9 runs and the P2 DLA "
        "probe ran at the same time, so CPU times include contention; GPU runs took turns on the GPU through a "
        "lock, so each had the whole GPU. Runs whose cap was shortened by the study deadline are listed as "
        "'cut by deadline' and are not walls.",
        "Predictions: anchored at the largest finished run; '≥' = set by a run that hit its cap (lower bound); "
        "'~' = no growth measured yet, scaled as T·d/d_last; † = beyond the sizes run here (extrapolated "
        "further than the ladder).",
        "",
    ]
    summary = {}
    for lane in lanes:
        rows = load(lane)
        if not rows:
            continue
        labels = sorted({label(r) for r in rows}, key=lambda l: (FAMILY.get(l.split("[")[0], 4), l))
        fits = {l: fit_time([r for r in rows if label(r) == l]) for l in labels}
        color = plot_time(lane, rows, fits, os.path.join(od, lane))
        plot_rounds(lane, rows, color, os.path.join(od, lane))
        plot_memory(lane, rows, color, os.path.join(od, lane))
        md += [
            f"## {lane}",
            "",
            f"![time](walls/{lane}_time.png)",
            "",
            "| method | largest finished (time, rounds, target) | target first met at the largest size (time, round) | first not finished | growth per size step | "  # noqa: E501
            "predicted next sizes | size at 30 min / 24 h (laptop) | memory: bytes/amplitude, max qubits 8 / 80 GB |",
            "|---|---|---|---|---|---|---|---|",
        ]
        summary[lane] = {}
        for l in labels:
            rs = sorted([r for r in rows if label(r) == l], key=size_of)
            fin = [r for r in rs if r["status"] == "done"]
            cut = [r for r in rs if deadline_cut(r)]
            bad = [r for r in rs if r["status"] != "done" and not deadline_cut(r)]
            fit = fits[l]
            mm = mem_model(rs)
            lf = fin[-1] if fin else None
            rm = round_model(lf) if lf else None
            step = 1 if lane == "tsp" else 2
            nxt = []
            if fit and lf:
                le = "~ " if fit["flat"] else ""
                for k in (1, 2, 3):
                    s = size_of(lf) + k * step
                    T = predict(fit, s)
                    if T is None:
                        continue
                    nxt.append(
                        f"{s}: {'≥ ' if is_floor(fit, s) else le}{fmt_t(T)}"
                        + (f" (A100 {fmt_t(T / ASSUMED_A100_SPEEDUP)})" if lane != "tsp" and s >= 15 else "")
                    )
            c30, c24 = cross(fit, CAP_S), cross(fit, 86400)
            top = max(size_of(r) for r in L_PROBS[lane]) if lane in L_PROBS else None

            def show(c, top=top):
                if c is None:
                    return "-"
                return f"{c:.1f}†" if top is not None and c > top else f"{c:.1f}"

            mem = "-"
            if mm:
                mem = (
                    f"{mm['bytes_per_amp']:.0f} B + {mm['base_mb']:.0f} MB ({mm['kind']}), "
                    f"{q_for_bytes(mm['bytes_per_amp'], GPU_GB, mm['base_mb'])} / "
                    f"{q_for_bytes(mm['bytes_per_amp'], 80, mm['base_mb'])}"
                )
            hits = [(size_of(r), time_to_target(r)) for r in rs if time_to_target(r)]
            tt_txt = f"{hits[-1][0]}: {fmt_t(hits[-1][1][0])}, round {hits[-1][1][1]}" if hits else "never"
            b0 = bad[0] if bad else None
            est = estimate_capped(b0, rs) if b0 and b0["status"] in ("time_limit", "killed") else None
            badtxt = (
                "-"
                if not b0
                else (
                    f"{size_of(b0)}: {b0['status']} after {fmt_t(run_time(b0))}, "
                    f"{b0.get('steps')} rounds done"
                    + (
                        f"; est. total {'≥ ' if est['lower_bound'] else ''}{fmt_t(est['T'])} "
                        f"({est['rounds_needed']} rounds)"
                        if est
                        else ""
                    )
                )
            )
            md.append(
                f"| {l} | "
                + (
                    f"{size_of(lf)}: {fmt_t(run_time(lf))}, {lf.get('steps')} rounds, "
                    f"{'reached' if lf.get('reached') else 'not reached'}"
                    if lf
                    else "-"
                )
                + f" | {tt_txt} | {badtxt}"
                + (
                    "".join(
                        f"; {size_of(c)}: cut by deadline after {fmt_t(run_time(c))}, {c.get('steps')} rounds"
                        for c in cut
                    )
                )
                + " | "
                + (
                    (
                        f"×{fit['per_step_factor']:.1f} ({fit['mode']}, {fit['device']}, {fit['model']})"
                        + (": none measured; ~ = scaled estimate T·d/d_last, same rounds" if fit["flat"] else "")
                    )
                    if fit
                    else "-"
                )
                + f" | {'; '.join(nxt) or '-'} | "
                + (f"{show(c30)} / {show(c24)}" if fit else "-")
                + f" | {mem} |"
            )
            summary[lane][l] = {
                "largest_finished": size_of(lf) if lf else None,
                "time_largest_s": run_time(lf) if lf else None,
                "first_unfinished": size_of(b0) if b0 else None,
                "status_unfinished": b0["status"] if b0 else None,
                "estimate_unfinished": est,
                "fit": fit,
                "round_model": rm,
                "memory": mm,
                "size_30min": c30,
                "size_24h": c24,
            }
        md += ["", f"![rounds](walls/{lane}_rounds.png)", ""]
        if lane != "tsp":
            md += [f"![memory](walls/{lane}_memory.png)", ""]
        md += ["Round model at the largest finished run (t_k ~ a k^b):", ""]
        for l, sdict in summary[lane].items():
            rm = sdict["round_model"]
            if rm:
                md.append(
                    f"- {l}: b = {rm['b']:.2f} over {rm['rounds']} rounds; last round {fmt_t(rm['t_last'])}"
                    f"; 2x the rounds costs about x{2 ** (rm['b'] + 1):.1f} the time"
                )
        md.append("")
    open(os.path.join(ROOT, "reports", "walls.md"), "w").write("\n".join(md) + "\n")
    json.dump(summary, open(os.path.join(ROOT, "reports", "walls.json"), "w"), indent=1, default=float)
    print("\n".join(md))


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("maxcut", "molecule", "tsp", "search"))
