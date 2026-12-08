"""`hpcqc demo`: run any method on its own, on a small default problem, and get one figure + a health verdict.

  hpcqc demo                              table of all methods with their demo problem
  hpcqc demo adapt_qaoa                   run one method (in this process, step trace on screen)
  hpcqc demo adapt_qaoa --problem maxcut8 -vv
  hpcqc demo adapt_vqe,qubit_adapt        several methods, one after the other
  hpcqc demo --family 2                   every method of family 2, each in its own subprocess
  hpcqc demo --all --jobs 4               all methods, 4 at a time
  hpcqc demo --plot-only                  rebuild the figures and SUMMARY.md from the JSON already on disk

Output per method in results/demo/<method>/ (or <method>__<problem>/ when --problem is given):
  <run_id>.json          the run (same schema as every hpcqc run)
  traces/<run_id>.log    the step trace
  <method>.png           the standard dashboard (hpcqc figures): convergence, convergence cost, energy, CNOTs,
                         parameters, feasibility, dim(DLA), metric rank, selection signal, measurements to target,
                         saturation vs convergence (the panels that have data)
  steps.csv, runs.csv    the same runs flattened (one row per step / per run): the data behind the figure
  status.json            verdict + exit status + wall time
  stdout.log             console output (subprocess mode only)
and results/demo/SUMMARY.md + results/demo/overview.png over everything that has been run.

Verdicts: OK (target reached), RUNS (finished and improved, target not reached), NO PROGRESS (finished, energy
not below the start), FAIL (exception, adapter error or no JSON), TIMEOUT, SKIP (adapter not set up, or the
estimate is above --max-time).

Before anything starts, the time and memory are estimated (`hpcqc estimate`, from the measured wall study);
a method over --max-time (default 30 min) or over the laptop's memory is not started without --force.
Two ways to run: without the DLA (--no-dla, -v/-vv) to watch and learn how a method runs; with the DLA (default)
to see how the algebra expands, as in the real experiments.
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

ROOT = "results/demo"

# method -> (preset, params, what to look for). Small problems: every run should take seconds to about 2 minutes on the
# laptop CPU. Family 4 gets a small training budget so it finishes; its own papers use far more evaluations.
DEMOS = {
    # family 0: static ansatze and controls
    "qaoa":                ("maxcut6", {"p": 4}, "all p layers optimised together"),
    "qaoa_layerwise":      ("maxcut6", {}, "one fixed-mixer layer per step, r rises step by step"),
    "hea_vqe":             ("h2", {"layers": 2}, "hardware-efficient ansatz, no growth"),
    "random_adapt":        ("maxcut6", {}, "random operator each step: the control for gradient selection"),
    # family 1: grow from a pool
    "adapt_vqe":           ("h4", {}, "fermionic pool, chemical accuracy in about 14-19 steps"),
    "qubit_adapt":         ("h4", {}, "qubit pool, chemical accuracy near step 14"),
    "qeb_adapt":           ("h4", {}, "QEB pool of the paper: all single/double qubit excitations (238 for H4)"),
    "ceo_adapt":           ("h4", {}, "CEO-ADAPT-VQE*: OVP-CEOs, MVP-CEO when > 1 QE has a nonzero gradient"),
    "ceo_adapt_ovp":       ("h4", {}, "CEO-ADAPT-VQE with OVP-CEOs only"),
    "tetris_adapt":        ("h4", {}, "several disjoint operators per step: fewer steps than adapt_vqe"),
    "adapt_qaoa":          ("maxcut6", {}, "exact cut in about 3 layers"),
    "dynamic_adapt_qaoa":  ("maxcut6", {"p_max": 12}, "B/C/D test drops the cost layer when gamma* = 0 is a minimum"),
    "geo_adapt":           ("h4", {}, "argmax |F^-1 g|, QNGD inner loop (5 steps, eta 0.1); may jump (paper too)"),
    "geo_adapt_bfgs":      ("h4", {}, "Geo-ADAPT selection with BFGS re-optimisation"),
    "geo_adapt_diag":      ("maxcut6", {}, "natural-gradient score with the diagonal metric (our variant)"),
    "geo_adapt_spec":      ("maxcut6", {}, "spec 7 Geo rule: ridge (F + 1e-3 I)^-1 g, BFGS (the pre-fix geo_adapt)"),
    "ahwo_qaoa":           ("tsp4xy", {}, "multi-angle QAOA, mixer sum grows; feasibility stays exactly 1"),
    "ahwo_adapt_qaoa":     ("tsp4xy", {}, "our ADAPT-QAOA variant with rectangle exchanges"),
    "adapt_dla_weight":    ("tsp5f", {"pool": "city"}, "P4a: score mixes |g| and the algebra growth"),
    "adapt_algebra_aware": ("tsp5f", {"pool": "city"}, "P4b: |g| / (1 + lambda Delta dim / d0)"),
    "adapt_sat_reuse":     ("tsp5f", {"pool": "city"}, "P4d: skip pool scans while dim g is flat"),
    "adapt_sat_feedback":  ("tsp5f", {"pool": "city"}, "P4d: feedback layers while dim g is flat"),
    # family 2: grow and prune
    "pruned_adapt":        ("h4", {}, "decision factor exp(-10 i/N)/theta^2; stops on an add/remove cycle"),
    "pruned_adapt_spec":   ("maxcut8", {}, "spec 7 rule: removes small old angles, undo if E rises"),
    "ha_adapt":            ("h4", {}, "score |h sin 2 theta*| from 1-D sub-Hamiltonian VQE; adaptive pruning"),
    "ha_adapt_placeholder": ("h4", {}, "our old placeholder rule (removal by E(theta -> 0) - E)"),
    "algebraic_prune":     ("tsp5f", {"pool": "city"}, "prunes only when dim g does not shrink"),
    "pect":                ("h4", {}, "rotating active subset, adaptive pruning threshold (sparsity 0.5)"),
    "quantum_dropout":     ("maxcut6", {}, "drop 50 % of the clauses no low-lying excited state violates"),
    "vans":                ("tfim4", {}, "qvans: insert blocks, rules 1-5, accept within 1 %, rule-6 removals"),
    # family 3: feedback, no optimiser
    "falqon":              ("maxcut6", {"layers": 200}, "beta_k+1 = -A_k; E falls layer by layer"),
    "fqa":                 ("h4d", {"layers": 2000}, "driver H_1 from its ground state; slow monotone descent"),
    "fqa_multi":           ("hubbard2x2d", {"layers": 1000}, "hopping T split into commuting groups, one angle each"),
    "fqa_pool":            ("tsp5f", {"layers": 200, "drivers": "city"}, "our variant: one feedback angle per city-pool driver"),
    "falqon_c":            ("tsp4p", {"layers": 200}, "FALQON-C: cost-only circuit, feedback on cost + penalty"),
    "nova_adapt":          ("h4", {"p_max": 150}, "ADAPT selection, angle = -gamma g (gamma = 1), no re-optimisation"),
    "nova_adapt_newton":   ("h4", {"p_max": 150}, "NoVa-ADAPT with the Newton step gamma* = 1/E''(0)"),
    "nova_adapt_linesearch": ("h4", {}, "NoVa-ADAPT with an exact 1-D line search (our variant)"),
    # family 4: outer search through adapters (official code in adapters/<method>/.venv)
    "rl_qas":              ("h2", {"budget_evals": 2000}, "DDQN gate-placing agent"),
    "crlqas":              ("h2", {"budget_evals": 2000}, "RL-QAS + curriculum threshold"),
    "tensorrl_qas":        ("h2", {"budget_evals": 2000}, "tensor-network warm start + RL"),
    "gqe":                 ("h2", {"budget_evals": 2000}, "generative model over operator sequences"),
    "conditional_gqe":     ("maxcut6", {"budget_evals": 2000}, "pretrained GQCO model (general checkpoint)"),
    "dqas":                ("h2", {"budget_evals": 2000}, "differentiable architecture search"),
    "evqe":                ("h2", {"budget_evals": 2000}, "genetic search with speciation"),
    "quantumnas":          ("h2", {"budget_evals": 2000}, "SuperCircuit + evolutionary sub-circuit"),
}


def _family(name):
    return _registry()[name].family


def _registry():
    from hpcqc.policy import REGISTRY, load_methods
    load_methods()
    return REGISTRY


def method_dir(method, problem=None, root=ROOT):
    return os.path.join(root, method if not problem else f"{method}__{problem}")


# ------------------------------------------------------------------ running

def run_inprocess(method, problem=None, params=None, verbosity=1, dla=True, device="auto", out=None, root=ROOT,
                  seeds=None):
    """Run one method in this process (one run per seed). Writes JSON, trace, figure and status.json."""
    from hpcqc.runner import expand, load_config, run_one
    preset, p0, _ = DEMOS.get(method, (None, {}, ""))
    preset = problem or preset
    if preset is None:
        raise SystemExit(f"{method}: no demo problem; give --problem PRESET")
    p = dict(p0)
    p.update(params or {})
    if _family(method) == 4 and "device" not in p:
        p["device"] = device if device != "gpu" else "cuda"
    d = out or method_dir(method, problem, root)
    os.makedirs(d, exist_ok=True)
    for pat in ("*.json", "*.png", "*.pdf", "*.csv"):     # this directory belongs to this method's demo only
        for f in glob.glob(os.path.join(d, pat)):
            os.remove(f)
    meths = [{"name": method, "params": {**p, "seed": sd}} for sd in seeds] if seeds else [{"name": method, "params": p}]
    cfg = load_config({"name": f"demo_{method}", "seeds_policy": None,
                       "problems": [{"preset": preset}], "methods": meths,
                       "optimizers": [{"name": "bfgs", "gtol": 1.0e-5, "maxiter": 500}],   # runner drops it for optimiser-free methods
                       "backend": {"engine": "numpy", "device": device},
                       "diagnostics": {"dla": {"enabled": dla, "time_cap_s": 20, "worker": True, "wait_at_end_s": 10},
                                       "metric_rank": True},
                       "budget": {"B": None}, "trace": {"verbosity": verbosity, "file": True},
                       "output": {"dir": d}})
    runs, skipped = expand(cfg)
    st = {"method": method, "problem": preset, "params": p, "dir": d, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
          "seeds": list(seeds) if seeds else [p.get("seed", 0)]}
    t0 = time.time()
    if not runs:
        st.update(status="FAIL", error="; ".join(s[2] for s in skipped) or "no run expanded")
    else:
        try:
            for r in runs:
                run_one(r, cfg, verbosity=verbosity, out_dir=d)
            st["status"] = None                                 # decided from the JSON below
        except Exception as e:                                  # noqa: BLE001 - the demo reports every failure
            st.update(status="FAIL", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    st["wall_s"] = round(time.time() - t0, 2)
    _finish(d, st)
    return st


def _figure(d, st):
    """The standard dashboard (hpcqc/figures.py) of this directory, from its flattened rows; also writes
    steps.csv and runs.csv. Several seeds are drawn as median and 25-75 % band."""
    from hpcqc.figures import make_figures
    fam = _family(st["method"]) if st.get("method") in _registry() else "?"
    title = (f"{st['method']} (family {fam}) on {st.get('problem')}  ·  {st.get('status')}: "
             f"{st.get('why') or st.get('error') or ''}")
    return make_figures([d], out_dir=d, facet=None, name=st["method"], title=title)[0]


def _finish(d, st):
    js = _load(d)
    alljs = _load_all(d)
    if js is not None:
        v, why = verdict(js)
        if st.get("status") is None:
            st["status"], st["why"] = v, why
        if len(alljs) > 1:                                      # several seeds: verdict per seed
            vs = [verdict(j)[0] for j in alljs]
            st["per_seed"] = vs
            if st["status"] not in ("FAIL", "TIMEOUT"):
                st["status"] = "OK" if all(x == "OK" for x in vs) else (
                    "RUNS" if any(x in ("OK", "RUNS") for x in vs) else st["status"])
                st["why"] = f"{vs.count('OK')}/{len(vs)} seeds reached the target; last seed: {why}"
        try:
            st.pop("figure_error", None)
            st["figure"] = _figure(d, st)
            st["csv"] = os.path.join(d, "steps.csv")
        except Exception as e:                                  # noqa: BLE001
            st["figure_error"] = f"{type(e).__name__}: {e}"
    elif st.get("status") is None:
        st.update(status="FAIL", error="no result JSON written")
    json.dump(st, open(os.path.join(d, "status.json"), "w"), indent=1)


def _load_all(d):
    fs = sorted(f for f in glob.glob(os.path.join(d, "*.json")) if not f.endswith("status.json"))
    return [json.load(open(f)) for f in fs]


def _load(d):
    js = _load_all(d)
    return js[-1] if js else None


def run_subprocess(method, a):
    """Run one method as `hpcqc demo METHOD` in a child process (a crash or hang does not touch the others)."""
    d = method_dir(method, a.problem)
    os.makedirs(d, exist_ok=True)
    cmd = [sys.executable, "-m", "hpcqc.cli", "demo", method, "--device", a.device] + \
          (["--problem", a.problem] if a.problem else []) + (["--no-dla"] if a.no_dla else []) + \
          (["--set"] + a.set if a.set else []) + (["--seeds", a.seeds] if a.seeds else []) + ["--force"] + \
          ["-v"] * (a.v - 1)                                    # the parent already checked the estimate
    t0 = time.time()
    with open(os.path.join(d, "stdout.log"), "w") as log:
        # own process group: on timeout the whole tree goes (the Family 4 adapters run as grandchildren and were
        # left orphaned by a plain kill, 2026-12-08)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            import signal
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
            except Exception:                                   # noqa: BLE001
                os.killpg(proc.pid, signal.SIGKILL)
            rc = None
    wall = round(time.time() - t0, 1)
    sp = os.path.join(d, "status.json")
    if rc is None:
        st = {"method": method, "problem": a.problem or DEMOS.get(method, ("?",))[0], "dir": d, "status": "TIMEOUT",
              "why": f"no result after {a.timeout:.0f} s (raise with --timeout)", "wall_s": wall}
        js = _load(d)
        if js is not None:
            try:
                st["figure"] = _figure(d, st)
            except Exception:                                   # noqa: BLE001
                pass
        json.dump(st, open(sp, "w"), indent=1)
    elif not os.path.exists(sp) or os.path.getmtime(sp) < t0:
        tail = open(os.path.join(d, "stdout.log")).read()[-2000:]
        st = {"method": method, "problem": a.problem or DEMOS.get(method, ("?",))[0], "dir": d, "status": "FAIL",
              "error": f"exit code {rc}", "traceback": tail, "wall_s": wall}
        json.dump(st, open(sp, "w"), indent=1)
    else:
        st = json.load(open(sp))
    print(f"  {st['status']:12s} {method:22s} {st.get('problem', ''):8s} {wall:7.1f} s   {st.get('why') or st.get('error', '')}"[:160],
          flush=True)
    return st


# ------------------------------------------------------------------ verdict

def _quality(js):
    m = js["steps"][-1]["metrics"] if js["steps"] else {}
    return "r" if "r" in m else "err"


def verdict(js):
    fin, st = js.get("final") or {}, js.get("steps") or []
    ex = (st[-1].get("extra") or {}) if st else {}
    if "adapter" in ex and "not set up" in str(ex["adapter"]):
        return "SKIP", ex["adapter"]
    if "adapter_error" in ex:
        return "FAIL", "adapter error: " + str(ex["adapter_error"]).strip().splitlines()[-1][:200]
    if not st:
        return "FAIL", "no steps logged"
    q = _quality(js)
    m = st[-1]["metrics"]
    qs = f"r = {m['r']:.3f}, p_opt = {m.get('p_opt', float('nan')):.3f}" if q == "r" else f"error = {abs(m.get('err', float('nan'))):.2e}"
    if "feas" in m:
        qs += f", feasible = {m['feas']:.3f}"
    reason = fin.get("stop_reason", "")
    if fin.get("reached"):
        k = (fin.get("first_hit") or {}).get("step")
        return "OK", f"target reached{f' at step {k}' if k is not None else ''}; {qs}; stop: {reason}"
    improved = len(st) > 1 and st[-1]["E"] < st[0]["E"] - 1e-9      # step 0 = the start state (also for family 4)
    return ("RUNS" if improved else "NO PROGRESS"), f"target not reached; {qs}; stop: {reason}"


# ------------------------------------------------------------------ figures

INK, MUTED, GRID = "#1f2328", "#6e7781", "#d8dee4"
C1, C2, C3 = "#2a6fdb", "#e8710a", "#1a9e77"          # blue, orange, green: CVD-separable trio


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _ints(ax):
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))


def _logfmt(ax):
    """Plain numbers on a log y axis, with minor labels when the data span less than two decades."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    lo, hi = ax.get_ylim()
    f = FuncFormatter(lambda v, _: f"{v:.3g}")
    ax.yaxis.set_major_formatter(f)
    if lo > 0 and hi / lo < 100:
        ax.yaxis.set_minor_locator(LogLocator(subs=(2, 3, 5)))
        ax.yaxis.set_minor_formatter(f)
    else:
        ax.yaxis.set_minor_formatter(NullFormatter())


def _empty(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, fontsize=9, transform=ax.transAxes, wrap=True)
    ax.set_xticks([])
    ax.set_yticks([])


def overview(root=ROOT):
    """SUMMARY.md + overview.png (one small quality panel per method) from every status.json under root."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sts = []
    for sp in sorted(glob.glob(os.path.join(root, "*", "status.json"))):
        st = json.load(open(sp))
        st["_dir"] = os.path.dirname(sp)
        sts.append(st)
    if not sts:
        return None
    reg = _registry()
    order = {m: i for i, m in enumerate(DEMOS)}
    sts.sort(key=lambda s: (reg[s["method"]].family if s["method"] in reg else 9, order.get(s["method"], 99), s["_dir"]))
    lines = ["# Method demos", "", f"Generated by `hpcqc demo` on {time.strftime('%Y-%m-%d %H:%M')}. One row per run directory "
             "under `results/demo/`. Rerun one method with `hpcqc demo <method>`; rebuild this file with "
             "`hpcqc demo --plot-only`.", "",
             "Verdicts: **OK** target reached; **RUNS** finished and improved, target not reached; **NO PROGRESS** "
             "energy not below the start; **FAIL** exception / adapter error / no JSON; **TIMEOUT**; **SKIP** adapter not set up.", "",
             "| fam | method | problem | verdict | detail | wall (s) | figure |", "|---|---|---|---|---|---|---|"]
    counts = {}
    for st in sts:
        counts[st["status"]] = counts.get(st["status"], 0) + 1
        fam = reg[st["method"]].family if st["method"] in reg else "?"
        fig = st.get("figure")
        link = f"[png]({os.path.relpath(fig, root)})" if fig else "—"
        detail = (st.get("why") or st.get("error") or "").replace("|", "/")
        lines.append(f"| {fam} | `{st['method']}` | {st.get('problem', '')} | **{st['status']}** | {detail[:180]} | "
                     f"{st.get('wall_s', '')} | {link} |")
    lines += ["", "Totals: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), ""]
    open(os.path.join(root, "SUMMARY.md"), "w").write("\n".join(lines))

    n = len(sts)
    cols = 6
    rows = (n + cols - 1) // cols
    fig, axs = plt.subplots(rows, cols, figsize=(3.1 * cols, 2.35 * rows), squeeze=False)
    colour = {"OK": C3, "RUNS": C1, "NO PROGRESS": C2, "FAIL": "#c62828", "TIMEOUT": "#c62828", "SKIP": MUTED}
    for a, st in zip(axs.ravel(), sts):
        _style(a)
        js = _load(st["_dir"])
        title = f"{st['method']}  ·  {st.get('problem', '')}"
        if js and js.get("steps"):
            stp = js["steps"]
            kk = [s["step"] for s in stp]
            if _quality(js) == "r":
                a.plot(kk, [s["metrics"]["r"] for s in stp], color=C1, lw=1.8, marker="o" if len(stp) == 1 else None)
                a.set_ylim(-0.02, 1.05)
            else:
                a.semilogy(kk, [max(abs(s["metrics"].get("err", float("nan"))), 1e-12) for s in stp], color=C1, lw=1.8,
                           marker="o" if len(stp) == 1 else None)
                if js["problem"].get("kind") == "molecule":
                    a.axhline(1.6e-3, color=MUTED, ls=":", lw=1)
        else:
            _empty(a, st.get("error", "no data")[:60])
        a.set_title(title, fontsize=8.5, color=INK, loc="left")
        a.text(0.98, 0.04, st["status"], transform=a.transAxes, ha="right", va="bottom", fontsize=8.5, fontweight="bold",
               color=colour.get(st["status"], INK))
    for a in axs.ravel()[n:]:
        a.axis("off")
    fig.suptitle("Method demos: solution quality vs step (r for MaxCut/TSP, energy error for molecules/spins; "
                 "dotted = chemical accuracy)", fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(root, "overview.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ CLI

def demo_main(a):
    from hpcqc.cli import _kv
    reg = _registry()
    names = []
    if a.all:
        names = list(DEMOS)
    elif a.family is not None:
        names = [m for m in DEMOS if reg[m].family == a.family]
    elif a.methods:
        names = [m.strip() for m in a.methods.split(",") if m.strip()]
    if a.plot_only:
        for sp in sorted(glob.glob(os.path.join(ROOT, "*", "status.json"))):
            d = os.path.dirname(sp)
            st = json.load(open(sp))
            js = _load(d)
            if js is not None and (not names or st["method"] in names):
                st.pop("figure_error", None)
                st["figure"] = _figure(d, st)
                json.dump(st, open(sp, "w"), indent=1)
        print("overview:", overview(), "\nsummary:", os.path.join(ROOT, "SUMMARY.md"))
        return
    if not names:
        print(__doc__)
        print(f"{'method':22s} fam  {'problem':8s} what to look for")
        for m, (pre, p, note) in DEMOS.items():
            ps = " ".join(f"{k}={v}" for k, v in p.items())
            print(f"{m:22s}  {reg[m].family}   {pre:8s} {note}{f'   [{ps}]' if ps else ''}")
        missing = sorted(set(reg) - set(DEMOS))
        if missing:
            print("\nregistered but without a demo problem (use --problem):", ", ".join(missing))
        return
    bad = [m for m in names if m not in reg]
    if bad:
        raise SystemExit(f"unknown method(s): {', '.join(bad)}  (see `hpcqc list methods`)")
    if a.fresh:
        for m in names:
            shutil.rmtree(method_dir(m, a.problem), ignore_errors=True)
    from hpcqc.estimate import estimate, fmt_t, guard, worst_seconds
    nseeds = len(a.seeds.split(",")) if a.seeds else 1
    if len(names) == 1 and not a.isolated:
        seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
        preset, p0, _ = DEMOS.get(names[0], (None, {}, ""))
        guard(names[0], a.problem or preset, {**p0, **_kv(a.set)}, not a.no_dla, a.max_time / nseeds, a.force, dla_cap=20)
        st = run_inprocess(names[0], a.problem, _kv(a.set), verbosity=max(a.v, 1), dla=not a.no_dla, device=a.device,
                           seeds=seeds)
        print(f"\n{st['status']}: {st.get('why') or st.get('error', '')}")
        if st.get("figure"):
            print("figure:", st["figure"])
        overview()
        if st["status"] in ("FAIL", "TIMEOUT"):
            if st.get("traceback"):
                print(st["traceback"])
            sys.exit(1)
        return
    todo, sts = [], []
    for m in names:                                             # estimate first: never start what will not finish
        preset, p0, _ = DEMOS.get(m, (None, {}, ""))
        try:
            e = estimate(m, a.problem or preset, {**p0, **_kv(a.set)}, not a.no_dla, 20)
            w = worst_seconds(e) * nseeds
        except Exception:                                       # noqa: BLE001
            w, e = 0.0, None
        if w > a.max_time and not a.force:
            d = method_dir(m, a.problem)
            os.makedirs(d, exist_ok=True)
            st = {"method": m, "problem": a.problem or preset, "dir": d, "status": "SKIP",
                  "why": f"estimate {fmt_t(w)} > --max-time {a.max_time:.0f} s (use --force)", "wall_s": 0}
            json.dump(st, open(os.path.join(d, "status.json"), "w"), indent=1)
            print(f"  SKIP         {m:22s} {st['problem']:8s}            {st['why']}", flush=True)
            sts.append(st)
        else:
            todo.append(m)
    print(f"running {len(todo)} method(s), {a.jobs} at a time, timeout {a.timeout:.0f} s each; logs in {ROOT}/<method>/stdout.log",
          flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        sts += list(ex.map(lambda m: run_subprocess(m, a), todo))
    p = overview()
    c = {}
    for s in sts:
        c[s["status"]] = c.get(s["status"], 0) + 1
    print("\n" + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print("summary:", os.path.join(ROOT, "SUMMARY.md"), "\noverview:", p)


def add_parser(sub):
    p = sub.add_parser("demo", help="run single methods on a small default problem, one figure each",
                       description=__doc__, formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    p.add_argument("methods", nargs="?", help="method or comma list (see `hpcqc demo` without arguments)")
    p.add_argument("--all", action="store_true", help="every method in the demo table")
    p.add_argument("--family", type=int, choices=[0, 1, 2, 3, 4])
    p.add_argument("--problem", help="override the demo problem (a preset from `hpcqc list presets`)")
    p.add_argument("--set", nargs="*", help="method params k=v, e.g. --set pool=qubit eps=1e-4")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"],
                   help="statevector device; for family 4 also the adapter's torch device")
    p.add_argument("--seeds", help="comma list of method seeds, e.g. 0,1,2,3,4: one run each + a median/band figure")
    p.add_argument("--no-dla", action="store_true", help="skip the dim g panel (faster)")
    p.add_argument("--jobs", type=int, default=2, help="methods run at the same time (subprocess mode)")
    p.add_argument("--timeout", type=float, default=600, help="seconds per method (subprocess mode)")
    p.add_argument("--isolated", action="store_true", help="run a single method in a subprocess too")
    p.add_argument("--fresh", action="store_true", help="delete the method's old demo directory first")
    p.add_argument("--plot-only", action="store_true", help="rebuild figures + SUMMARY.md from existing JSON")
    p.add_argument("--max-time", type=float, default=1800,
                   help="do not start a method whose estimate (hpcqc estimate) is above this many seconds (default 30 min)")
    p.add_argument("--force", action="store_true", help="run even if the estimate is above --max-time or the memory")
    p.add_argument("-v", action="count", default=1, help="-v one line per step (default), -vv tables, -vvv everything")
    p.set_defaults(f=lambda a: demo_main(a))
    return p
