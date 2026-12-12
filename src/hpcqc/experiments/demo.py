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

from hpcqc import paths

ROOT = paths.results("demo")


def demos() -> dict:
    """method -> (preset, params, what to look for), from the method catalogue (hpcqc.methods.catalog). Small
    problems: every demo should take seconds to about 2 minutes on the laptop CPU."""
    return {n: s.demo for n, s in _registry().items() if s.demo}


def _family(name):
    return _registry()[name].family


def _registry():
    from hpcqc.methods.registry import load_methods

    return load_methods()


def method_dir(method, problem=None, root=ROOT):
    return os.path.join(root, method if not problem else f"{method}__{problem}")


# ------------------------------------------------------------------ running


def run_inprocess(
    method, problem=None, params=None, verbosity=1, dla=True, device="auto", out=None, root=ROOT, seeds=None
):
    """Run one method in this process (one run per seed). Writes JSON, trace, figure and status.json."""
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.experiments.runner import run_one

    preset, p0, _ = demos().get(method, (None, {}, ""))
    preset = problem or preset
    if preset is None:
        raise SystemExit(f"{method}: no demo problem; give --problem PRESET")
    p = dict(p0)
    p.update(params or {})
    if _family(method) == 4 and "device" not in p:
        p["device"] = device if device != "gpu" else "cuda"
    d = out or method_dir(method, problem, root)
    os.makedirs(d, exist_ok=True)
    for pat in ("*.json", "*.png", "*.pdf", "*.csv"):  # this directory belongs to this method's demo only
        for f in glob.glob(os.path.join(d, pat)):
            os.remove(f)
    meths = (
        [{"name": method, "params": {**p, "seed": sd}} for sd in seeds] if seeds else [{"name": method, "params": p}]
    )
    cfg = load_config(
        {
            "name": f"demo_{method}",
            "seeds_policy": None,
            "problems": [{"preset": preset}],
            "methods": meths,
            "optimizers": [
                {"name": "bfgs", "gtol": 1.0e-5, "maxiter": 500}
            ],  # runner drops it for optimiser-free methods
            "backend": {"engine": "numpy", "device": device},
            "diagnostics": {
                "dla": {"enabled": dla, "time_cap_s": 20, "worker": True, "wait_at_end_s": 10},
                "metric_rank": True,
            },
            "budget": {"B": None},
            "trace": {"verbosity": verbosity, "file": True},
            "output": {"dir": d},
        }
    )
    runs, skipped = expand(cfg)
    st = {
        "method": method,
        "problem": preset,
        "params": p,
        "dir": d,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seeds": list(seeds) if seeds else [p.get("seed", 0)],
    }
    t0 = time.time()
    if not runs:
        st.update(status="FAIL", error="; ".join(s[2] for s in skipped) or "no run expanded")
    else:
        try:
            for r in runs:
                run_one(r, cfg, verbosity=verbosity, out_dir=d)
            st["status"] = None  # decided from the JSON below
        except Exception as e:  # noqa: BLE001 - the demo reports every failure
            st.update(status="FAIL", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
    st["wall_s"] = round(time.time() - t0, 2)
    _finish(d, st)
    return st


def _figure(d, st):
    """The standard dashboard (hpcqc/figures.py) of this directory, from its flattened rows; also writes
    steps.csv and runs.csv. Several seeds are drawn as median and 25-75 % band."""
    from hpcqc.analysis.figures import make_figures

    fam = _family(st["method"]) if st.get("method") in _registry() else "?"
    title = (
        f"{st['method']} (family {fam}) on {st.get('problem')}  ·  {st.get('status')}: "
        f"{st.get('why') or st.get('error') or ''}"
    )
    return make_figures([d], out_dir=d, facet=None, name=st["method"], title=title)[0]


def _finish(d, st):
    js = _load(d)
    alljs = _load_all(d)
    if js is not None:
        v, why = verdict(js)
        if st.get("status") is None:
            st["status"], st["why"] = v, why
        if len(alljs) > 1:  # several seeds: verdict per seed
            vs = [verdict(j)[0] for j in alljs]
            st["per_seed"] = vs
            if st["status"] not in ("FAIL", "TIMEOUT"):
                st["status"] = (
                    "OK"
                    if all(x == "OK" for x in vs)
                    else ("RUNS" if any(x in ("OK", "RUNS") for x in vs) else st["status"])
                )
                st["why"] = f"{vs.count('OK')}/{len(vs)} seeds reached the target; last seed: {why}"
        try:
            st.pop("figure_error", None)
            st["figure"] = _figure(d, st)
            st["csv"] = os.path.join(d, "steps.csv")
        except Exception as e:  # noqa: BLE001
            st["figure_error"] = f"{type(e).__name__}: {e}"
    elif st.get("status") is None:
        st.update(status="FAIL", error="no result JSON written")
    json.dump(st, open(os.path.join(d, "status.json"), "w", encoding="utf-8"), indent=1)


def _load_all(d):
    fs = sorted(f for f in glob.glob(os.path.join(d, "*.json")) if not f.endswith("status.json"))
    return [json.load(open(f, encoding="utf-8")) for f in fs]


def _load(d):
    js = _load_all(d)
    return js[-1] if js else None


def run_subprocess(method, a):
    """Run one method as `hpcqc demo METHOD` in a child process (a crash or hang does not touch the others)."""
    d = method_dir(method, a.problem)
    os.makedirs(d, exist_ok=True)
    cmd = (
        [sys.executable, "-m", "hpcqc.cli", "demo", method, "--device", a.device]
        + (["--problem", a.problem] if a.problem else [])
        + (["--no-dla"] if a.no_dla else [])
        + (["--set"] + a.set if a.set else [])
        + (["--seeds", a.seeds] if a.seeds else [])
        + ["--force"]
        + ["-v"] * (a.v - 1)
    )  # the parent already checked the estimate
    t0 = time.time()
    with open(os.path.join(d, "stdout.log"), "w", encoding="utf-8") as log:
        # own process group: on timeout the whole tree goes (the Family 4 adapters run as grandchildren and were
        # left orphaned by a plain kill, 2026-12-08)
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=a.timeout)
        except subprocess.TimeoutExpired:
            import signal

            try:
                os.killpg(proc.pid, signal.SIGTERM) if hasattr(os, "killpg") else proc.terminate()
                proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                os.killpg(proc.pid, signal.SIGKILL) if hasattr(os, "killpg") else proc.kill()
            rc = None
    wall = round(time.time() - t0, 1)
    sp = os.path.join(d, "status.json")
    if rc is None:
        st = {
            "method": method,
            "problem": a.problem or demos().get(method, ("?",))[0],
            "dir": d,
            "status": "TIMEOUT",
            "why": f"no result after {a.timeout:.0f} s (raise with --timeout)",
            "wall_s": wall,
        }
        js = _load(d)
        if js is not None:
            try:
                st["figure"] = _figure(d, st)
            except Exception:  # noqa: BLE001
                pass
        json.dump(st, open(sp, "w", encoding="utf-8"), indent=1)
    elif not os.path.exists(sp) or os.path.getmtime(sp) < t0:
        tail = open(os.path.join(d, "stdout.log"), encoding="utf-8").read()[-2000:]
        st = {
            "method": method,
            "problem": a.problem or demos().get(method, ("?",))[0],
            "dir": d,
            "status": "FAIL",
            "error": f"exit code {rc}",
            "traceback": tail,
            "wall_s": wall,
        }
        json.dump(st, open(sp, "w", encoding="utf-8"), indent=1)
    else:
        st = json.load(open(sp, encoding="utf-8"))
    print(
        f"  {st['status']:12s} {method:22s} {st.get('problem', ''):8s} {wall:7.1f} s   {st.get('why') or st.get('error', '')}"[  # noqa: E501
            :160
        ],
        flush=True,
    )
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
    qs = (
        f"r = {m['r']:.3f}, p_opt = {m.get('p_opt', float('nan')):.3f}"
        if q == "r"
        else f"error = {abs(m.get('err', float('nan'))):.2e}"
    )
    if "feas" in m:
        qs += f", feasible = {m['feas']:.3f}"
    reason = fin.get("stop_reason", "")
    if fin.get("reached"):
        k = (fin.get("first_hit") or {}).get("step")
        return "OK", f"target reached{f' at step {k}' if k is not None else ''}; {qs}; stop: {reason}"
    improved = len(st) > 1 and st[-1]["E"] < st[0]["E"] - 1e-9  # step 0 = the start state (also for family 4)
    return ("RUNS" if improved else "NO PROGRESS"), f"target not reached; {qs}; stop: {reason}"


# ------------------------------------------------------------------ figures

from hpcqc.analysis.style import C1, C2, C3, GRID, INK, MUTED  # noqa: E402,F401
from hpcqc.analysis.style import empty_panel as _empty  # noqa: E402
from hpcqc.analysis.style import style_axes as _style  # noqa: E402


def overview(root=ROOT):
    """SUMMARY.md + overview.png (one small quality panel per method) from every status.json under root."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sts = []
    for sp in sorted(glob.glob(os.path.join(root, "*", "status.json"))):
        st = json.load(open(sp, encoding="utf-8"))
        st["_dir"] = os.path.dirname(sp)
        sts.append(st)
    if not sts:
        return None
    reg = _registry()
    order = {m: i for i, m in enumerate(demos())}
    sts.sort(
        key=lambda s: (reg[s["method"]].family if s["method"] in reg else 9, order.get(s["method"], 99), s["_dir"])
    )
    lines = [
        "# Method demos",
        "",
        f"Generated by `hpcqc demo` on {time.strftime('%Y-%m-%d %H:%M')}. One row per run directory "
        "under `results/demo/`. Rerun one method with `hpcqc demo <method>`; rebuild this file with "
        "`hpcqc demo --plot-only`.",
        "",
        "Verdicts: **OK** target reached; **RUNS** finished and improved, target not reached; **NO PROGRESS** "
        "energy not below the start; **FAIL** exception / adapter error / no JSON; **TIMEOUT**; **SKIP** adapter not set up.",  # noqa: E501
        "",
        "| fam | method | problem | verdict | detail | wall (s) | figure |",
        "|---|---|---|---|---|---|---|",
    ]
    counts = {}
    for st in sts:
        counts[st["status"]] = counts.get(st["status"], 0) + 1
        fam = reg[st["method"]].family if st["method"] in reg else "?"
        fig = st.get("figure")
        link = f"[png]({os.path.relpath(fig, root)})" if fig else "—"
        detail = (st.get("why") or st.get("error") or "").replace("|", "/")
        lines.append(
            f"| {fam} | `{st['method']}` | {st.get('problem', '')} | **{st['status']}** | {detail[:180]} | "
            f"{st.get('wall_s', '')} | {link} |"
        )
    lines += ["", "Totals: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), ""]
    open(os.path.join(root, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(lines))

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
                a.semilogy(
                    kk,
                    [max(abs(s["metrics"].get("err", float("nan"))), 1e-12) for s in stp],
                    color=C1,
                    lw=1.8,
                    marker="o" if len(stp) == 1 else None,
                )
                if js["problem"].get("kind") == "molecule":
                    a.axhline(1.6e-3, color=MUTED, ls=":", lw=1)
        else:
            _empty(a, st.get("error", "no data")[:60])
        a.set_title(title, fontsize=8.5, color=INK, loc="left")
        a.text(
            0.98,
            0.04,
            st["status"],
            transform=a.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=colour.get(st["status"], INK),
        )
    for a in axs.ravel()[n:]:
        a.axis("off")
    fig.suptitle(
        "Method demos: solution quality vs step (r for MaxCut/TSP, energy error for molecules/spins; "
        "dotted = chemical accuracy)",
        fontsize=10.5,
        color=INK,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = os.path.join(root, "overview.png")
    fig.savefig(p, dpi=110)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ CLI


def demo_main(a):
    from hpcqc.experiments.config import parse_kv as _kv

    reg = _registry()
    names = []
    if a.all:
        names = list(demos())
    elif a.family is not None:
        names = [m for m in demos() if reg[m].family == a.family]
    elif a.methods:
        names = [m.strip() for m in a.methods.split(",") if m.strip()]
    if a.plot_only:
        for sp in sorted(glob.glob(os.path.join(ROOT, "*", "status.json"))):
            d = os.path.dirname(sp)
            st = json.load(open(sp, encoding="utf-8"))
            js = _load(d)
            if js is not None and (not names or st["method"] in names):
                st.pop("figure_error", None)
                st["figure"] = _figure(d, st)
                json.dump(st, open(sp, "w", encoding="utf-8"), indent=1)
        print("overview:", overview(), "\nsummary:", os.path.join(ROOT, "SUMMARY.md"))
        return
    if not names:
        print(__doc__)
        print(f"{'method':22s} fam  {'problem':8s} what to look for")
        for m, (pre, p, note) in demos().items():
            ps = " ".join(f"{k}={v}" for k, v in p.items())
            print(f"{m:22s}  {reg[m].family}   {pre:8s} {note}{f'   [{ps}]' if ps else ''}")
        missing = sorted(set(reg) - set(demos()))
        if missing:
            print("\nregistered but without a demo problem (use --problem):", ", ".join(missing))
        return
    bad = [m for m in names if m not in reg]
    if bad:
        raise SystemExit(f"unknown method(s): {', '.join(bad)}  (see `hpcqc list methods`)")
    if a.fresh:
        for m in names:
            shutil.rmtree(method_dir(m, a.problem), ignore_errors=True)
    from hpcqc.experiments.estimate import estimate, fmt_t, guard, worst_seconds

    nseeds = len(a.seeds.split(",")) if a.seeds else 1
    if len(names) == 1 and not a.isolated:
        seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else None
        preset, p0, _ = demos().get(names[0], (None, {}, ""))
        guard(
            names[0], a.problem or preset, {**p0, **_kv(a.set)}, not a.no_dla, a.max_time / nseeds, a.force, dla_cap=20
        )
        st = run_inprocess(
            names[0], a.problem, _kv(a.set), verbosity=max(a.v, 1), dla=not a.no_dla, device=a.device, seeds=seeds
        )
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
    for m in names:  # estimate first: never start what will not finish
        preset, p0, _ = demos().get(m, (None, {}, ""))
        try:
            e = estimate(m, a.problem or preset, {**p0, **_kv(a.set)}, not a.no_dla, 20)
            w = worst_seconds(e) * nseeds
        except Exception:  # noqa: BLE001
            w, e = 0.0, None
        if w > a.max_time and not a.force:
            d = method_dir(m, a.problem)
            os.makedirs(d, exist_ok=True)
            st = {
                "method": m,
                "problem": a.problem or preset,
                "dir": d,
                "status": "SKIP",
                "why": f"estimate {fmt_t(w)} > --max-time {a.max_time:.0f} s (use --force)",
                "wall_s": 0,
            }
            json.dump(st, open(os.path.join(d, "status.json"), "w", encoding="utf-8"), indent=1)
            print(f"  SKIP         {m:22s} {st['problem']:8s}            {st['why']}", flush=True)
            sts.append(st)
        else:
            todo.append(m)
    print(
        f"running {len(todo)} method(s), {a.jobs} at a time, timeout {a.timeout:.0f} s each; logs in {ROOT}/<method>/stdout.log",  # noqa: E501
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        sts += list(ex.map(lambda m: run_subprocess(m, a), todo))
    p = overview()
    c = {}
    for s in sts:
        c[s["status"]] = c.get(s["status"], 0) + 1
    print("\n" + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print("summary:", os.path.join(ROOT, "SUMMARY.md"), "\noverview:", p)


def add_parser(sub):
    p = sub.add_parser(
        "demo",
        help="run single methods on a small default problem, one figure each",
        description=__doc__,
        formatter_class=__import__("argparse").RawDescriptionHelpFormatter,
    )
    p.add_argument("methods", nargs="?", help="method or comma list (see `hpcqc demo` without arguments)")
    p.add_argument("--all", action="store_true", help="every method in the demo table")
    p.add_argument("--family", type=int, choices=[0, 1, 2, 3, 4])
    p.add_argument("--problem", help="override the demo problem (a preset from `hpcqc list presets`)")
    p.add_argument("--set", nargs="*", help="method params k=v, e.g. --set pool=qubit eps=1e-4")
    p.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "gpu"],
        help="statevector device; for family 4 also the adapter's torch device",
    )
    p.add_argument("--seeds", help="comma list of method seeds, e.g. 0,1,2,3,4: one run each + a median/band figure")
    p.add_argument("--no-dla", action="store_true", help="skip the dim g panel (faster)")
    p.add_argument("--jobs", type=int, default=2, help="methods run at the same time (subprocess mode)")
    p.add_argument("--timeout", type=float, default=600, help="seconds per method (subprocess mode)")
    p.add_argument("--isolated", action="store_true", help="run a single method in a subprocess too")
    p.add_argument("--fresh", action="store_true", help="delete the method's old demo directory first")
    p.add_argument("--plot-only", action="store_true", help="rebuild figures + SUMMARY.md from existing JSON")
    p.add_argument(
        "--max-time",
        type=float,
        default=1800,
        help="do not start a method whose estimate (hpcqc estimate) is above this many seconds (default 30 min)",
    )
    p.add_argument("--force", action="store_true", help="run even if the estimate is above --max-time or the memory")
    p.add_argument("-v", action="count", default=1, help="-v one line per step (default), -vv tables, -vvv everything")
    p.set_defaults(f=lambda a: demo_main(a))
    return p
