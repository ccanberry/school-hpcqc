"""hpcqc: run, explain and compare static and dynamic ansatz methods (QAOA, VQE, ADAPT families, ...).

Explore
  hpcqc list methods|problems|pools          what exists
  hpcqc explain METHOD [--all]               the method's rule (with its paper), parameters and defaults

Try a method (one problem, step trace on screen)
  hpcqc try METHOD[,METHOD...] [--problem PRESET] [--set k=v ...] [--problem-set k=v ...] [-v|-vv|-vvv]
      -v one line per step; -vv teaching mode: the method explained, then every step in plain words; -vvv raw detail

Experiments (YAML configs: docs/configs.md)
  hpcqc new NAME --methods a,b --problems p,q [--seeds 3]    write configs/NAME.yaml to start from
  hpcqc validate CONFIG                      check keys, methods, parameters, problems; list the runs
  hpcqc run CONFIG [--set dotted.key=value] [--jobs K] [--shard i/N] [--resume] [--dry-run]

Results (read from the run JSONs in results/<name>/)
  hpcqc results DIR... [--where k=v] [--sort COL]     one row per run
  hpcqc compare DIR... [--by method,pool]             medians over seeds per group
  hpcqc figures DIR...                                standard metric dashboards (PNG)
  hpcqc plot DIR... --x budget --y r                  one metric against another, per group
  hpcqc export DIR... [--runs]                        CSV (per step, or per run)

In the browser
  hpcqc gui [--port 8765] [--open]           configure, run and watch experiments live (charts, teaching text,
                                             CPU / GPU load), compare results

Tools and studies
  hpcqc demo [METHOD|--all]                  every method on its small default problem, with a health verdict
  hpcqc estimate METHOD --problem PRESET     time / memory before running
  hpcqc dla | dla-scaling | probe p1..p4 | report d1|feasibility     DLA tools and the feasibility probes
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys

from hpcqc import paths


def _threads():
    n = os.environ.get("HPCQC_THREADS", "1")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, n)


def _short(path):
    """Relative path when it is under the current directory, else absolute."""
    rel = os.path.relpath(path)
    return path if rel.startswith("..") else rel


# ------------------------------------------------------------------ explore


def cmd_list(a):
    from hpcqc.methods.registry import FAMILY_NAMES, by_family

    if a.what == "methods":
        for fam, specs in sorted(by_family().items()):
            print(f"\nfamily {fam}: {FAMILY_NAMES.get(fam, '')}")
            for s in sorted(specs, key=lambda s: s.name):
                tag = "  [variant]" if s.is_variant else ""
                print(f"  {s.name:24s} {s.doc}{tag}")
        print("\n`hpcqc explain METHOD` for the rule, paper and parameters of one method")
    elif a.what in ("problems", "presets"):
        from hpcqc.problems.presets import PRESETS

        for k, v in PRESETS.items():
            print(f"  {k:12s} " + ", ".join(f"{kk}={vv}" for kk, vv in v.items() if kk != "name_override"))
        print("\nuse as {preset: NAME} in a config, or --problem NAME; override fields with --problem-set k=v")
    elif a.what == "pools":
        from hpcqc.problems.pools import POOL_DOC

        for k, v in POOL_DOC.items():
            print(f"  {k:16s} {v}")


def cmd_explain(a):
    from hpcqc.methods.explain import explain

    print(explain(a.method, all_params=a.all))


# ------------------------------------------------------------------ try


def cmd_try(a):
    from hpcqc.experiments.config import expand, load_config, parse_kv
    from hpcqc.experiments.runner import run_one
    from hpcqc.methods.registry import get

    v = a.v or 1
    params, pset = parse_kv(a.set), parse_kv(a.problem_set)
    methods, problems = [], []
    for m in a.methods.split(","):
        name, _, pool = m.partition(":")
        spec = get(name)
        p = dict(params)
        if a.problem is None and spec.demo:  # the method's own demo problem and settings
            p = {**spec.demo[1], **p}
        if pool:
            p["pool"] = pool
        if a.seed is not None:
            p["seed"] = a.seed
        prob = a.problem or (spec.demo[0] if spec.demo else None)
        if prob is None:
            raise SystemExit(f"{name}: no default problem; give --problem")
        methods.append({"name": name, "params": p, "label": m.replace(":", "-")})
        problems.append(prob)
    blocks = [{"problems": [{"preset": pr, **pset}], "methods": [m]} for pr, m in zip(problems, methods)]
    name = a.name or ("try_" + "_".join(m["label"] for m in methods)[:60] + (f"_{a.problem}" if a.problem else ""))
    cfg = load_config(
        {
            "name": name,
            "seeds_policy": None,
            "blocks": blocks,
            "optimizers": [{"name": a.optimizer}],
            "backend": {"engine": "numpy", "device": a.device},
            "diagnostics": {
                "dla": {
                    "enabled": not a.no_dla,
                    "time_cap_s": a.dla_cap,
                    "worker": not a.dla_inline,
                    "wait_at_end_s": a.dla_wait,
                },
                "metric_rank": not a.no_rank,
            },
            "budget": {"B": a.budget},
            "trace": {"verbosity": v, "file": True},
            "output": {"dir": a.out or "results/try/{name}"},
        }
    )
    runs, skipped = expand(cfg)
    for s in skipped:
        print(f"skip {s[1]} on {s[0]}: {s[2]}")
    out_dir = paths.resolve(cfg["output"]["dir"].format(name=cfg["name"]))
    from hpcqc.experiments.estimate import guard

    for r in runs:  # stop before starting something that will not finish
        guard(r["method"]["name"], r["problem"], r["method"]["params"], not a.no_dla, a.max_time, a.force, a.dla_cap)
    for r in runs:
        run_one(r, cfg, verbosity=v, out_dir=out_dir)
        print()
    from hpcqc.analysis.results import load, results_table

    print(results_table(load([out_dir])))
    print(f"\nresults: {out_dir}  (hpcqc results / compare / figures {_short(out_dir)})")
    if not a.no_plot:
        from hpcqc.analysis.figures import make_figures

        for p in make_figures([out_dir], out_dir=out_dir):
            print("figure:", p)


# ------------------------------------------------------------------ experiments

TEMPLATE = """\
# {name}: {description}
# Run:      hpcqc validate configs/{name}.yaml && hpcqc run configs/{name}.yaml --jobs 4
# Results:  hpcqc compare results/{name}      (and: results, figures, plot, export)
# Keys:     docs/configs.md; method parameters: hpcqc explain METHOD; problems: hpcqc list problems
name: {name}
description: "{description}"
seeds_policy: {seeds_policy}            # learn (9000+) | calib (1090-1099) | test (>= 2000) | null
problems:                         # list-valued fields expand, e.g. {{type: maxcut, n: [6, 8], seed: [9000, 9001]}}
{problems}
methods:                          # params: any method parameter (lists expand); seeds: repeat with method seeds
{methods}
optimizers:
  - {{name: bfgs, gtol: 1.0e-5, maxiter: 500}}
budget: {{B: null}}                 # measurement budget per run (null = log only)
diagnostics:
  dla: {{enabled: true, time_cap_s: 30, worker: true, wait_at_end_s: 60}}
  metric_rank: true
trace: {{verbosity: 1, file: true}}
output: {{dir: "results/{{name}}", plots: true}}
"""


def cmd_new(a):
    from hpcqc.methods.registry import get
    from hpcqc.problems.base import resolve_spec

    for m in a.methods.split(","):
        get(m)  # fail early on unknown names
    for p in a.problems.split(","):
        resolve_spec({"preset": p})
    seeds = list(range(a.seeds)) if a.seeds > 1 else None
    meth = "\n".join(f"  - {{name: {m}" + (f", seeds: {seeds}" if seeds else "") + "}" for m in a.methods.split(","))
    prob = "\n".join(f"  - {{preset: {p}}}" for p in a.problems.split(","))
    out = a.out or paths.configs(f"{a.name}.yaml")
    if os.path.exists(out) and not a.force:
        raise SystemExit(f"{out} exists (use --force to overwrite)")
    with open(out, "w", encoding="utf-8") as f:
        f.write(
            TEMPLATE.format(
                name=a.name,
                description=a.description or "TODO: what this experiment tests",
                seeds_policy="learn",
                problems=prob,
                methods=meth,
            )
        )
    rel = _short(out)
    print(f"wrote {out}\nnext: edit it, then  hpcqc validate {rel}  and  hpcqc run {rel}")


def cmd_validate(a):
    from collections import Counter

    from hpcqc.experiments.config import ConfigError, expand, load_config, output_dir, parse_kv

    try:
        cfg = load_config(a.config, parse_kv(a.set))
        runs, skipped = expand(cfg)
    except (ConfigError, KeyError, TypeError, ValueError) as e:
        print(f"INVALID: {e}")
        sys.exit(1)
    print(f"valid: {cfg['name']} -> {len(runs)} runs, {len(skipped)} skipped as incompatible; output {output_dir(cfg)}")
    c = Counter(
        (r["method"]["label"] or r["method"]["name"], r["problem"].get("preset", r["problem"].get("type")))
        for r in runs
    )
    for (m, p), n in sorted(c.items()):
        print(f"   {n:4d} x  {m:28s} on {p}")
    for s in skipped[:20]:
        print(f"   skip {s[1]} on {s[0]}: {s[2]}")
    print(f"next: hpcqc run {a.config} --dry-run   (time estimates)   |   hpcqc run {a.config} --jobs 4")


def cmd_run(a):
    from hpcqc.experiments.config import ConfigError, parse_kv
    from hpcqc.experiments.runner import run_config

    try:
        runs, err = run_config(
            a.config,
            a.shard,
            a.resume,
            a.jobs or (1 if a.v else None),  # -v prints the live trace, which needs one run at a time
            a.dry_run,
            a.v,
            max_time=a.max_time,
            force=a.force,
            overrides=parse_kv(a.set),
            only=a.only,
        )
    except ConfigError as e:
        print(e)
        sys.exit(1)
    if err and not a.dry_run:
        print(f"{len(err)} runs failed (tracebacks in errors.log next to the results)")
        sys.exit(1)


# ------------------------------------------------------------------ studies


def cmd_dla(a):
    from hpcqc.experiments.dla_study import dla_main

    dla_main(a)


def cmd_dla_scaling(a):
    from hpcqc.experiments.dla_study import scaling_main

    scaling_main(a)


def cmd_probe(a):
    from hpcqc.experiments.probes import probe_main

    probe_main(a)


def cmd_import_method(a):
    from hpcqc.methods import plugins

    try:
        with open(a.file, encoding="utf-8") as f:
            r = plugins.install(os.path.basename(a.file), f.read(), a.replace)
    except (OSError, plugins.PluginError) as e:
        raise SystemExit(f"not imported: {e}") from None
    if "exists" in r:
        raise SystemExit(f"{r['exists']} exists already in plugins/methods/ (--replace: use the new file)")
    print(f"imported: {', '.join(r['methods'])}   ({r['file']})")


def cmd_gui(a):
    if a.experiments:  # before the server is loaded; the runs it starts get it from the environment
        d = os.path.abspath(a.experiments)
        if not os.path.isdir(d):
            raise SystemExit(f"no such folder: {d}")
        paths.attach(experiments=d)
    if a.no_plugins:
        paths.attach(plugins=os.devnull)
    from hpcqc.gui.server import serve

    serve(a.host, a.port, a.open)


def cmd_report(a):
    from hpcqc.experiments.report import report_main

    report_main(a)


# ------------------------------------------------------------------ parser


def build_parser():
    ap = argparse.ArgumentParser(
        prog="hpcqc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    p = sub.add_parser("list", help="methods, problems (presets) or pools")
    p.add_argument("what", choices=["methods", "problems", "pools", "presets"])
    p.set_defaults(f=cmd_list)

    p = sub.add_parser("explain", help="a method's rule, paper, parameters and defaults")
    p.add_argument("method")
    p.add_argument("--all", action="store_true", help="show the parameters of rules this method does not use too")
    p.set_defaults(f=cmd_explain)

    for name in ("try", "learn"):
        p = sub.add_parser(
            name,
            help="run method(s) on one problem with a step trace (-vv explains every step)"
            if name == "try"
            else "alias of try",
        )
        p.add_argument("methods", nargs="?", help="comma list; method:pool selects a pool")
        p.add_argument("--methods", dest="methods_opt", help=argparse.SUPPRESS)  # old `learn --methods`
        p.add_argument("--problem", help="preset (default: each method's demo problem)")
        p.add_argument("--set", nargs="*", help="method parameters k=v (see hpcqc explain METHOD)")
        p.add_argument("--problem-set", nargs="*", help="problem parameters k=v, e.g. n=8 seed=9001")
        p.add_argument("-v", action="count", default=0, help="-v steps, -vv teaching mode, -vvv raw detail")
        p.add_argument("--seed", type=int)
        p.add_argument("--optimizer", default="bfgs")
        p.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"])
        p.add_argument("--budget", type=float, help="measurement budget B (stop when used up)")
        p.add_argument("--no-dla", action="store_true", help="skip the Lie-algebra dimension (faster)")
        p.add_argument("--no-rank", action="store_true", help="skip the metric rank")
        p.add_argument("--no-plot", action="store_true")
        p.add_argument("--dla-cap", type=float, default=30, help="seconds per DLA request")
        p.add_argument("--dla-inline", action="store_true", help="compute the DLA in-process (blocks up to --dla-cap)")
        p.add_argument("--dla-wait", type=float, default=60, help="seconds to wait for late DLA answers at the end")
        p.add_argument("--name")
        p.add_argument("--out")
        p.add_argument("--max-time", type=float, default=1800, help="refuse runs estimated above this (s)")
        p.add_argument("--force", action="store_true")
        p.set_defaults(f=cmd_try)

    p = sub.add_parser("new", help="write a config to start an experiment from")
    p.add_argument("name")
    p.add_argument("--methods", required=True)
    p.add_argument("--problems", required=True)
    p.add_argument("--seeds", type=int, default=1, help="method seeds per (method, problem)")
    p.add_argument("--description")
    p.add_argument("--out")
    p.add_argument("--force", action="store_true")
    p.set_defaults(f=cmd_new)

    p = sub.add_parser("validate", help="check a config and list its runs")
    p.add_argument("config")
    p.add_argument("--set", nargs="*", help="dotted overrides, e.g. diagnostics.dla.enabled=false")
    p.set_defaults(f=cmd_validate)

    p = sub.add_parser("run", help="run a config (one JSON per run in results/<name>/)")
    p.add_argument("config")
    p.add_argument("--set", nargs="*", help="dotted overrides, e.g. budget.B=5000 trace.verbosity=2")
    p.add_argument("--shard", help="i/N: run every N-th run starting at i (split over machines)")
    p.add_argument("--resume", action="store_true", help="skip runs whose JSON exists")
    p.add_argument("--only", nargs="+", metavar="RUN_ID", help="just these runs of the config")
    p.add_argument("--jobs", type=int, help="runs at a time (default 20, at most the cores; 1 with -v). GPU runs go "
                   "one at a time unless backend.sequential is false")  # fmt: skip
    p.add_argument("--dry-run", action="store_true", help="list the runs with their time estimates")
    p.add_argument("--max-time", type=float, default=3600, help="skip runs estimated above this (s) unless --force")
    p.add_argument("--force", action="store_true")
    p.add_argument("-v", action="count", default=0)
    p.set_defaults(f=cmd_run)

    from hpcqc.analysis.export import add_parser as _export
    from hpcqc.analysis.figures import add_parser as _figures
    from hpcqc.analysis.plot import add_parser as _plot
    from hpcqc.analysis.results import add_parsers as _results
    from hpcqc.experiments.add_dla import add_parser as _add_dla
    from hpcqc.experiments.demo import add_parser as _demo
    from hpcqc.experiments.estimate import add_parser as _estimate
    from hpcqc.experiments.replay import add_parser as _replay

    _results(sub)
    _figures(sub)
    _plot(sub)
    _export(sub)
    _demo(sub)
    _add_dla(sub)
    _estimate(sub)
    _replay(sub)
    for f in sorted((paths.PLUGINS / "commands").glob("*.py")):
        importlib.import_module(f"hpcqc.experiments.{f.stem}").add_parser(sub)

    p = sub.add_parser("dla", help="dim of the Lie algebra of a generator set")
    p.add_argument("--preset", required=True)
    p.add_argument("--set", nargs="*")
    p.add_argument("--generators", default="qaoa")
    p.add_argument("--spaces", default="auto")
    p.add_argument("--backend", default="auto", help="auto | gfp | pauli | sentence | gpu (rung R8, CuPy)")
    p.add_argument("--draws", default="0")
    p.add_argument("--time-cap", type=float, default=600)
    p.add_argument("--incremental", action="store_true", help="print dim after each generator")
    p.set_defaults(f=cmd_dla)

    p = sub.add_parser("dla-scaling", help="DLA cost against problem size (probe P2 cases)")
    p.add_argument("--family", required=True)
    p.add_argument("--sizes", default="4,5")
    p.add_argument("--sets", default="all")
    p.add_argument("--rungs", default="all", help="all (R1..RS) or a list, e.g. R6,RS,R8 (R8: GPU, opt-in)")
    p.add_argument("--time-cap", type=float, default=3600)
    p.add_argument("--mem-cap", type=float, default=12)
    p.add_argument("--out", default=paths.results("dla_scaling"))
    p.set_defaults(f=cmd_dla_scaling)

    p = sub.add_parser("probe", help="feasibility probes P1-P4 (experiments/probe_configs/)")
    p.add_argument("which", choices=["p1", "p2", "p3", "p4"])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default=None, help="report directory (default reports/generated/)")
    p.add_argument("--summarize-only", action="store_true", help="only reduce existing run JSONs / CSVs")
    p.add_argument("--families", default=None, help="P2 only: comma list of families")
    p.add_argument("--time-cap", type=float, default=None, help="P2 only: seconds per case (default 3600)")
    p.add_argument("--mem-cap", type=float, default=None, help="P2 only: GB per case (default 10)")
    p.set_defaults(f=cmd_probe)

    p = sub.add_parser("import-method", help="check a file with a method of your own and keep it in plugins/methods/")
    p.add_argument("file")
    p.add_argument("--replace", action="store_true", help="replace a plugin of this name (the old one stays as .bak)")
    p.set_defaults(f=cmd_import_method)
    p = sub.add_parser("gui", help="web page: configure, run and watch experiments live; compare results")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--host", default="127.0.0.1", help="interface to listen on (default: this machine only)")
    p.add_argument("--open", action="store_true", help="open the page in the default browser")
    p.add_argument("--experiments", metavar="DIR", help="folder with the prepared experiments (default: experiments/)")
    p.add_argument("--no-plugins", action="store_true", help="without the methods in plugins/")
    p.set_defaults(f=cmd_gui)
    p = sub.add_parser("report", help="D1 benchmark / feasibility report (reports/generated/)")
    p.add_argument("which", choices=["d1", "feasibility"])
    p.add_argument("--quick", action="store_true")
    p.set_defaults(f=cmd_report)
    return ap


def _utf8_console():
    """Windows consoles default to cp1252, which cannot print the trace's symbols (≈, ⟨H⟩, |g|, ...): write UTF-8
    and replace what the terminal cannot show instead of crashing. No effect where stdout already is UTF-8."""
    import sys

    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (ValueError, OSError):
                pass


def main(argv=None):
    _utf8_console()
    _threads()
    a = build_parser().parse_args(argv)
    if a.cmd in ("try", "learn"):
        a.methods = a.methods or a.methods_opt
        if not a.methods:
            raise SystemExit("give the method(s): hpcqc try METHOD[,METHOD]")
    try:
        a.f(a)
    except KeyError as e:  # unknown method / preset / pool: show the message, not a traceback
        if os.environ.get("HPCQC_DEBUG"):
            raise
        raise SystemExit(f"error: {e.args[0] if e.args else e}") from None


if __name__ == "__main__":
    main()
