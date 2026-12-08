"""hpcqc command line.

  hpcqc run CFG [--shard i/N] [--resume] [--jobs K] [--dry-run] [-v]
  hpcqc learn --problem PRESET --methods a,b,c [-v|-vv|-vvv] [--no-dla] [--set k=v ...] [--seed S]
  hpcqc dla --preset NAME [--set ...] [--generators qaoa|pool:NAME|cost+pool:NAME] [--spaces ...] [--draws 0,1]
  hpcqc probe p1|p2|p3|p4 [--jobs K] [--quick] [--summarize-only]
  hpcqc report d1|feasibility
  hpcqc dla-scaling --family tsp|ring|path|maxcut|molecule --sizes 4,5,6 [--sets ...] [--time-cap 3600]
  hpcqc list methods|problems|pools|presets
  hpcqc demo [METHOD[,METHOD]] [--family F | --all] [--problem PRESET] [--jobs K] [--plot-only]
  hpcqc estimate METHOD --problem PRESET | --type T --size N [--dla]   |   --table   |   --config CFG
  hpcqc figures DIR|CSV [...] [--out DIR] [--where k=v] [--group method,pool]   (standard metric dashboards)
  hpcqc export DIR [DIR ...] [--out file.csv] [--runs]
  hpcqc plot DIR|CSV [...] [--x step|budget|wall_s] [--y r|err|dla_dim|...] [--group method,pool] [--where k=v]
"""
from __future__ import annotations

import argparse
import os
import sys


def _threads():
    n = os.environ.get("HPCQC_THREADS", "1")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, n)


def _kv(items):
    import yaml
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def cmd_list(a):
    from hpcqc.policy import REGISTRY, load_methods
    load_methods()
    if a.what == "methods":
        print(f"{'method':22s} fam  applies to                      reference              code")
        for k, s in sorted(REGISTRY.items(), key=lambda kv: (kv[1].family, kv[0])):
            print(f"{k:22s} {s.family:>3}  {','.join(sorted(s.applies_to)):30s}  {s.reference:22s} {s.code_source}")
            print(f"{'':27s}{s.doc}")
    elif a.what in ("problems", "presets"):
        from hpcqc.problems.presets import PRESETS
        for k, v in PRESETS.items():
            print(f"{k:12s} {v}")
    elif a.what == "pools":
        from hpcqc.pools import POOL_DOC
        for k, v in POOL_DOC.items():
            print(f"{k:16s} {v}")


def cmd_learn(a):
    from hpcqc.runner import load_config, expand, run_one
    methods = []
    params = _kv(a.set)
    for m in a.methods.split(","):
        name, _, pool = m.partition(":")
        p = dict(params)
        if pool:
            p["pool"] = pool
        if a.seed is not None:
            p["seed"] = a.seed
        methods.append({"name": name, "params": p, "label": m.replace(":", "-")})
    probs = [{"preset": p} for p in a.problem.split(",")]
    cfg = load_config({"name": a.name or f"learn_{'_'.join(x['preset'] for x in probs)}", "seeds_policy": None,
                       "problems": probs, "methods": methods,
                       "optimizers": [{"name": a.optimizer}], "backend": {"engine": "numpy", "device": a.device},
                       "diagnostics": {"dla": {"enabled": not a.no_dla, "time_cap_s": a.dla_cap,
                                               "worker": not a.dla_inline, "wait_at_end_s": a.dla_wait}, "metric_rank": not a.no_rank},
                       "budget": {"B": a.budget}, "trace": {"verbosity": a.v or 1, "file": True},
                       "output": {"dir": a.out or "results/{name}"}})
    runs, skipped = expand(cfg)
    for s in skipped:
        print(f"skip {s[1]} on {s[0]}: {s[2]}")
    out_dir = cfg["output"]["dir"].format(name=cfg["name"])
    from hpcqc.estimate import guard
    for r in runs:                                     # stop before starting something that will not finish
        guard(r["method"]["name"], r["problem"], r["method"]["params"], not a.no_dla, a.max_time, a.force, a.dla_cap)
    for r in runs:
        run_one(r, cfg, verbosity=a.v or 1, out_dir=out_dir)
        print()
    if not a.no_plot:
        from hpcqc.figures import make_figures
        for p in make_figures([out_dir], out_dir=out_dir):
            print("figure:", p)


def cmd_run(a):
    from hpcqc.runner import run_config
    runs, err = run_config(a.config, a.shard, a.resume, a.jobs, a.dry_run, a.v, max_time=a.max_time, force=a.force)
    if err and not a.dry_run:
        print(f"{len(err)} runs failed")
        sys.exit(1)


def cmd_dla(a):
    from hpcqc.diagnostics.dla_cli import dla_main
    dla_main(a)


def cmd_dla_scaling(a):
    from hpcqc.diagnostics.dla_cli import scaling_main
    scaling_main(a)


def cmd_probe(a):
    from hpcqc.probe import probe_main
    probe_main(a)


def cmd_report(a):
    from hpcqc.report import report_main
    report_main(a)


def main(argv=None):
    _threads()
    ap = argparse.ArgumentParser(prog="hpcqc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("what", choices=["methods", "problems", "pools", "presets"])
    p.set_defaults(f=cmd_list)
    p = sub.add_parser("learn")
    p.add_argument("--problem", required=True)
    p.add_argument("--methods", required=True, help="comma list; method:pool selects a pool")
    p.add_argument("-v", action="count", default=1)
    p.add_argument("--no-dla", action="store_true")
    p.add_argument("--no-rank", action="store_true")
    p.add_argument("--no-plot", action="store_true")
    p.add_argument("--dla-cap", type=float, default=30)
    p.add_argument("--dla-inline", action="store_true", help="compute the DLA in-process (blocks up to --dla-cap)")
    p.add_argument("--dla-wait", type=float, default=60, help="seconds to wait for late DLA answers at the end")
    p.add_argument("--seed", type=int)
    p.add_argument("--optimizer", default="bfgs")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "gpu"], help="statevector engine device")
    p.add_argument("--budget", type=float)
    p.add_argument("--set", nargs="*", help="method params k=v")
    p.add_argument("--name")
    p.add_argument("--out")
    p.add_argument("--max-time", type=float, default=1800, help="refuse runs estimated above this (s); see hpcqc estimate")
    p.add_argument("--force", action="store_true")
    p.set_defaults(f=cmd_learn)
    from hpcqc.demo import add_parser as _demo_parser
    from hpcqc.export import add_parser as _export_parser
    from hpcqc.combine import add_parser as _plot_parser
    from hpcqc.estimate import add_parser as _estimate_parser
    from hpcqc.figures import add_parser as _figures_parser
    _demo_parser(sub)
    _figures_parser(sub)
    _estimate_parser(sub)
    _export_parser(sub)
    _plot_parser(sub)
    p = sub.add_parser("run")
    p.add_argument("config")
    p.add_argument("--shard")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--dry-run", action="store_true", help="list the runs with their time estimates")
    p.add_argument("--max-time", type=float, default=3600, help="skip runs estimated above this (s) unless --force")
    p.add_argument("--force", action="store_true")
    p.add_argument("-v", action="count", default=0)
    p.set_defaults(f=cmd_run)
    p = sub.add_parser("dla")
    p.add_argument("--preset", required=True)
    p.add_argument("--set", nargs="*")
    p.add_argument("--generators", default="qaoa")
    p.add_argument("--spaces", default="auto")
    p.add_argument("--backend", default="auto")
    p.add_argument("--draws", default="0")
    p.add_argument("--time-cap", type=float, default=600)
    p.add_argument("--incremental", action="store_true", help="print dim after each generator")
    p.set_defaults(f=cmd_dla)
    p = sub.add_parser("dla-scaling")
    p.add_argument("--family", required=True)
    p.add_argument("--sizes", default="4,5")
    p.add_argument("--sets", default="all")
    p.add_argument("--rungs", default="all")
    p.add_argument("--time-cap", type=float, default=3600)
    p.add_argument("--mem-cap", type=float, default=12)
    p.add_argument("--out", default="results/dla_scaling")
    p.set_defaults(f=cmd_dla_scaling)
    p = sub.add_parser("probe")
    p.add_argument("which", choices=["p1", "p2", "p3", "p4"])
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default=None, help="report directory (default reports/)")
    p.add_argument("--summarize-only", action="store_true", help="only reduce existing run JSONs / CSVs")
    p.add_argument("--families", default=None, help="P2 only: comma list of families")
    p.add_argument("--time-cap", type=float, default=None, help="P2 only: seconds per case (default 3600)")
    p.add_argument("--mem-cap", type=float, default=None, help="P2 only: GB per case (default 10)")
    p.set_defaults(f=cmd_probe)
    p = sub.add_parser("report")
    p.add_argument("which", choices=["d1", "feasibility"])
    p.add_argument("--quick", action="store_true")
    p.set_defaults(f=cmd_report)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
