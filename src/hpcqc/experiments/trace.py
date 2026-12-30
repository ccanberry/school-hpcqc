"""Verbose console trace for learning runs (plan 4.8).

-v    one line per step + final summary + ASCII sparkline
-vv   teaching mode: an introduction (the problem, the method's rule from its paper, the pool, how to read the
      lines) and after every step a plain-language explanation (hpcqc.experiments.teach), the top-10 candidates and
      the method-specific lines
-vvv  + raw records (optimiser, pruning, feedback), all candidate scores, top-8 basis states with probabilities
"""

from __future__ import annotations

import sys
import time

import numpy as np

SPARK = " .:-=+*#%@"


def sparkline(vals, width=60):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return ""
    if v.size > width:
        v = v[np.linspace(0, v.size - 1, width).astype(int)]
    lo, hi = v.min(), v.max()
    if hi - lo < 1e-15:
        return SPARK[-1] * len(v)
    # lower energy = taller bar
    lvl = ((hi - v) / (hi - lo) * (len(SPARK) - 1)).round().astype(int)
    return "".join(SPARK[i] for i in lvl)


def _fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


class Trace:
    def __init__(self, verbosity=1, tag="", file=None, stream=None):
        self.v = verbosity
        self.tag = tag
        self.f = open(file, "w", encoding="utf-8") if file else None
        self.flushed = 0.0
        self.stream = stream or sys.stdout
        self.E = []
        self.policy = None  # set by the runner; enables the teaching narration at -vv
        self.prev = None

    def out(self, line, level=1):
        if self.f is not None:
            self.f.write(line + "\n")
            if time.monotonic() - self.flushed > 1.0:  # not after every line: 3 ms each on a Windows disk under WSL
                self.f.flush()
                self.flushed = time.monotonic()
        if self.v >= level:
            print(line, file=self.stream, flush=True)

    def method_line(self, text, level=2):
        self.out(f"    · {text}", level)

    def step(self, rec, s, ctx, initial=False):
        self.E.append(rec["E"])
        m = rec["metrics"]
        q = []
        for k in ("r", "p_opt", "p1", "feas", "err", "leak"):
            if k in m:
                v = m[k]
                q.append(f"{k}={v:.3g}" if k in ("err", "leak") else f"{k}={v:.3f}")
        dla = rec.get("dla") or {}
        dl = ""
        if dla:
            dim = dla.get("dim")
            st = dla.get("status", "")
            dl = f"| dim g={dim if dim is not None else '>=' + str(dla.get('lower_bound'))} {st} {dla.get('seconds', 0):.2f}s"  # noqa: E501
            if dla.get("block_size") is not None:
                dl += f" | block {dla['block_size']}" + (f" alg {dla.get('dim_block')}" if dla.get("dim_block") else "")
            for k, v in dla.items():
                if k.startswith("dim_sector") and not k.endswith("status") and v is not None:
                    dl += f" | {k[4:]} {v}"
        rk = f" | rank {rec['metric_rank']}" if rec.get("metric_rank") is not None else ""
        if initial:
            self.out(f"[{self.tag}] start E={rec['E']:.6f} {' '.join(q)} {dl}{rk}")
            self.prev = rec
            return
        sel = rec.get("selection") or {}
        ch = "+".join(rec.get("chosen") or [])
        gtxt = ""
        top = sel.get("top") or []
        if top and sel.get("rule") != "random":
            gtxt = f" |g|={abs(top[0][2] if len(top[0]) > 2 else top[0][1]):.3g}"
            if len(top) > 1:
                gtxt += f" (2nd {top[1][0]} {abs(top[1][2] if len(top[1]) > 2 else top[1][1]):.3g})"
        self.out(
            f"[{self.tag}] k={rec['step']} +{ch}{gtxt} E={rec['E']:.6f} {' '.join(q)} "
            f"p={rec['n_params']} budget +{rec['budget_step']} (sel {rec['budget_sel']}) ={rec['budget']} "
            f"{dl}{rk}"
        )
        if self.v >= 2 and self.policy is not None:
            from hpcqc.experiments.teach import narrate

            for ln in narrate(rec, self.prev, self.policy):
                self.out(ln, 2)
        self.prev = rec
        if self.v >= 2 and top and sel.get("rule") != "random":
            self.out("    top candidates: " + ", ".join(f"{t[0]}:{t[1]:.3g}" for t in top[:10]), 2)
        if self.v >= 3 and rec.get("opt"):
            o = rec["opt"]
            self.out(
                f"    optimiser nit={o.get('nit')} nfev={o.get('nfev')} njev={o.get('njev')} units={o.get('units')}", 3
            )
        if self.v >= 3 and rec.get("prune"):
            self.out(f"    prune: {rec['prune']}", 3)
        if self.v >= 3 and rec.get("feedback"):
            fb = rec["feedback"]
            self.out("    feedback: " + ", ".join(f"{k}={_fmt(v, 5)}" for k, v in fb.items()), 3)
        if self.v >= 2 and rec.get("extra"):
            for k, v in rec["extra"].items():
                self.out(f"    {k}: {v}", 2)
        if self.v >= 3:
            if sel.get("all"):
                self.out("    all scores: " + ", ".join(f"{a}:{b:.3g}" for a, b in sel["all"]), 3)
            pr = ctx.problem
            prob = np.abs(s.psi) ** 2
            idx = np.argsort(prob)[::-1][:8]
            self.out("    top states: " + ", ".join(f"{pr.label(int(i))}:{prob[i]:.3f}" for i in idx), 3)

    def finish(self, s, ctx, reason):
        h = s.history
        last = h[-1] if h else {}
        if self.v >= 2:
            from hpcqc.experiments.teach import stop_reason

            self.out("", 2)
            self.out("    " + stop_reason(reason), 2)
        self.out(
            f"[{self.tag}] done: {reason}; steps={s.step} params={s.n_params} E={s.E:.6f} "
            f"budget={ctx.budget.used} (selection {ctx.budget.selection_units()}, "
            f"optimiser {ctx.budget.optimizer_units()})"
        )
        hit = next((r for r in h if r.get("reached")), None)
        if hit:
            self.out(f"[{self.tag}] target reached at step {hit['step']} with budget {hit['budget']}")
        dla = last.get("dla") or {}
        if dla:
            self.out(f"[{self.tag}] final dim g = {dla.get('dim')} ({dla.get('status')})")
        nz = ((ctx.logger.rec.get("final") or {}).get("noise") if ctx.logger is not None else None) or {}
        if nz.get("skipped"):
            self.out(f"[{self.tag}] with noise: not computed ({nz['skipped']})")
        elif nz:
            m = ", ".join(f"{k}={v:.4f}" for k, v in nz["metrics"].items() if k in ("r", "err", "p_opt", "p1"))
            ok = f", {100 * nz['valid']:.1f} % of the results are tours" if "valid" in nz else ""
            self.out(
                f"[{self.tag}] with noise (CNOT error {nz['p2']:g}, {nz['cnots']} CNOTs): "
                f"E={nz['metrics']['E']:.6f} {m}{ok}"
            )
            if (nz.get("compile_error") or 0) > 1e-6:
                self.out(
                    f"[{self.tag}] careful: the gate list is only close to the simulated circuit (overlap "
                    f"{1 - nz['compile_error']:.3f}; without any error E={nz['no_error']['E']:.6f})"
                )
        self.out(f"[{self.tag}] E: {sparkline(self.E)}")
        if self.f:
            self.f.close()
            self.f = None
