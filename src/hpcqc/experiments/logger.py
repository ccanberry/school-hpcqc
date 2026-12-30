"""RunLogger: one JSON per run (spec 11 + plan 4.8). Figures and reports are built from these files only."""

from __future__ import annotations

import functools
import json
import os
import platform
import time

import numpy as np

SCHEMA_VERSION = 1


def _clean(o):
    if isinstance(o, dict):
        if hasattr(o, "refresh"):
            o = o.refresh()
        return {str(k): _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, complex):
        return [o.real, o.imag]
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return str(o)
    return o


@functools.lru_cache(maxsize=1)
def code_state() -> dict:
    """The exact program: git commit, and a fingerprint of src/ (also right while changes are not committed yet)."""
    import hashlib
    import subprocess
    from pathlib import Path

    from hpcqc import paths

    src, h = Path(__file__).resolve().parents[1], hashlib.sha1()
    for f in sorted(src.rglob("*.py")):
        h.update(f.relative_to(src).as_posix().encode() + b"\0" + f.read_bytes())
    out = {"source": h.hexdigest()[:12]}
    if own := paths.plugin_files():
        o = hashlib.sha1()
        for f in own:
            o.update(f.name.encode() + b"\0" + f.read_bytes())
        out["plugins"] = o.hexdigest()[:12]
    try:
        cmd = ["git", "rev-parse", "--short=12", "HEAD"]
        g = subprocess.run(cmd, cwd=src, capture_output=True, text=True, timeout=5)
        if g.returncode == 0:
            out["commit"] = g.stdout.strip()
    except (OSError, subprocess.SubprocessError):  # no git (installed copy): the fingerprint is enough
        pass
    return out


def versions():
    out = {"python": platform.python_version(), "machine": platform.node()}
    from importlib import metadata

    for mod in (
        "numpy",
        "scipy",
        "pennylane",
    ):  # package metadata: importing pennylane only for its version costs 10-35 s
        try:
            out[mod] = metadata.version(mod)
        except Exception:
            pass
    try:
        import hpcqc

        out["hpcqc"] = hpcqc.__version__
    except Exception:
        pass
    return {**out, **code_state()}


class RunLogger:
    def __init__(self, path: str | None, run_id: str, header: dict, partial: bool = False):
        self.path = path
        self.partial = partial  # rewrite <path>.partial after every step (survives a hard kill)
        self.events = None  # optional hpcqc.experiments.live.EventStream (set by the runner)
        self.rec = {
            "schema": SCHEMA_VERSION,
            "run_id": run_id,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **header,
            "versions": versions(),
            "steps": [],
        }
        self.t0 = time.time()

    def step(self, rec: dict, psi=None):
        """psi (optional): the current state, used only for the live problem view (never stored in the JSON)."""
        self.rec["steps"].append(rec)
        if self.partial and self.path:
            self.write(self.path + ".partial")
        if self.events is not None:
            self.events.step(rec, psi=psi)

    def finish(self, s, ctx, reason):
        from hpcqc.core.ir import circuit_json

        pr = ctx.problem
        m = pr.metrics(s.psi)
        steps = self.rec["steps"]
        hit = next((r for r in steps if r.get("reached")), None)
        self.rec["final"] = {
            "E": m["E"],
            "metrics": m,
            "steps": s.step,
            "n_params": s.n_params,
            "n_layers": len(s.layers),
            "budget": ctx.budget.snapshot(),
            "stop_reason": reason,
            "wall_s": round(time.time() - self.t0, 3),
            "reached": pr.reached(m),
            "first_hit": None if hit is None else {"step": hit["step"], "budget": hit["budget"]},
            "dla_final": steps[-1].get("dla") if steps else None,
        }
        gv = (getattr(ctx, "diag", None) or {}).get("gradvar_final") or {}
        if gv.get("enabled") and s.n_params:  # opt-in: barren-plateau check of the circuit the method grew
            from hpcqc.core import progress
            from hpcqc.diagnostics.gradvar import during_growth

            progress.phase("gradient variance of the final circuit", S=gv.get("S", 200))
            t = time.time()
            self.rec["final"]["gradvar"] = {**during_growth(pr, s, S=int(gv.get("S", 200)), seed=0),
                                            "n_params": s.n_params, "seconds": round(time.time() - t, 2)}
        if (getattr(ctx, "diag", None) or {}).get("noise"):  # opt-in: the final circuit with gate errors
            from hpcqc.core import progress

            progress.phase("running the final circuit with noise")
            last = steps[-1].get("noise") if steps else None
            self.rec["final"]["noise"] = last or ctx.diag["noise"](s)
        self.rec["circuit"] = circuit_json(s.ops(), s.params)
        self.rec["layers"] = [{"name": L.name, "kind": L.kind, "n_params": len(L.params)} for L in s.layers]
        self.rec["dla_generator_rule"] = getattr(ctx.tracker, "rule", None) if ctx.tracker else None
        if getattr(ctx, "monitor", None) is not None:
            self.rec["monitor"] = ctx.monitor.stop()
        self.write()
        if self.partial and self.path and os.path.exists(self.path + ".partial"):
            os.remove(self.path + ".partial")
        if self.events is not None:
            self.events.end(self.rec["final"], self.rec["steps"])

    def write(self, path=None):
        path = path or self.path
        if not path:
            return
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(json.dumps(_clean(self.rec), indent=1))  # in one piece: many small writes are slow on /mnt/c
        os.replace(tmp, path)

    def as_dict(self):
        return _clean(self.rec)
