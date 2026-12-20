"""Light versions of finished runs for the Live view.

A result folder can hold 1 200 runs and 200 MB of events (candidate scores, narration, pictures, 2 000-step feedback
curves). The overview (run list, charts) needs a few numbers per step, so a finished run is sent "slim": the chart
fields of at most MAX_STEPS steps. The page asks for the full events of one run when it is selected
(`/api/live_run`). Slim runs are kept in memory and on disk (hpcqc.analysis.cache), keyed by the time and size of the
run's file. Runs still being written are never slimmed.
"""

from __future__ import annotations

import json
import math
import os
import threading

from hpcqc.analysis import cache
from hpcqc.experiments.live import events_from_json, read_events

VERSION = 5  # bump when slim() changes
MAX_STEPS = 150  # points per line in the overview charts (the selected run is loaded in full)
_STEP = ("step", "E", "budget", "cnots", "metric_rank", "n_params", "n_layers", "reached", "wall_s", "budget_step",
         "budget_sel")  # fmt: skip
_LOCK = threading.Lock()
_MEM: dict[str, dict] = {}  # folder -> {file name: (mtime_ns, size, sig, slim events or None)}


def _num(v):
    """NaN / inf are not JSON."""
    return None if isinstance(v, float) and not math.isfinite(v) else v


def gshare(rec: dict) -> float | None:
    """How much of the largest possible slope the best operator still sees, in [0, 1] (FINDINGS 3.12): the logged
    max_j s_j with the relative stop rule, else max|g| / (2 dH), which assumes operators of norm 1 and so can only
    overstate it. None for steps without a gradient ranking (static methods, feedback, random growth)."""
    sel = rec.get("selection") or {}
    if sel.get("max_rel") is not None:
        return _num(float(sel["max_rel"]))
    g, dh = sel.get("max_grad"), sel.get("dH")
    if g is None or not dh:
        return None
    return _num(min(1.0, abs(float(g)) / (2.0 * float(dh))))


def slim(events: list[dict]) -> list[dict] | None:
    """Slim events of a finished run; None if it is not finished (no end event)."""
    if not any(e.get("type") == "end" for e in events):
        return None
    start = next((e for e in events if e.get("type") == "start"), {})
    end = next(e for e in reversed(events) if e.get("type") == "end")
    recs = [e["rec"] for e in events if e.get("type") == "step"]
    for i, d in enumerate(end.get("dla") or []):  # late DLA answers, as the page applies them
        if d and i < len(recs):
            recs[i] = {**recs[i], "dla": d}
    for e in events:  # dim(DLA) computed after the run (hpcqc add-dla)
        if e.get("type") == "dla":
            late = dict(zip(e["steps"], e["dla"]))
            recs = [{**r, "dla": late[r["step"]]} if late.get(r.get("step")) else r for r in recs]
    keep = range(len(recs))
    if len(recs) > MAX_STEPS:
        hit = next((i for i, r in enumerate(recs) if r.get("reached")), None)
        keep = sorted({round(i * (len(recs) - 1) / (MAX_STEPS - 1)) for i in range(MAX_STEPS)} | ({hit} - {None}))
    head = start.get("header") or {}
    pr, m = head.get("problem") or {}, head.get("method") or {}
    out = [{"type": "start", "t": start.get("t"), "run_id": start.get("run_id"),
            "replayed": start.get("replayed", False),
            "header": {"run_id": head.get("run_id"),
                       "problem": {k: pr.get(k) for k in ("name", "kind", "E0", "n", "d")},
                       "method": {"name": m.get("name"), "params": {"pool": (m.get("params") or {}).get("pool")}},
                       "backend": {"device_used": (head.get("backend") or {}).get("device_used")}}}]  # fmt: skip
    for i in keep:
        r = recs[i]
        s = {k: _num(r[k]) for k in _STEP if r.get(k) is not None}
        s["metrics"] = {k: _num(v) for k, v in (r.get("metrics") or {}).items() if not isinstance(v, (list, dict))}
        if r.get("dH") is not None:
            s["dH"] = _num(r["dH"])
        g = gshare(r)
        if g is not None:
            s["gs"] = g
        o = r.get("opt") or {}
        if o:  # the optimizer graph: iterations and how it ended
            s["opt"] = {k: o[k] for k in ("nit", "nfev", "message", "method", "steps") if o.get(k) is not None}
        d = r.get("dla") or {}
        if d:
            s["dla"] = {k: d[k] for k in ("dim", "lower_bound", "status") if d.get(k) is not None}
        out.append({"type": "step", "t": end.get("t"), "rec": s})
    fin = end.get("final") or {}
    out.append({"type": "end", "t": end.get("t"), "stop_text": end.get("stop_text", ""),
                "final": {k: _num(fin.get(k)) for k in ("stop_reason", "reached", "steps")}})  # fmt: skip
    return out


def folder(d: str) -> dict:
    """The slim store of a folder (loaded from disk once per server)."""
    with _LOCK:
        if d not in _MEM:
            hit = cache.read("slim", d)
            _MEM[d] = hit[1] if hit and hit[0] == VERSION else {}
        return _MEM[d]


def save(d: str) -> None:
    with _LOCK:
        snap = dict(_MEM.get(d) or {})
    cache.write("slim", d, (VERSION, snap))


def listing(d: str, ext: str, skip=(), pool=None, only=None) -> dict[str, tuple[int, int]]:
    """{file name: (mtime_ns, size)} of one folder, sorted by name ({} if it does not exist). Names in `skip` (without
    the extension) are not looked at; `only`: just these names. One stat costs about 0.5 ms on the Windows drive: with
    a thread pool they run side by side."""
    if only is not None:
        names = [f"{n}{ext}" for n in only if os.path.basename(n) == n and n not in skip]
    else:
        try:
            with os.scandir(d) as it:
                names = sorted(e.name for e in it if e.name.endswith(ext) and e.name[: -len(ext)] not in skip)
        except OSError:
            return {}

    def st(n):
        try:
            s = os.stat(os.path.join(d, n))
        except OSError:
            return None
        return s.st_mtime_ns, s.st_size

    got = pool.map(st, names) if pool is not None and len(names) > 32 else map(st, names)
    return {n: s for n, s in zip(names, got) if s is not None}


def load_json_events(path: str) -> list[dict] | None:
    """Events of a run JSON (runs without a live file); None for half-written or foreign JSON."""
    try:
        with open(path, encoding="utf-8") as f:
            js = json.load(f)
    except Exception:  # noqa: BLE001
        return None
    return events_from_json(js) if isinstance(js, dict) and "steps" in js and "method" in js else None


def full_events(d: str, rid: str) -> dict | None:
    """Everything recorded about one run (live file if there is one, else its JSON)."""
    if os.path.basename(rid) != rid:
        return None
    f = os.path.join(d, "live", rid + ".jsonl")
    if os.path.exists(f):
        ev, off = read_events(f, 0)
        return {"events": ev, "offset": off}
    ev = load_json_events(os.path.join(d, rid + ".json"))
    return None if ev is None else {"events": ev, "offset": -1}
