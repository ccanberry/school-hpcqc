"""Live event stream of a run: one JSON line per event in <results dir>/live/<run_id>.jsonl.

Written while the run executes, so any viewer (the web GUI, `tail -f`, a notebook) can follow it without touching
the run. The events are the step records the logger writes into the run JSON, plus the teaching narration:

    {"type": "start", "t": ..., "run_id", "pid", "header": {problem, method, optimizer, ...}, "intro": [sections]}
    {"type": "step",  "t": ..., "rec": {step record, as in the run JSON}, "narration": [paragraphs]}
    {"type": "end",   "t": ..., "final": {...}, "stop_text": "...", "dla": [late-patched DLA record per step]}
    {"type": "error", "t": ..., "traceback": "..."}
    {"type": "dla",   "t": ..., "steps": [step numbers], "dla": [DLA record per step]}   added later (hpcqc add-dla)
    {"type": "phase", "t": ..., "phase": "scoring candidates", "since": t0, "last": t_progress, "info": {...}}

The start event also carries `view` (a picture of the problem, experiments/views.py) and every step event a `view`
of the current state (marginals, most likely solutions). A heartbeat thread writes the current phase
(core/progress.py) at most twice a second while it changes, and every 5 s while it does not, so a viewer can tell
a slow phase (progress continues) from a stuck one (no progress) and from a dead process (no events).

The run JSON stays the source of truth; this file only mirrors it as it grows (`output.events: false` turns it off).
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback


def live_path(out_dir: str, run_id: str) -> str:
    return os.path.join(out_dir, "live", run_id + ".jsonl")


class EventStream:
    def __init__(self, path: str, run_id: str, policy=None):
        self.path = path
        self.run_id = run_id
        self.policy = policy
        self.prev = None
        self.problem = None
        self.view = None
        self.memo = {}
        self.lock = threading.Lock()
        self.last_emit = 0.0
        self._stop = threading.Event()
        self._thread = None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w", encoding="utf-8")

    def _emit(self, ev: dict):
        if self.f is None:
            return
        from hpcqc.experiments.logger import _clean

        ev = {"t": round(time.time(), 3), **ev}
        line = json.dumps(_clean(ev)) + "\n"
        with self.lock:
            if self.f is None:
                return
            self.f.write(line)
            self.f.flush()
            self.last_emit = time.time()

    def _beat(self):
        from hpcqc.core import progress
        from hpcqc.sim import device

        seq = None
        while not self._stop.wait(0.5):
            snap = progress.snapshot()
            if snap is not None and device.FALLBACKS:  # the GPU was not usable: say so in every phase event
                snap["fallback"] = device.FALLBACKS[-1]
            now = time.time()
            if snap is not None and snap["seq"] != seq:
                seq = snap.pop("seq")
                self._emit({"type": "phase", **snap})
            elif now - self.last_emit >= 5.0:
                if snap is not None:
                    snap.pop("seq", None)
                ev = {"type": "phase", "beat": True, **(snap or {"phase": None})}
                if device.FALLBACKS:
                    ev["fallback"] = device.FALLBACKS[-1]
                self._emit(ev)

    def start(self, header: dict, problem=None):
        intro = []
        if self.policy is not None and problem is not None:
            try:
                from hpcqc.experiments.teach import intro_parts

                intro = intro_parts(self.policy, problem)
            except Exception:  # noqa: BLE001 - narration never breaks a run
                intro = []
        view = None
        if problem is not None:
            from hpcqc.experiments.views import problem_view

            self.problem = problem
            view = self.view = problem_view(problem)
        self._emit({"type": "start", "run_id": self.run_id, "pid": os.getpid(), "header": header, "intro": intro,
                    "view": view})  # fmt: skip
        from hpcqc.core import progress

        progress.activate(True)
        self._thread = threading.Thread(target=self._beat, name="hpcqc-live-beat", daemon=True)
        self._thread.start()

    def step(self, rec: dict, psi=None):
        sview = None
        if psi is not None and self.problem is not None and self.view is not None:
            from hpcqc.experiments.views import state_view

            self.memo["step"] = rec.get("step")
            sview = state_view(self.problem, psi, self.view, self.memo)
        narration = []
        if self.policy is not None and self.prev is not None:
            try:
                from hpcqc.experiments.teach import narrate_paragraphs

                narration = narrate_paragraphs(rec, self.prev, self.policy)
            except Exception:  # noqa: BLE001
                narration = []
        self.prev = rec
        self._emit({"type": "step", "rec": rec, "narration": narration, "view": sview})

    def end(self, final: dict, steps: list):
        try:
            from hpcqc.experiments.teach import stop_reason

            text = stop_reason(final.get("stop_reason") or "")
        except Exception:  # noqa: BLE001
            text = ""
        self._emit({"type": "end", "final": final, "stop_text": text, "dla": [s.get("dla") for s in steps]})
        self.close()

    def error(self, tb: str | None = None):
        self._emit({"type": "error", "traceback": tb or traceback.format_exc()})
        self.close()

    def close(self):
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        self._thread = None
        from hpcqc.core import progress

        progress.activate(False)
        with self.lock:
            if self.f is not None:
                self.f.close()
                self.f = None


def read_events(path: str, offset: int = 0) -> tuple[list[dict], int]:
    """New complete events from `offset` on, and the offset after the last complete line."""
    out = []
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read()
    except OSError:
        return out, offset
    out, used = parse_events(data)
    return out, offset + used


def parse_events(data: bytes) -> tuple[list[dict], int]:
    """The complete events (lines) in `data`, and the number of bytes they take; a half-written last line is left."""
    out = []
    end = data.rfind(b"\n")
    if end < 0:
        return out, 0
    for line in data[: end + 1].splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out, end + 1


def events_from_json(run: dict) -> list[dict]:
    """The same events for a finished run that has no live file (runs from before the GUI, or events off)."""
    head = {k: v for k, v in run.items() if k not in ("steps", "final", "circuit", "layers", "versions")}
    t = run.get("started")
    ev = [{"type": "start", "t": t, "run_id": run.get("run_id"), "header": head, "intro": [], "replayed": True}]
    ev += [{"type": "step", "t": t, "rec": s, "narration": []} for s in run.get("steps", [])]
    if run.get("final"):
        ev.append({"type": "end", "t": t, "final": run["final"], "stop_text": "", "dla": None})
    return ev
