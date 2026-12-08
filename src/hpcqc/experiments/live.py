"""Live event stream of a run: one JSON line per event in <results dir>/live/<run_id>.jsonl.

Written while the run executes, so any viewer (the web GUI, `tail -f`, a notebook) can follow it without touching
the run. The events are the step records the logger writes into the run JSON, plus the teaching narration:

    {"type": "start", "t": ..., "run_id", "pid", "header": {problem, method, optimizer, ...}, "intro": [sections]}
    {"type": "step",  "t": ..., "rec": {step record, as in the run JSON}, "narration": [paragraphs]}
    {"type": "end",   "t": ..., "final": {...}, "stop_text": "...", "dla": [late-patched DLA record per step]}
    {"type": "error", "t": ..., "traceback": "..."}

The run JSON stays the source of truth; this file only mirrors it as it grows (`output.events: false` turns it off).
"""

from __future__ import annotations

import json
import os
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
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w")

    def _emit(self, ev: dict):
        if self.f is None:
            return
        from hpcqc.experiments.logger import _clean

        ev = {"t": round(time.time(), 3), **ev}
        self.f.write(json.dumps(_clean(ev)) + "\n")
        self.f.flush()

    def start(self, header: dict, problem=None):
        intro = []
        if self.policy is not None and problem is not None:
            try:
                from hpcqc.experiments.teach import intro_parts

                intro = intro_parts(self.policy, problem)
            except Exception:  # noqa: BLE001 - narration never breaks a run
                intro = []
        self._emit({"type": "start", "run_id": self.run_id, "pid": os.getpid(), "header": header, "intro": intro})

    def step(self, rec: dict):
        narration = []
        if self.policy is not None and self.prev is not None:
            try:
                from hpcqc.experiments.teach import narrate_paragraphs

                narration = narrate_paragraphs(rec, self.prev, self.policy)
            except Exception:  # noqa: BLE001
                narration = []
        self.prev = rec
        self._emit({"type": "step", "rec": rec, "narration": narration})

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
    end = data.rfind(b"\n")
    if end < 0:
        return out, offset
    for line in data[: end + 1].splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out, offset + end + 1


def events_from_json(run: dict) -> list[dict]:
    """The same events for a finished run that has no live file (runs from before the GUI, or events off)."""
    head = {k: v for k, v in run.items() if k not in ("steps", "final", "circuit", "layers", "versions")}
    t = run.get("started")
    ev = [{"type": "start", "t": t, "run_id": run.get("run_id"), "header": head, "intro": [], "replayed": True}]
    ev += [{"type": "step", "t": t, "rec": s, "narration": []} for s in run.get("steps", [])]
    if run.get("final"):
        ev.append({"type": "end", "t": t, "final": run["final"], "stop_text": "", "dla": None})
    return ev
