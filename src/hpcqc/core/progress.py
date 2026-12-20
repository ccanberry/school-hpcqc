"""Live progress of a running step: which phase the algorithm is in, how far it is, and when it last did work.

The hot code only updates a small shared record (no I/O): `phase("scoring candidates", total=4928)` when a phase
starts, `tick(done=1830)` inside long loops. A sink (the live event stream, experiments/live.py) reads the record
from its own thread twice a second and writes it to the run's live file, so the GUI can show

    scoring candidates 1830/4928 · 12 s in this phase · last progress 0.3 s ago

and a stuck run is visible as a phase whose progress stops. With no sink set (CLI runs, tests) every call is a
cheap no-op. Nothing here changes a result.
"""

from __future__ import annotations

import time

_ACTIVE = False
STATE: dict = {"seq": 0}


def activate(on: bool = True):
    """Called by the event stream: start/stop recording (one run per process at a time)."""
    global _ACTIVE
    _ACTIVE = on
    STATE.clear()
    STATE["seq"] = 0


def phase(name: str, **info):
    """A new phase starts (e.g. 'optimising'); info: total=, step=, params=, ..."""
    if not _ACTIVE:
        return
    now = time.time()
    seq = STATE.get("seq", 0) + 1
    STATE.clear()
    STATE.update({"seq": seq, "phase": name, "since": now, "last": now, "info": dict(info)})


def tick(**info):
    """Progress inside the current phase (done=, E=, evals=, ...). Cheap: one dict update."""
    if not _ACTIVE or "phase" not in STATE:
        return
    STATE["info"].update(info)
    STATE["last"] = time.time()
    STATE["seq"] = STATE.get("seq", 0) + 1


def snapshot() -> dict | None:
    if not _ACTIVE or "phase" not in STATE:
        return None
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in STATE.items()}
