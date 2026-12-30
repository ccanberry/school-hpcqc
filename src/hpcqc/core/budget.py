"""Budget accounting in hardware-equivalent units (spec 5.3).

| event                         | units                              |
| expectation                   | 1 per Hamiltonian expectation       |
| gradient_component            | 2 per parameter-shift component     |
| pool_candidate                | 2 per candidate gradient            |
| metric_element (Geo full)     | 4 per independent element           |
| metric_diag (Geo diagonal)    | 1 per candidate                     |
| falqon_feedback               | 2 per feedback value (a slope), 1 per further expectation value or energy |
SciPy runs are charged nfev * 1 + njev * 2p; Adam/SGD epochs 1 + 2p; SPSA epochs 2. Diagnostics are logged
with charged=False. B = None: log only, never stop.
"""

from __future__ import annotations

from collections import defaultdict


class BudgetExceeded(Exception):
    pass


class BudgetCounter:
    def __init__(self, B: float | None = None):
        self.B = B
        self.used = 0
        self.by_event = defaultdict(int)
        self.uncharged = defaultdict(int)
        self.events = []  # (step, event, units) compact log for regrouping
        self.step = 0

    def charge(self, event: str, units: int, charged: bool = True):
        units = int(units)
        if units <= 0:
            return
        if charged:
            self.used += units
            self.by_event[event] += units
        else:
            self.uncharged[event] += units
        self.events.append((self.step, event, units, int(charged)))

    def left(self) -> float:
        return float("inf") if self.B is None else self.B - self.used

    def exhausted(self) -> bool:
        return self.B is not None and self.used >= self.B

    def snapshot(self) -> dict:
        return {"used": self.used, "by_event": dict(self.by_event), "uncharged": dict(self.uncharged)}

    def selection_units(self):
        return sum(v for k, v in self.by_event.items() if k in ("pool_candidate", "metric_element", "metric_diag"))

    def optimizer_units(self):
        return sum(v for k, v in self.by_event.items() if k in ("expectation", "gradient_component"))
