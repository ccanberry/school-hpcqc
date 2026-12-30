"""Which operator is the best when several are equally good?

Symmetric operators often have exactly the same score (on MaxCut for example Y4 Z5 and Z4 Y5 in the second step). The
calculated values then differ by rounding only (1e-16), and rounding depends on the simulator and on the computer. So
two correct programs can choose differently, and the whole run goes another way.

ties = None      as calculated: rounding decides (the behaviour of all runs before 23 December 2026)
ties = "first"   scores that differ by less than TOL of the largest score count as equal; the first in the pool wins
ties = "random"  scores that differ by less than TOL_CHANCE count as equal; one is drawn with the seed of the run

"first" has a side effect on graphs with equal weights: the first operators all touch node 0, so one single group
grows from this node, and that nearly always ends well. By chance several groups start at once and lock each other. On
a real machine the noise of the measurements decides, which is chance. So use "random" and several seeds there
(FINDINGS 25.28).
"""

from __future__ import annotations

import numpy as np

TOL = 1e-9
TOL_CHANCE = 1e-5  # angles are trained until every slope is below 1e-5: smaller differences are left over from that
CHOICES = (None, "first", "random")


def ranking(scores, ties=None, draw=None) -> np.ndarray:
    """Positions from the best score to the worst. draw: the random order of the positions, for ties = "random" (the
    caller draws it once per step, so that every rule of this step agrees)."""
    if ties not in CHOICES:
        raise ValueError(f"ties: {ties!r} (choose from {CHOICES})")
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="stable")
    if ties is None or len(order) < 2:
        return order
    finite = np.abs(scores[np.isfinite(scores)])
    tol = (TOL_CHANCE if ties == "random" else TOL) * (float(finite.max()) if finite.size else 0.0)
    if ties == "random" and draw is None:
        raise ValueError('ties = "random" needs the random order of this step (draw)')
    place = np.arange(len(scores)) if ties == "first" else np.asarray(draw)
    out, i = [], 0
    while i < len(order):  # a group: everything as good as its best member, in the order of the pool
        k = i + 1
        while k < len(order) and np.isfinite(scores[order[k]]) and scores[order[i]] - scores[order[k]] <= tol:
            k += 1
        out += sorted(order[i:k].tolist(), key=lambda j: place[j])
        i = k
    return np.array(out, dtype=order.dtype)


def best(scores, ties=None, draw=None) -> int:
    """Position of the best score."""
    return int(np.argmax(scores)) if ties is None else int(ranking(scores, ties, draw)[0])


def not_smaller(a, b, ties=None):
    """a >= b, where equal up to rounding counts as equal (elementwise)."""
    return a >= b if ties is None else a >= b - TOL * np.maximum(np.abs(a), np.abs(b))
