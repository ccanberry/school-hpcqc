"""Step rules: TETRIS-ADAPT (Anastasiou 2024, arXiv:2209.10562)."""
from __future__ import annotations

import numpy as np


def tetris_pick(cands, g, order, eps_t=1e-6):
    """Greedy: walk candidates by |g| (descending); add each with |g| > eps_t whose qubit support is disjoint
    from the operators already added in this step. All new angles start at 0, then everything is re-optimised.
    For generators without a qubit support (feasible TSP) only the best candidate is taken."""
    chosen, used = [], set()
    for i in order:
        if abs(g[i]) <= eps_t:
            break
        sup = set(cands[i].gens[0].support)
        if not sup:
            if not chosen:
                chosen.append(cands[i])
            break
        if sup & used:
            continue
        chosen.append(cands[i])
        used |= sup
    return chosen or [cands[int(order[0])]]
