"""Classical reference methods for MaxCut, to show how hard the problems really are."""

from __future__ import annotations

import numpy as np


def goemans_williamson(n, edges, weights, starts=4, tol=1e-10, max_sweeps=20000, seed=0) -> dict:
    """Goemans-Williamson 1995. Every node gets a unit vector; the vectors that maximise sum w (1 - v_a.v_b) / 2 are
    found by turning one vector at a time into its best direction (with n dimensions this form has no wrong local
    optimum in practice; the best of `starts` random starts is taken). A random plane then splits the nodes.
    -> bound: the value of the relaxation, never below the best cut;
       mean:  the exact average cut over all random planes, sum w arccos(v_a.v_b) / pi."""
    J = np.zeros((n, n))
    for (a, b), w in zip(edges, weights):
        J[a, b] = J[b, a] = w
    W, rng, best = float(np.sum(weights)), np.random.default_rng(seed), None
    for _ in range(starts):
        V = rng.normal(size=(n, n))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        last = np.inf
        for _ in range(max_sweeps):
            for i in range(n):
                g = J[i] @ V
                r = np.linalg.norm(g)
                if r > 1e-14:
                    V[i] = -g / r
            e = float(np.sum(J * (V @ V.T))) / 2
            if last - e < tol:
                break
            last = e
        if best is None or e < best[0]:
            best = (e, V)
    G = np.clip(best[1] @ best[1].T, -1, 1)
    mean = sum(w * np.arccos(G[a, b]) for (a, b), w in zip(edges, weights)) / np.pi
    return {"bound": (W - best[0]) / 2, "mean": float(mean)}
