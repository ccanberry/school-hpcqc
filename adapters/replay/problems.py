"""The cost of every answer, worked out from the raw data of a problem. Used by qiskit_side.py and pennylane_side.py.
Written without any code from hpcqc, so that a mistake there cannot hide here.

bits: array (answers, wires) of 0 and 1. All functions return (energy of every answer, is it a best answer?)."""

import itertools

import numpy as np


def bits_of(index, n):
    """wire 0 is the first (most significant) bit of the index"""
    return (np.asarray(index)[:, None] >> np.arange(n - 1, -1, -1)) & 1


def maxcut(p, bits):
    def cut(b):
        return sum(w * (b[:, i] != b[:, j]) for (i, j), w in zip(p["edges"], p["weights"]))

    best = cut(bits_of(np.arange(1 << p["n"]), p["n"])).max()
    c = cut(bits)
    return sum(p["weights"]) - 2 * c, c > best - 1e-9


def distances(p):
    """distance between two cities, the largest one is 1 (times the scale of the problem)"""
    if p.get("dist"):
        D = np.array(p["dist"], float)
    else:
        xy = np.array(p["coords"], float)
        D = np.array([[np.hypot(*(a - b)) for b in xy] for a in xy])
    return D / D.max() * p.get("scale", 1.0)


def tour_length(D, order):
    stops = [0, *order, 0]
    return sum(D[a, b] for a, b in zip(stops, stops[1:]))


def tsp(p, bits):
    """City 0 is fixed at the start. Wire (u-1)*m + (i-1) says: city u stands at place i (u, i = 1..m, m = cities - 1).
    Without a penalty only complete tours occur (one more wire, the helper qubit, must be back at 0)."""
    D, m = distances(p), p["cities"] - 1
    best = min(tour_length(D, q) for q in itertools.permutations(range(1, m + 1)))
    x = bits[:, : m * m].reshape(-1, m, m)  # x[answer, city, place]
    valid = (x.sum(1) == 1).all(1) & (x.sum(2) == 1).all(1) & (bits[:, m * m :] == 0).all(1)
    E = np.zeros(len(x))
    for u in range(m):
        E += D[0, u + 1] * x[:, u, 0] + D[u + 1, 0] * x[:, u, m - 1]
        for v in range(m):
            if u != v:
                E += D[u + 1, v + 1] * (x[:, u, :-1] * x[:, v, 1:]).sum(1)
    good = valid & (E < best + 1e-9)
    if p.get("penalty") is not None:
        E = E + p["penalty"] * (((1 - x.sum(1)) ** 2).sum(1) + ((1 - x.sum(2)) ** 2).sum(1))
    elif not valid.all():
        raise ValueError(f"{(~valid).sum()} answers with a chance above zero are not a tour")
    return E, good


def qcbo(p, bits):
    """cost + penalty times the squared constraints; a best answer is valid and has the lowest cost"""
    def parts(b):
        F = b @ np.array(p["linear"], float)
        for i, j, c in p["quadratic"]:
            F = F + c * b[:, i] * b[:, j]
        return F, sum(((e[0] + b @ np.array(e[1:], float)) ** 2 for e in p["equalities"]), np.zeros(len(b)))

    n = len(p["linear"])
    F, W = parts(bits_of(np.arange(1 << n), n))
    best = F[W < 1e-9].min()
    F, W = parts(bits)
    return p["scale"] * (F + p["penalty"] * W), (W < 1e-9) & (F < best + 1e-9)


def nae3sat(p, bits):
    """per clause: product sum of its three signs, -1 if they are not all equal, else 3"""
    def E(b):
        s = 1 - 2 * b
        return sum(s[:, i] * s[:, j] + s[:, i] * s[:, k] + s[:, j] * s[:, k] for i, j, k in p["clauses"])

    e = E(bits)
    return e, e < E(bits_of(np.arange(1 << p["n"]), p["n"])).min() + 1e-9


def maxsat(p, bits):
    """number of broken clauses"""
    def E(b):
        return sum(np.all([b[:, abs(v) - 1] == (v < 0) for v in c], axis=0).astype(float) for c in p["clauses"])

    e = E(bits)
    return e, e < E(bits_of(np.arange(1 << p["n"]), p["n"])).min() + 0.5


def mis(p, bits):
    """minus the number of chosen nodes; a best answer has no two neighbours and as many nodes as possible"""
    def allowed(b):
        return ~np.any([b[:, i] & b[:, j] for i, j in p["edges"]], axis=0).astype(bool)

    every = bits_of(np.arange(1 << p["n"]), p["n"])
    top = every.sum(1)[allowed(every)].max()
    return -bits.sum(1).astype(float), allowed(bits) & (bits.sum(1) == top)


def costs(p, bits):
    known = {"maxcut": maxcut, "tsp": tsp, "qcbo": qcbo, "nae3sat": nae3sat, "maxsat": maxsat, "mis": mis}
    return known[p["type"]](p, bits)
