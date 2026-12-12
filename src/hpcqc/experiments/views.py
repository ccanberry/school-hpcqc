"""Problem pictures for the live GUI: what the problem is, and what the current state says about its solution.

problem_view(problem) -> static description, sent once with the run's start event:
    graph     (MaxCut, rings, paths)  nodes, weighted edges, a 2-D layout
    tsp       (feasible or one-hot)   city coordinates, the optimal tour and its length
    molecule                          atoms and coordinates, qubits/electrons, the Hartree-Fock occupation
    spins     (TFIM, Heisenberg, Hubbard) a chain of n sites
state_view(problem, psi, memo) -> small snapshot per step, sent with every step event (never stored in the run JSON):
    graph     P(node on side 1), P(edge cut), the most likely cuts, the best cut seen so far
    tsp       city x position probabilities, the most likely tours, the best tour seen so far, P(feasible)
    molecule  occupation <n_q> per spin orbital, the leading determinants (HF, singles, doubles, ...), HF weight
    spins     <Z_q> per site, the most likely bit strings

Everything is read from |psi|^2 (marginals and the top basis states); no extra circuit evaluations, no budget.
"""

from __future__ import annotations

import numpy as np

TOP = 6  # basis states listed per step
MAX_D = 1 << 24  # no per-step view above this dimension (the probabilities alone would take 128 MB)


def _r(x, k=4):
    return float(round(float(x), k))


# ------------------------------------------------------------------------------------------ static description


def problem_view(pr) -> dict:
    try:
        return _problem_view(pr)
    except Exception as e:  # noqa: BLE001 - a picture never breaks a run
        return {"kind": "generic", "error": f"{type(e).__name__}: {e}"}


def _problem_view(pr) -> dict:
    meta, tags = pr.meta or {}, pr.tags or set()
    if "tsp" in tags:
        S = getattr(pr, "space", None)
        L = getattr(pr, "L", None)
        out = {"kind": "tsp", "cities": meta.get("cities"), "coords": meta.get("coords"), "L_opt": meta.get("L_opt"),
               "encoding": meta.get("encoding"), "qubits": meta.get("qubits"),
               "qubits_hw": meta.get("qubits_hw"), "F": meta.get("F")}  # fmt: skip
        if S is not None and L is not None:
            k = int(np.argmin(L))
            out["opt_tour"] = [0] + [int(c) for c in S.tours[k]]
        return out
    if pr.kind == "molecule" or "molecule" in tags:
        from hpcqc.problems.molecules import GEOM

        name, bond = meta.get("molecule"), meta.get("bond")
        sym, xyz = GEOM[name][0], GEOM[name][1](bond)
        nq, nel = meta.get("qubits", pr.n), meta.get("electrons")
        hf = int(pr.dla.get("hf")) if pr.dla.get("hf") is not None else None
        occ = [int((hf >> (nq - 1 - q)) & 1) for q in range(nq)] if hf is not None else None
        return {"kind": "molecule", "name": name, "bond": bond, "atoms": list(sym),
                "coords": [[float(c) for c in p] for p in xyz], "qubits": nq, "electrons": nel, "hf_occ": occ,
                "E_HF": meta.get("E_HF"), "E_FCI": meta.get("E_FCI"), "offset": pr.offset}  # fmt: skip
    if "edges" in meta and pr.n:
        n = pr.n
        edges = [[int(a), int(b), _r(w)] for (a, b), w in zip(meta["edges"], meta.get("weights") or [1] * 99999)]
        pos = meta.get("pos") if meta.get("pos") and len(meta["pos"]) == n else None
        pos = pos or _layout(n, edges, meta.get("graph"))
        return {"kind": "graph", "n": n, "edges": edges, "pos": pos,
                "C_max": meta.get("C_max"), "weighted": len({e[2] for e in edges}) > 1}  # fmt: skip
    if pr.n and ({"spin", "tfim", "heisenberg", "hubbard"} & tags or pr.kind == "qubit"):
        return {"kind": "spins", "n": pr.n, "type": sorted(tags)}
    return {"kind": "generic", "d": pr.d}


def _layout(n, edges, graph):
    if graph == "ring":
        ang = 2 * np.pi * np.arange(n) / n
        return [[_r(np.cos(a), 3), _r(np.sin(a), 3)] for a in ang]
    if graph == "path":
        return [[_r(-1 + 2 * i / max(n - 1, 1), 3), 0.0] for i in range(n)]
    try:
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from([(a, b) for a, b, _ in edges])
        pos = nx.kamada_kawai_layout(G) if nx.is_connected(G) else nx.spring_layout(G, seed=0)
        return [[_r(pos[i][0], 3), _r(pos[i][1], 3)] for i in range(n)]
    except Exception:  # noqa: BLE001
        ang = 2 * np.pi * np.arange(n) / n
        return [[_r(np.cos(a), 3), _r(np.sin(a), 3)] for a in ang]


# ------------------------------------------------------------------------------------------ per-step snapshot


def _marginals(p, n):
    """P(wire q = 1) for every wire (wire 0 = most significant bit)."""
    return [_r(p.reshape(1 << q, 2, -1)[:, 1, :].sum()) for q in range(n)]


def _pair(p, n, a, b):
    """2x2 joint distribution of wires a < b."""
    if a > b:
        a, b = b, a
    t = p.reshape(1 << a, 2, 1 << (b - a - 1), 2, 1 << (n - b - 1))
    return t.sum(axis=(0, 2, 4))


def _top(p, k=TOP):
    k = min(k, len(p))
    idx = np.argpartition(-p, k - 1)[:k]
    return idx[np.argsort(-p[idx])]


def state_view(pr, psi, view: dict, memo: dict) -> dict | None:
    """memo: per-run dict kept by the caller (best solution seen so far)."""
    if psi is None or view is None or len(psi) > MAX_D:
        return None
    try:
        p = np.abs(np.asarray(psi)) ** 2
        k = view.get("kind")
        if k == "graph":
            return _graph(pr, p, view, memo)
        if k == "tsp":
            return _tsp(pr, p, view, memo)
        if k == "molecule":
            return _molecule(pr, p, view)
        if k == "spins":
            n = view["n"]
            return {"z": [_r(1 - 2 * m) for m in _marginals(p, n)],
                    "top": [{"bits": format(int(b), f"0{n}b"), "p": _r(p[b])} for b in _top(p)]}  # fmt: skip
        return None
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _cut_value(bits, edges):
    return sum(w for a, b, w in edges if bits[a] != bits[b])


def _graph(pr, p, view, memo):
    n, edges = view["n"], view["edges"]
    marg = _marginals(p, n)
    ecut = []
    for a, b, _ in edges:
        J = _pair(p, n, a, b)
        ecut.append(_r(J[0, 1] + J[1, 0]))
    top = []
    for b in _top(p):
        s = format(int(b), f"0{n}b")
        top.append({"bits": s, "p": _r(p[b]), "cut": _r(_cut_value(s, edges))})
    thr = max(0.01, 2.0 / len(p))  # clearly above the uniform superposition (which contains every cut)
    for t in top:  # best cut among states above that probability, over all steps so far
        if t["p"] >= thr and (memo.get("best") is None or t["cut"] > memo["best"]["cut"] + 1e-9):
            memo["best"] = dict(t, step=memo.get("step"))
    return {"node_p1": marg, "edge_cut": ecut, "top": top, "best": memo.get("best"), "C_max": view.get("C_max")}


def _tsp(pr, p, view, memo):
    S, L = getattr(pr, "space", None), getattr(pr, "L", None)
    if S is None or L is None:
        return None
    m = S.m
    if pr.kind == "feasible":
        pf, feas = p, 1.0
    else:
        emb = getattr(pr, "embed", None)
        if emb is None:
            emb = memo.setdefault("_emb", S.embed())
        pf = p[emb]
        feas = float(pf.sum())
    tours = memo.get("_tours")
    if tours is None:
        tours = memo["_tours"] = np.asarray(S.tours, dtype=np.int64)  # F x m, cities 1..m at positions 1..m
    # city x position probability (feasible part); for one-hot states also the raw qubit marginals
    P = np.zeros((m, m))
    for i in range(m):
        np.add.at(P[:, i], tours[:, i] - 1, pf)
    # a tour and its reverse are the same cycle (same length): merge them, probabilities added
    rev = memo.get("_rev")
    if rev is None:
        index = {tuple(t): i for i, t in enumerate(tours.tolist())}
        rev = memo["_rev"] = np.array([index[tuple(t[::-1])] for t in tours.tolist()])
    canon = np.minimum(np.arange(len(pf)), rev)
    pc = np.zeros(len(pf))
    np.add.at(pc, canon, pf)
    top = []
    for k in _top(pc):
        if pc[k] <= 0 and top:
            break
        top.append({"tour": [0] + [int(c) for c in tours[k]], "p": _r(pc[k]), "L": _r(L[k]),
                    "opt": bool(np.isclose(L[k], view.get("L_opt") or L.min()))})  # fmt: skip
    thr = max(0.01, 4.0 / len(pf))  # clearly above the uniform superposition over the tours
    for t in top:
        if t["p"] >= thr and (memo.get("best") is None or t["L"] < memo["best"]["L"] - 1e-12):
            memo["best"] = dict(t, step=memo.get("step"))
    out = {"pos_prob": [[_r(x) for x in row] for row in P], "top": top, "feas": _r(feas), "best": memo.get("best")}
    if pr.kind != "feasible" and pr.n:
        q = _marginals(p, pr.n)
        out["qubit_p1"] = [[q[(u - 1) * m + (i - 1)] for i in range(1, m + 1)] for u in range(1, m + 1)]
        bad = []
        for b in _top(p, 4):
            if not np.any(emb == b):
                bad.append({"bits": format(int(b), f"0{pr.n}b"), "p": _r(p[b])})
        out["top_invalid"] = bad
    return out


def _molecule(pr, p, view):
    nq = view["qubits"]
    hf = pr.dla.get("hf")
    occ = _marginals(p, nq)
    hf_bits = format(int(hf), f"0{nq}b") if hf is not None else None
    top = []
    for b in _top(p, 8):
        s = format(int(b), f"0{nq}b")
        exc = None
        if hf_bits is not None:
            moved = sum(1 for x, y in zip(s, hf_bits) if x == "1" and y == "0")
            exc = {0: "HF", 1: "single", 2: "double", 3: "triple", 4: "quadruple"}.get(moved, f"{moved}-fold")
        top.append({"bits": s, "p": _r(p[b], 5), "exc": exc})
    return {"occ": occ, "top": top, "hf_weight": _r(p[int(hf)], 5) if hf is not None else None}
