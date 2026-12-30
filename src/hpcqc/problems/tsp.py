"""Travelling salesman (spec 3.2, 4.2, 6.2, 6.3).

Three encodings
    feasible        city 0 fixed at position 0; basis = permutations of cities 1..n-1 (lexicographic,
                    itertools.permutations); H_C = diag(L). Swaps are permutation involutions (index arrays).
    onehot_penalty  (n-1)^2 qubits, qubit (u, i) = 1 iff city u at position i (u, i = 1..n-1);
                    H = cost + lambda * (row and column one-hot penalties); mixer sum X; start |+>.
    onehot_ring_xy  same qubits, ring XY mixer (leaks: conserves only total Hamming weight).
    onehot_full     n^2 qubits (city, position), no fixed city; ring / constrained XY mixers (both leak, spec T8).

Positions in operator names are 1-based (spec): T(i,j) swaps positions i and j, R T_ij R = T_{n-i, n-j}.
"""

from __future__ import annotations

import itertools
import math
import os
from collections import defaultdict

import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import (
    Antisym,
    Diagonal,
    LazySparseHermitian,
    PauliSum,
    PermInvolution,
    generic_ints,
)
from hpcqc.problems import pools as P
from hpcqc.problems.base import Problem, register

# ---------------------------------------------------------------- instance


def coords_distances(n, seed):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 1, (n, 2))
    D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    return xy, D / D.max()


CHUNK = 1 << 19  # rows per block in the tour-table computations (bounds the temporaries at 11 cities)


def tour_lengths(D, tours):
    """Length of every tour (rows: cities at positions 1..n-1, city 0 fixed at position 0), in blocks of rows."""
    t = np.asarray(tours)
    if t.size == 0:
        return np.zeros(len(t))
    L = np.empty(len(t))
    for a in range(0, len(t), CHUNK):
        b = t[a : a + CHUNK].astype(np.intp)
        x = D[0, b[:, 0]] + D[b[:, -1], 0]
        for q in range(b.shape[1] - 1):
            x = x + D[b[:, q], b[:, q + 1]]
        L[a : a + len(b)] = x
    return L


def lex_permutations(m):
    """All permutations of 0..m-1 in lexicographic order as an (m!, m) int8 array, the order of
    itertools.permutations(range(m)), without Python tuples (11 cities: 36 MB instead of about 1 GB). Built from the
    permutations of m-1 values: first value f, then those permutations mapped onto the remaining values (order kept)."""
    P = np.zeros((1, 0), dtype=np.int8)
    for k in range(1, m + 1):
        P = np.vstack([np.hstack([np.full((len(P), 1), f, dtype=np.int8), (P + (P >= f)).astype(np.int8)])
                       for f in range(k)])  # fmt: skip
    return P


def int_distances(n, draw, p, squared=False):
    """Generic integer distances for exact algebras (pilot sim.int_instance): rng(draw).integers(1, p)."""
    rng = np.random.default_rng(draw)
    D = np.zeros((n, n), dtype=object)
    for a in range(n):
        for b in range(a + 1, n):
            D[a, b] = D[b, a] = int(rng.integers(1, p))
    return D


class FeasibleSpace:
    """Tours of cities 1..n-1 with index maps and all swap permutations (no dense F x F matrices).

    Tours are listed in lexicographic order (itertools.permutations of sorted cities), so the index of a tour is
    its lexicographic rank: every permutation table is computed with array operations (10 cities, 362 880 tours:
    well under a second per table, instead of minutes of Python loops). The tour table T is an int8 array (F x m);
    the list of tuples `tours` is made only on request (small problems: DLA integers, one-hot embedding)."""

    def __init__(self, n):
        self.n = n
        self.m = n - 1
        self.cities = list(range(1, n))
        self.T = lex_permutations(self.m) + np.int8(1)  # cities 1..m, the order of itertools.permutations(cities)
        self.F = len(self.T)
        self._tours = None
        f = [1] * (self.m + 1)
        for k in range(1, self.m + 1):
            f[k] = f[k - 1] * k
        self._fact = np.array([f[self.m - 1 - k] for k in range(self.m)], dtype=np.int64)
        self.R = self.rank(self.T[:, ::-1])
        self._idx = None

    @property
    def tours(self):
        """The tours as tuples (lexicographic order). Built on first use; avoid for large n."""
        if self._tours is None:
            self._tours = [tuple(r) for r in self.T.tolist()]
        return self._tours

    @property
    def idx(self):
        """tour tuple -> index (built on first use; the tables below do not need it)."""
        if self._idx is None:
            self._idx = {t: k for k, t in enumerate(self.tours)}
        return self._idx

    def rank(self, A):
        """Lexicographic rank of each row of A (rows: permutations of the cities 1..n-1) = its tour index."""
        A = np.asarray(A)
        r = np.zeros(len(A), dtype=np.int64)
        for a in range(0, len(A), CHUNK):
            B = A[a : a + CHUNK]
            rr = r[a : a + CHUNK]
            for k in range(self.m - 1):
                rr += (B[:, k + 1 :] < B[:, k : k + 1]).sum(axis=1) * self._fact[k]
        return r

    def city_swap(self, u, v):
        T = self.T
        A = np.where(T == u, v, np.where(T == v, u, T))
        return self.rank(A)

    def pos_swap(self, i, j):  # 1-based positions
        a, b = i - 1, j - 1
        A = self.T.copy()
        A[:, [a, b]] = A[:, [b, a]]
        return self.rank(A)

    def seg_rev(self, i, j):  # 1-based positions i < j: reverse the cities at positions i..j (a 2-opt move)
        A = self.T.copy()
        A[:, i - 1 : j] = A[:, i - 1 : j][:, ::-1]
        return self.rank(A)

    def elem_swap(self, u, v, i, j):
        a, b = i - 1, j - 1
        T = self.T
        mask = ((T[:, a] == u) & (T[:, b] == v)) | ((T[:, a] == v) & (T[:, b] == u))
        A = T.copy()
        A[:, [a, b]] = A[:, [b, a]]
        perm = np.where(mask, self.rank(A), np.arange(self.F))
        return perm, mask

    def int_lengths(self, draw, p, squared=False):
        D = int_distances(self.n, draw, p)
        L = []
        for t in self.tours:
            v = D[0, t[0]] + sum(D[t[q], t[q + 1]] for q in range(self.m - 1)) + D[t[-1], 0]
            if squared:
                v = v * v
            L.append(int(v) % p)
        return np.array(L, dtype=np.int64)

    # qubit embedding (fixed one-hot, (n-1)^2 qubits)
    def wire(self, u, i):
        return (u - 1) * self.m + (i - 1)

    def embed(self):
        N = self.m * self.m
        out = np.zeros(self.F, dtype=np.int64)
        for k, t in enumerate(self.tours):
            b = 0
            for pos, u in enumerate(t, start=1):
                b |= wire_bit(self.wire(u, pos), N)
            out[k] = b
        return out


def feasible_pools(S: FeasibleSpace):
    pairs_c = list(itertools.combinations(S.cities, 2))
    pairs_p = list(itertools.combinations(range(1, S.n), 2))
    every = range(1, S.n)

    def qubits(cities, positions):  # what a move touches in the usual encoding (TETRIS puts disjoint ones side by side)
        return sorted(S.wire(u, i) for u in cities for i in positions)

    def city():
        return [
            PermInvolution(
                f"S({u},{v})", S.city_swap(u, v), meta={"type": "city", "uv": (u, v)}, support=qubits((u, v), every)
            )
            for u, v in pairs_c
        ]

    def pos_swap(i, j):
        meta = {"type": "pos", "ij": (i, j)}
        return PermInvolution(f"T({i},{j})", S.pos_swap(i, j), meta=meta, support=qubits(S.cities, (i, j)))

    def pos():
        return [pos_swap(i, j) for i, j in pairs_p]

    def adj():
        return [pos_swap(i, i + 1) for i in range(1, S.n - 1)]

    def G_all():
        out = []
        for u, v in pairs_c:
            for i, j in pairs_p:
                perm, mask = S.elem_swap(u, v, i, j)
                out.append(PermInvolution(f"G({u},{v},{i},{j})", perm, mask, support=qubits((u, v), (i, j))))
        return out

    def swap_mixer():
        return [hm_generator(S)]

    def two_opt():
        """2-opt moves: V(i,j) reverses the cities at positions i..j (1 <= i < j <= n-1; city 0 stays at position
        0). Each removes two edges of the cycle and reconnects it reversed in between; V(i,i+1) is the adjacent
        swap T(i,i+1). The full reversal V(1,n-1) is left out: it is the tour-reversal symmetry R (same length for
        symmetric costs), commutes with the cost and the start state, and so never has a gradient. On hardware V(i,j)
        is the product of the disjoint position swaps T(i+k, j-k): 16 (n-1) floor((j-i+1)/2) CNOTs."""
        return [
            PermInvolution(
                f"V({i},{j})",
                S.seg_rev(i, j),
                meta={"type": "2opt", "ij": (i, j)},
                support=qubits(S.cities, [k for k in range(i, j + 1) if 2 * k != i + j]),  # the middle one stays
            )
            for i, j in pairs_p
            if (i, j) != (1, S.n - 1)
        ]

    return {"city": city, "pos": pos, "adj": adj, "G_all": G_all, "swap_mixer": swap_mixer, "two_opt": two_opt}


def hm_generator(S: FeasibleSpace):
    """The swap mixer H_M = sum of all city swaps, as a sparse matrix built on first use (LazySparseHermitian):
    every row has exactly C(n-1, 2) ones, so the CSR arrays are written directly (sorted columns, no COO step)."""
    import scipy.sparse as sp

    pairs = list(itertools.combinations(S.cities, 2))

    def build():
        K = len(pairs)
        idx = np.empty((S.F, K), dtype=np.int32 if S.F * K < 2**31 else np.int64)
        for j, (u, v) in enumerate(pairs):
            idx[:, j] = S.city_swap(u, v)
        idx.sort(axis=1)
        indptr = np.arange(0, S.F * K + 1, K, dtype=idx.dtype)
        return sp.csr_matrix((np.ones(S.F * K), idx.ravel(), indptr), shape=(S.F, S.F))

    g = LazySparseHermitian("HM", S.F, build, meta={"type": "mixer"})
    g.gfp_fn = lambda p, draw: np.rint(g.H.toarray()).astype(np.float64) % p
    return g


def _tsp_metrics(L, opt_mask, p1_mask, feas_idx=None, Lopt=None):
    def metrics(psi):
        pr = np.abs(psi) ** 2
        if feas_idx is not None:
            pf = pr[feas_idx]
        else:
            pf = pr
        feas = float(pf.sum())
        EL = float(pf @ L / feas) if feas > 1e-15 else float("inf")
        return {
            "feas": feas,
            "r": Lopt / EL if feas > 1e-15 else 0.0,
            "p_opt": float(pf[opt_mask].sum()),
            "p1": float(pf[p1_mask].sum()),
        }

    return metrics


TOUR_BYTES = 500  # peak per tour: the problem plus one pool of C(n-1, 2) permutation tables (measured 2026-12-14:
#                   11 cities 1.61 GB for 3 628 800 tours = 444 B; 10 cities 0.20 GB). The swap mixer H_M adds about
#                   20 B x C(n-1, 2) per tour when a fixed-mixer method builds it (11 cities: + 3.3 GB)


def _check_tour_memory(n):
    """Refuse a tour space that cannot fit in RAM before building it: a 12-city TSP has 39.9 M tours (about 100 GB),
    and running out of memory takes the whole WSL machine down. HPCQC_TSP_MEMORY_OK=1 skips the check."""
    if os.environ.get("HPCQC_TSP_MEMORY_OK"):
        return
    F = math.factorial(n - 1)
    need = (200 * 2**20 + TOUR_BYTES * F) / 2**30
    try:
        import psutil

        avail = psutil.virtual_memory().available / 2**30
    except Exception:  # noqa: BLE001
        return
    if need > 0.8 * avail:
        raise ValueError(
            f"a TSP with {n} cities has {F:,} tours and needs about {need:.0f} GB of RAM to build; this machine has "
            f"{avail:.0f} GB free. Use at most {_max_cities(avail)} cities here, or a machine with more memory."
        )


def _max_cities(avail_gb):
    n = 3
    while (200 * 2**20 + TOUR_BYTES * math.factorial(n)) / 2**30 <= 0.8 * avail_gb:
        n += 1
    return n


@register("tsp")
def tsp(
    cities=4, encoding="feasible", seed=9100, penalty=None, target_p1=0.5, name=None, squared=False, cost_scale=1.0,
    coords=None,
    dist=None,
    roads=None,
):
    """cost_scale multiplies every distance (scale-invariance tests of stop rules); the default 1 keeps the
    distances normalised to max 1. The exact algebra is unaffected (generic integer weights).
    coords: explicit city positions [[x, y], ...] (the GUI problem builder); `cities` is then len(coords) and the
    seed is not used for the positions. City 0 (the first) is the fixed start.
    dist: your own symmetric cost matrix (n x n, zero diagonal, >= 0) instead of the straight-line distances;
    rescaled so the largest cost of a usable connection is 1, like the default distances.
    roads: only these pairs [a, b] are connected (default: every pair, the usual complete-graph TSP). Any other
    pair costs n + 1 after the rescaling, more than any tour that uses roads only, so the optimal tour uses
    roads only; a set of roads with no closed tour through every city is refused."""
    custom = {}
    if dist is not None or roads is not None:
        n, xy, D, name, custom = _custom_matrix(cities, encoding, seed, name, coords, dist, roads)
    elif coords is not None:
        xy = np.asarray(coords, dtype=float).reshape(-1, 2)
        if len(xy) < 3:
            raise ValueError("a TSP needs at least 3 cities")
        n = len(xy)
        D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        if D.max() <= 0:
            raise ValueError("the cities must not all sit at the same point")
        D = D / D.max()
        if name is None:
            import hashlib

            h = hashlib.sha1(np.round(xy, 4).tobytes()).hexdigest()[:6]
            name = f"tsp{n}{'f' if encoding == 'feasible' else ('p' if encoding == 'onehot_penalty' else 'xy')}-c{h}"
    else:
        n = cities
        xy, D = coords_distances(n, seed)
    D = D * float(cost_scale)
    _check_tour_memory(n)
    S = FeasibleSpace(n)
    L = tour_lengths(D, S.T)
    if squared:
        L = L**2
    Lopt = float(L.min())
    if custom.get("roads") is not None and Lopt / float(cost_scale) > n:  # the best tour needs a missing road
        raise ValueError("no closed tour visits every city using only the roads given; add roads")
    opt = np.isclose(L, Lopt)
    p1 = L <= 1.01 * Lopt + 1e-12
    meta = {"cities": n, "seed": seed, "encoding": encoding, "L_opt": Lopt, "F": S.F, "coords": xy.tolist(),
            "cost_scale": float(cost_scale), **custom}  # fmt: skip
    labels = lambda k: "0-" + "-".join(map(str, S.T[k].tolist())) if k < S.F else str(k)  # noqa: E731
    if encoding == "feasible":
        HC = Diagonal("HC", L, generic=True)
        HC.gfp_fn = lambda p, draw: np.diag(S.int_lengths(draw, p, squared).astype(np.float64))
        psi0 = np.full(S.F, S.F**-0.5, dtype=complex)
        prob = Problem(
            name=name or f"tsp{n}f-s{seed}" + (f"-x{cost_scale:g}" if cost_scale != 1 else ""),
            kind="feasible",
            d=S.F,
            H=HC,
            psi0=psi0,
            mixer=hm_generator(S),
            pools=feasible_pools(S),
            default_pool="city",
            E0=Lopt,
            metrics_fn=_tsp_metrics(L, opt, p1, None, Lopt),
            target_fn=lambda m: m.get("p1", 0) >= target_p1 - 1e-6,  # P_1% = 0.5 is computed as 0.4999999999
            labels_fn=labels,
            dla={"space": "feasible", "structure": f"tsp-feasible-{n}{'-sq' if squared else ''}", "R": S.R},
            tags={"tsp"},
            meta=meta,
        )
        prob.space = S
        prob.L = L
        prob.D = D  # the cost matrix (for the hardware circuit of the cost layer, problems/tsp_circuits.py)
        prob.meta["qubits_hw"] = S.m * S.m + 1  # the circuit a quantum computer runs: one-hot wires + 1 ancilla

        def _hw_cnots(ops, _p=prob):
            from hpcqc.problems.tsp_circuits import circuit_cnots

            return circuit_cnots(_p, ops)

        prob.circuit_cnots = _hw_cnots
        return prob
    if encoding in ("onehot_penalty", "onehot_ring_xy"):
        lam = float(n if penalty is None else penalty)
        N = S.m * S.m
        H, offset = onehot_hamiltonian(S, D, lam)
        H.sentence_fn = lambda p, draw: onehot_sentence(S, p, draw)
        emb = S.embed()
        diag_full = H.diag + offset
        prob_E0 = float(diag_full[emb].min())
        np.arange(1 << N)
        if encoding == "onehot_penalty":
            psi0 = np.full(1 << N, 2 ** (-N / 2), dtype=complex)
            mixer = P.sum_x(N)
        else:
            # ring-XY start: uniform superposition of the feasible one-hot states (Dicke-like, valid)
            psi0 = np.zeros(1 << N, dtype=complex)
            psi0[emb] = S.F**-0.5
            mixer = onehot_ring_xy_mixer(S)
        pools = P.qubit_pools(N)
        pools["hamming_weight"] = lambda: hamming_weight_pool(S)
        pools["hw_rect"] = lambda: hamming_weight_ops(S)
        pools["hw_chain"] = lambda: hamming_weight_ops(S, adjacent_only=True)
        pools["ring_xy"] = lambda: [onehot_ring_xy_mixer(S)]
        Hd = H
        prob = Problem(
            name=name or f"tsp{n}{'p' if encoding == 'onehot_penalty' else 'xy'}-s{seed}",
            kind="qubit",
            d=1 << N,
            n=N,
            H=Hd,
            psi0=psi0,
            mixer=mixer,
            pools=pools,
            default_pool="multi_qubit",
            E0=prob_E0 - offset,
            metrics_fn=_tsp_metrics(L, opt, p1, emb, Lopt),
            target_fn=lambda m: m.get("p1", 0) >= target_p1 - 1e-6,  # P_1% = 0.5 is computed as 0.4999999999
            labels_fn=lambda bb: format(bb, f"0{N}b"),
            dla={"space": "full", "structure": f"tsp-onehot-{n}"},
            # feasible_start: psi0 lies in the feasible subspace (needed by Hamming-weight-preserving pools)
            tags={"tsp", "onehot"} | ({"feasible_start"} if encoding == "onehot_ring_xy" else set()),
            meta={**meta, "penalty": lam, "offset": offset, "qubits": N},
        )
        # separate parts for constraint-aware methods (FALQON-C: circuit on the cost, feedback on cost + penalty)
        Hcost, off_c = onehot_hamiltonian(S, D, 0.0)
        Hcost.name = "Hcost"
        Hcost.sentence_fn = lambda p, draw: onehot_sentence(S, p, draw, cost_only=True)
        Hpen, off_p = onehot_hamiltonian(S, np.zeros_like(D), 1.0)
        Hpen.name = "Hpen"
        prob.parts = {"cost": Hcost, "penalty": Hpen, "penalty_weight": lam, "offsets": (off_c, off_p)}
        prob.space = S
        prob.embed = emb
        prob.L = L  # tour lengths over the feasible tours (live GUI view)
        prob.offset = offset
        prob.L = L
        return prob
    if encoding == "onehot_full":
        return full_problem(n, seed, penalty if penalty is not None else float(n))
    raise ValueError(encoding)


# ---------------------------------------------------------------- one-hot qubit encoding (fixed city 0)



def _custom_matrix(cities, encoding, seed, name, coords, dist, roads):
    """Cost matrix of a TSP with your own costs and/or only some connections (the GUI builder):
    (n, xy, D, name, extra meta). Same normalisation as the default: the largest road cost is 1."""
    import hashlib

    if coords is not None:
        xy = np.asarray(coords, dtype=float).reshape(-1, 2)
        n = len(xy)
    elif dist is not None:
        n = len(dist)
        ang = 2 * np.pi * np.arange(n) / n
        xy = np.stack([0.5 + 0.42 * np.cos(ang), 0.5 + 0.42 * np.sin(ang)], 1)  # only for drawing
    else:
        n = cities
        xy, _ = coords_distances(n, seed)
    if n < 3:
        raise ValueError("a TSP needs at least 3 cities")
    if dist is not None:
        D = np.asarray(dist, dtype=float)
        if D.shape != (n, n):
            raise ValueError(f"dist must be {n} x {n} (one row and column per city), not {D.shape}")
        if not np.allclose(D, D.T) or (D < 0).any() or np.abs(np.diag(D)).max() > 0:
            raise ValueError("dist must be symmetric, >= 0, with zeros on the diagonal")
    else:
        D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
    use = np.ones((n, n), bool)
    if roads is not None:
        use = np.zeros((n, n), bool)
        for a, b in roads:
            a, b = int(a), int(b)
            if not (0 <= a < n and 0 <= b < n) or a == b:
                raise ValueError(f"road {a}-{b} does not join two of the {n} cities")
            use[a, b] = use[b, a] = True
    off = use & ~np.eye(n, dtype=bool)
    if not off.any() or D[off].max() <= 0:
        raise ValueError("the connections must have positive costs")
    D = D / D[off].max()
    D[~use] = n + 1.0
    np.fill_diagonal(D, 0.0)
    key = np.round(D, 6).tobytes() + np.round(xy, 4).tobytes()
    if name is None:
        enc = "f" if encoding == "feasible" else ("p" if encoding == "onehot_penalty" else "xy")
        name = f"tsp{n}{enc}-{'r' if roads is not None else 'd'}{hashlib.sha1(key).hexdigest()[:6]}"
    extra = {"roads": [[int(a), int(b)] for a, b in roads] if roads is not None else None,
             "custom_costs": dist is not None, "D": np.round(D, 4).tolist()}  # fmt: skip
    return n, xy, D, name, extra

def onehot_qubo(S: FeasibleSpace, D, lam):
    """QUBO over x_(u,i) (wires S.wire(u,i)); returns (Q dict {(a,b): c} with a<=b, constant)."""
    Q = defaultdict(float)
    const = 0.0
    m, n = S.m, S.n
    for u in S.cities:
        Q[(S.wire(u, 1), S.wire(u, 1))] += D[0, u]
        Q[(S.wire(u, m), S.wire(u, m))] += D[u, 0]
    for i in range(1, m):
        for u in S.cities:
            for v in S.cities:
                if u != v:
                    a, b = S.wire(u, i), S.wire(v, i + 1)
                    Q[(min(a, b), max(a, b))] += D[u, v]
    # penalties lam (1 - sum x)^2 = lam (1 - 2 sum x + sum x + 2 sum_{a<b} x_a x_b)
    groups = [[S.wire(u, i) for i in range(1, n)] for u in S.cities] + [
        [S.wire(u, i) for u in S.cities] for i in range(1, n)
    ]
    for g in groups:
        const += lam
        for a in g:
            Q[(a, a)] += -lam
        for a, b in itertools.combinations(g, 2):
            Q[(min(a, b), max(a, b))] += 2 * lam
    return Q, const


def qubo_to_ising_terms(Q, const, N):
    """x = (1 - Z)/2. Returns (list of (c, 0, zmask)), offset."""
    h = defaultdict(float)
    J = defaultdict(float)
    off = const
    for (a, b), q in Q.items():
        if a == b:
            off += q / 2
            h[a] -= q / 2
        else:
            off += q / 4
            h[a] -= q / 4
            h[b] -= q / 4
            J[(a, b)] += q / 4
    terms = [(c, 0, wire_bit(a, N)) for a, c in h.items() if abs(c) > 1e-15]
    terms += [(c, 0, wire_bit(a, N) | wire_bit(b, N)) for (a, b), c in J.items() if abs(c) > 1e-15]
    return terms, off


def onehot_hamiltonian(S, D, lam):
    N = S.m * S.m
    Q, const = onehot_qubo(S, D, lam)
    terms, off = qubo_to_ising_terms(Q, const, N)
    return PauliSum("HC", N, terms, generic=True), off


def onehot_sentence(S, p, draw, cost_only=False):
    """Exact GF(p) Ising sentence with generic integer distances and penalty (structure preserved).
    cost_only: the tour-length part alone (penalty weight 0), the circuit Hamiltonian of FALQON-C."""
    from hpcqc.dla.pauli import Sentence

    Dint = int_distances(S.n, draw, p)
    lam = 0 if cost_only else int(generic_ints(1, draw, p, salt=7)[0])
    Q, const = onehot_qubo(S, Dint, lam)
    inv2, inv4 = pow(2, p - 2, p), pow(4, p - 2, p)
    N = S.m * S.m
    acc = defaultdict(int)
    for (a, b), q in Q.items():
        q = int(q) % p
        if a == b:
            acc[(0, wire_bit(a, N))] -= q * inv2
        else:
            acc[(0, wire_bit(a, N))] -= q * inv4
            acc[(0, wire_bit(b, N))] -= q * inv4
            acc[(0, wire_bit(a, N) | wire_bit(b, N))] += q * inv4
    return Sentence.from_terms([(c % p, x, z) for (x, z), c in acc.items()], p)


def onehot_ring_xy_mixer(S):
    """Ring XY mixer on the fixed-city encoding: (XX+YY)/2 between cyclically adjacent positions of each city
    and cyclically adjacent cities at each position.
    NOTE (spec T8): this mixer does NOT preserve one-hot feasibility; it conserves only the total Hamming weight.
    """
    pairs = set()
    m = S.m
    for u in S.cities:
        for i in range(1, m + 1):
            j = i % m + 1
            if i != j:
                pairs.add(tuple(sorted((S.wire(u, i), S.wire(u, j)))))
    for i in range(1, m + 1):
        for k, u in enumerate(S.cities):
            v = S.cities[(k + 1) % m]
            if u != v:
                pairs.add(tuple(sorted((S.wire(u, i), S.wire(v, i)))))
    return P.ring_xy(m * m, sorted(pairs))


def rectangle_masks(S, u, v, i, j):
    N = S.m * S.m
    a, b = wire_bit(S.wire(u, i), N), wire_bit(S.wire(v, j), N)
    c, d = wire_bit(S.wire(u, j), N), wire_bit(S.wire(v, i), N)
    return a | b, c | d


def hamming_weight_pool(S):
    """AHWO-QAOA candidate set (Hao 2026, arXiv:2601.01516) on the fixed one-hot encoding: operators that
    commute with every row and column Hamming-weight operator. Two-qubit exchanges always change a row or
    a column weight, so the surviving operators are the 4-qubit rectangle exchanges
        |1_ui 1_vj 0_uj 0_vi>  <->  |0_ui 0_vj 1_uj 1_vi>,
    real (sigma+ sigma+ sigma- sigma- + h.c.) and imaginary (i(... - h.c.)) parts. In the feasible subspace the
    real part is exactly G_{uv,ij}. `TODO(verify)`: the exact AHWO pool of the paper (see reports/STATUS.md).
    """
    import scipy.sparse as sp

    N = S.m * S.m
    d = 1 << N
    b = np.arange(d, dtype=np.int64)
    out = []
    for u, v in itertools.combinations(S.cities, 2):
        for i, j in itertools.combinations(range(1, S.n), 2):
            on, off = rectangle_masks(S, u, v, i, j)
            src = ((b & on) == on) & ((b & off) == 0)
            dst = ((b & off) == off) & ((b & on) == 0)
            perm = b.copy()
            perm[src] = b[src] ^ (on | off)
            perm[dst] = b[dst] ^ (on | off)
            mask = src | dst
            out.append(PermInvolution(f"Gq({u},{v},{i},{j})", perm, mask, meta={"type": "rect"}))
            rows = np.concatenate([perm[src], b[src]])
            cols = np.concatenate([b[src], perm[src]])
            vals = np.concatenate([np.ones(src.sum()), -np.ones(src.sum())])
            A = sp.csr_matrix((vals, (rows, cols)), shape=(d, d))
            out.append(Antisym(f"Gqi({u},{v},{i},{j})", A, n=N, meta={"type": "rect_imag"}))
    for g in out:
        g.n = N
    return out


def hamming_weight_ops(S, adjacent_only=False):
    """Hamming Weight Operators of Hao et al. 2026 (Eq. 9) for the one-hot TSP constraints (every city once,
    every position once): M = sigma+ sigma+ sigma- sigma- + h.c. on the rectangle (u,i), (v,j), (u,j), (v,i), i.e.
    |1_ui 1_vj 0_uj 0_vi> <-> |0_ui 0_vj 1_uj 1_vi> (swap the cities at positions i and j), real part only, as in
    the paper. adjacent_only: positions j = i + 1 only, a sparse set that still connects all tours (adjacent
    transpositions generate the symmetric group): our analogue of the paper's sparse connected chain (App. A),
    which is constructed for a single weighted constraint."""
    N = S.m * S.m
    d = 1 << N
    b = np.arange(d, dtype=np.int64)
    out = []
    for u, v in itertools.combinations(S.cities, 2):
        for i, j in itertools.combinations(range(1, S.n), 2):
            if adjacent_only and j != i + 1:
                continue
            on, off = rectangle_masks(S, u, v, i, j)
            src = ((b & on) == on) & ((b & off) == 0)
            dst = ((b & off) == off) & ((b & on) == 0)
            perm = b.copy()
            perm[src] = b[src] ^ (on | off)
            perm[dst] = b[dst] ^ (on | off)
            g = PermInvolution(f"M({u},{v},{i},{j})", perm, src | dst, meta={"type": "hw"})
            g.n = N
            g.support = tuple(sorted(S.wire(c, k) for c in (u, v) for k in (i, j)))
            out.append(g)
    return out


# ---------------------------------------------------------------- full one-hot encoding (n^2 qubits, no fixed city)


def full_qubo(D, penalty_weight):
    """QUBO over n^2 variables (city, pos): cyclic tour cost + row/column one-hot penalties."""
    n = len(D)
    Q = defaultdict(float)
    var_to_index, index_to_var = {}, {}
    k = 0
    for city in range(n):
        for pos in range(n):
            var_to_index[(city, pos)] = k
            index_to_var[k] = (city, pos)
            k += 1
    for c1 in range(n):
        for c2 in range(n):
            if c1 != c2:
                w = D[c1][c2]
                for pos in range(n):
                    Q[((c1, pos), (c2, (pos + 1) % n))] += w
    for city in range(n):
        for pos in range(n):
            Q[((city, pos), (city, pos))] += penalty_weight - 2 * penalty_weight
        for p1 in range(n):
            for p2 in range(p1 + 1, n):
                Q[((city, p1), (city, p2))] += 2 * penalty_weight
    for pos in range(n):
        for city in range(n):
            Q[((city, pos), (city, pos))] += penalty_weight - 2 * penalty_weight
        for c1 in range(n):
            for c2 in range(c1 + 1, n):
                Q[((c1, pos), (c2, pos))] += 2 * penalty_weight
    return Q, index_to_var, var_to_index


def full_ising(Q, var_to_index, penalty_weight, n_cities):
    """QUBO -> Ising (x = (1 - Z)/2) as (PauliSum, offset)."""
    N = n_cities * n_cities
    h = defaultdict(float)
    J = defaultdict(float)
    off = 2 * n_cities * penalty_weight
    for (v1, v2), q in Q.items():
        a, b = var_to_index[v1], var_to_index[v2]
        if a == b:
            h[a] -= q / 2
            off += q / 2
        else:
            J[(a, b)] += q / 4
            h[a] -= q / 4
            h[b] -= q / 4
            off += q / 4
    terms = [(c, 0, wire_bit(a, N)) for a, c in h.items()]
    terms += [(c, 0, wire_bit(a, N) | wire_bit(b, N)) for (a, b), c in J.items()]
    return PauliSum("HC", N, terms, generic=True), off


def full_constrained_xy_mixer(n_cities, var_to_index):
    """(XX+YY)/2 between all positions of a city and all cities of a position. It does NOT preserve one-hot
    feasibility (spec T8): only the total Hamming weight is conserved, so probability leaks to invalid states."""
    pairs = []
    for city in range(n_cities):
        for p1 in range(n_cities):
            for p2 in range(p1 + 1, n_cities):
                pairs.append((var_to_index[(city, p1)], var_to_index[(city, p2)]))
    for pos in range(n_cities):
        for c1 in range(n_cities):
            for c2 in range(c1 + 1, n_cities):
                pairs.append((var_to_index[(c1, pos)], var_to_index[(c2, pos)]))
    g = P.ring_xy(n_cities * n_cities, pairs)
    g.name = "constrainedXY"
    return g


def full_ring_mixer(n_cities, var_to_index):
    """(XX+YY)/2 between cyclically adjacent positions of each city and cyclically adjacent cities at each
    position. It does NOT preserve the one-hot constraints (spec T8): only the total Hamming weight is conserved
    (the leak is measured in test T8)."""
    pairs = []
    for city in range(n_cities):
        for pos in range(n_cities):
            pairs.append((var_to_index[(city, pos)], var_to_index[(city, (pos + 1) % n_cities)]))
    for pos in range(n_cities):
        for city in range(n_cities):
            pairs.append((var_to_index[(city, pos)], var_to_index[((city + 1) % n_cities, pos)]))
    g = P.ring_xy(n_cities * n_cities, pairs)
    g.name = "ringXY"
    return g


def onehot_to_tour(bitstring, n_cities):
    """Bitstring (index city*n + pos) -> tour; invalid positions are filled with unused cities."""
    tour = [None] * n_cities
    for i, bit in enumerate(bitstring):
        if bit == "1":
            tour[i % n_cities] = i // n_cities
    for pos in range(n_cities):
        if tour[pos] is None:
            used = set(c for c in tour if c is not None)
            tour[pos] = next(c for c in range(n_cities) if c not in used)
    return tour


def tour_to_onehot(tour, n_cities):
    bits = ["0"] * (n_cities * n_cities)
    for pos, city in enumerate(tour):
        bits[city * n_cities + pos] = "1"
    return "".join(bits)


def full_valid_states(n_cities):
    n_cities * n_cities
    out = []
    for t in itertools.permutations(range(n_cities)):
        out.append(int(tour_to_onehot(t, n_cities), 2))
    return np.array(out)


def greedy_tour(D, start=0):
    n = len(D)
    tour, left = [start], set(range(n)) - {start}
    while left:
        nxt = min(left, key=lambda c: D[tour[-1]][c])
        tour.append(nxt)
        left.remove(nxt)
    return tour


def tour_cost(D, tour):
    return float(sum(D[tour[i]][tour[(i + 1) % len(tour)]] for i in range(len(tour))))


def full_problem(n, seed, penalty):
    _, D = coords_distances(n, seed)
    Q, _, v2i = full_qubo(D, penalty)
    H, off = full_ising(Q, v2i, penalty, n)
    N = n * n
    valid = full_valid_states(n)
    tours = list(itertools.permutations(range(n)))
    L = np.array([tour_cost(D, t) for t in tours])
    Lopt = float(L.min())
    psi0 = np.full(1 << N, 2 ** (-N / 2), dtype=complex)
    prob = Problem(
        name=f"tsp{n}full-s{seed}",
        kind="qubit",
        d=1 << N,
        n=N,
        H=H,
        psi0=psi0,
        mixer=full_ring_mixer(n, v2i),
        pools={
            **P.qubit_pools(N),
            "ring_xy": lambda: [full_ring_mixer(n, v2i)],
            "constrained_xy": lambda: [full_constrained_xy_mixer(n, v2i)],
        },
        default_pool="x_mixer",
        E0=float(np.min(H.diag[valid])),
        metrics_fn=_tsp_metrics(L, np.isclose(L, Lopt), L <= 1.01 * Lopt, valid, Lopt),
        labels_fn=lambda bb: format(bb, f"0{N}b"),
        tags={"tsp", "onehot_full"},
        meta={"cities": n, "seed": seed, "penalty": penalty, "offset": off, "L_opt": Lopt},
    )
    prob.var_to_index = v2i
    prob.offset = off
    prob.valid = valid
    return prob
