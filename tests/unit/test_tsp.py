"""T2, T3, T7, T8: TSP encodings."""

import itertools

import numpy as np

from hpcqc.core.conventions import wire_bit
from hpcqc.core.generators import PermInvolution
from hpcqc.core.ir import Op
from hpcqc.problems import make_problem
from hpcqc.problems import tsp as T
from hpcqc.sim import numpy_sv as sv


def qubit_swap_perm(S, pairs_of_wires):
    """Permutation of all qubit basis states that swaps the listed wire pairs (a real SWAP product)."""
    N = S.m * S.m
    b = np.arange(1 << N)
    out = b.copy()
    for a, c in pairs_of_wires:
        ba, bc = wire_bit(a, N), wire_bit(c, N)
        x = ((out & ba) != 0) != ((out & bc) != 0)
        out = np.where(x, out ^ (ba | bc), out)
    return out


def test_T3_swap_properties():
    for n in (4, 5):
        pr = make_problem({"type": "tsp", "cities": n, "encoding": "feasible", "seed": 9100})
        S = pr.space
        R = S.R
        city, pos = pr.pool("city"), pr.pool("pos")
        for g in city + pos:
            assert np.array_equal(g.perm[g.perm], np.arange(S.F))
        for g in city:
            assert np.array_equal(g.perm[R], R[g.perm])
        for g in pos:
            i, j = g.meta["ij"]
            h = next(x for x in pos if set(x.meta["ij"]) == {n - i, n - j})
            assert np.array_equal(R[g.perm[R]], h.perm)
        HM = pr.mixer.dense()
        assert np.allclose(HM, sum(g.dense() for g in city))
        assert np.allclose(HM, sum(g.dense() for g in pos))
        assert np.allclose(pr.L[R], pr.L)


def test_T7_fixed_city_optimum():
    for n in (3, 4, 5):
        xy, D = T.coords_distances(n, 9100 + n)
        S = T.FeasibleSpace(n)
        fixed = T.tour_lengths(D, S.tours).min()
        free = min(sum(D[t[k], t[(k + 1) % n]] for k in range(n)) for t in itertools.permutations(range(n)))
        assert abs(fixed - free) < 1e-12


def test_T2_feasible_equals_qubit():
    rng = np.random.default_rng(5)
    for n in (3, 4):
        pf = make_problem({"type": "tsp", "cities": n, "encoding": "feasible", "seed": 9100})
        pq = make_problem({"type": "tsp", "cities": n, "encoding": "onehot_penalty", "seed": 9100})
        S = pf.space
        emb = S.embed()
        # qubit versions: city swap = swap rows u, v; position swap = swap columns i, j
        cq, pq_ = [], []
        for g in pf.pool("city"):
            u, v = g.meta["uv"]
            cq.append(PermInvolution(g.name, qubit_swap_perm(S, [(S.wire(u, i), S.wire(v, i)) for i in range(1, n)])))
        for g in pf.pool("pos"):
            i, j = g.meta["ij"]
            pq_.append(PermInvolution(g.name, qubit_swap_perm(S, [(S.wire(u, i), S.wire(u, j)) for u in S.cities])))
        psi0q = np.zeros(pq.d, complex)
        psi0q[emb] = S.F**-0.5
        for poolf, poolq in ((pf.pool("city"), cq), (pf.pool("pos"), pq_)):
            for _ in range(10):
                k = rng.integers(len(poolf), size=4)
                x = rng.normal(size=8)
                opsf, opsq = [], []
                for l, j in enumerate(k):
                    opsf += [Op(pf.H, 2 * l), Op(poolf[j], 2 * l + 1)]
                    opsq += [Op(pq.H, 2 * l), Op(poolq[j], 2 * l + 1)]
                # cost layer: qubit H on feasible states = L - offset (penalties vanish): same phases up to global
                psf = sv.run(opsf, x, pf.psi0)
                psq = sv.run(opsq, x, psi0q)
                assert np.allclose(np.abs(psq[emb]) ** 2, np.abs(psf) ** 2, atol=1e-9)
                assert abs(np.sum(np.abs(psq[emb]) ** 2) - 1) < 1e-9


def test_T8_ring_mixer_leaks():
    pr = make_problem({"type": "tsp", "cities": 3, "encoding": "onehot_full", "seed": 9100})
    M = pr.pool("ring_xy")[0]
    psi = np.zeros(pr.d, complex)
    psi[pr.valid[0]] = 1
    out = M.expm(0.5, psi)
    p_valid = float(np.sum(np.abs(out[pr.valid]) ** 2))
    assert abs(p_valid - 0.17) <= 0.01, p_valid
    # sum of elementary swaps G (rectangle exchanges) keeps feasibility exactly
    import scipy.sparse as sp

    from hpcqc.core.generators import SparseHermitian

    n = 3
    v2i = pr.var_to_index
    N = n * n
    b = np.arange(1 << N)
    rows, cols = [], []
    for u, v in itertools.combinations(range(n), 2):
        for i, j in itertools.combinations(range(n), 2):
            on = wire_bit(v2i[(u, i)], N) | wire_bit(v2i[(v, j)], N)
            off = wire_bit(v2i[(u, j)], N) | wire_bit(v2i[(v, i)], N)
            src = ((b & on) == on) & ((b & off) == 0)
            dst = b[src] ^ (on | off)
            rows += [dst, b[src]]
            cols += [b[src], dst]
    G = SparseHermitian(
        "sumG",
        sp.csr_matrix(
            (np.ones(sum(len(r) for r in rows)), (np.concatenate(rows), np.concatenate(cols))), shape=(1 << N, 1 << N)
        ),
    )
    out = G.expm(0.5, psi)
    assert abs(np.sum(np.abs(out[pr.valid]) ** 2) - 1) < 1e-12


def test_vectorised_tour_tables_equal_the_definitions():
    """FeasibleSpace builds its permutation tables by lexicographic ranking; they must equal the tables built
    from the definitions (swap the cities / positions in every tour and look the result up)."""
    for n in (3, 4, 5, 6):
        S = T.FeasibleSpace(n)
        idx = {t: k for k, t in enumerate(S.tours)}
        assert list(S.R) == [idx[tuple(reversed(t))] for t in S.tours]
        for u, v in itertools.combinations(S.cities, 2):
            sw = {u: v, v: u}
            assert list(S.city_swap(u, v)) == [idx[tuple(sw.get(c, c) for c in t)] for t in S.tours]
        for i, j in itertools.combinations(range(1, n), 2):
            want = []
            for t in S.tours:
                s = list(t)
                s[i - 1], s[j - 1] = s[j - 1], s[i - 1]
                want.append(idx[tuple(s)])
            assert list(S.pos_swap(i, j)) == want
            for u, v in itertools.combinations(S.cities, 2):
                perm, mask = S.elem_swap(u, v, i, j)
                for k, t in enumerate(S.tours):
                    hit = {t[i - 1], t[j - 1]} == {u, v}
                    assert mask[k] == hit and perm[k] == (want[k] if hit else k)
