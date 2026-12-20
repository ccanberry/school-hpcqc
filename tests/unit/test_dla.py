"""T4, T5, T6, T19, N3, N4, N5, N6, N8, N9: exact DLA."""

import os
import re
import time

import numpy as np
import pytest

from hpcqc.core.conventions import P_SECOND
from hpcqc.dla import AlgebraTracker, dla_of
from hpcqc.dla.gfp import LieClosure, closure_dim, to_gfp
from hpcqc.dla.pauli import Sentence, SentenceClosure, commutator, pauli_dense, sentence_dense, string_closure
from hpcqc.paths import ROOT  # noqa: E402
from hpcqc.problems import make_problem
from hpcqc.problems import pools as P

ROOT = str(ROOT)


def tsp(n, **kw):
    return make_problem({"type": "tsp", "cities": n, "encoding": "feasible", "seed": 9100, **kw})


@pytest.mark.parametrize("n,hm,pos,sym,anti", [(4, 18, 36, 9, 9), (5, 145, 576, 79, 67)])
def test_T4_tsp(n, hm, pos, sym, anti):
    p = tsp(n)
    r = dla_of(p, [p.H, p.mixer], draws=(0, 1))
    assert r["dim"] == hm and r["status"] in ("exact", "saturated")
    assert r["dim_sector_Rp"] == sym and r["dim_sector_Rm"] == anti
    assert dla_of(p, [p.H] + p.pool("city"))["dim"] == hm
    for pool in ("pos", "adj", "G_all"):
        assert dla_of(p, [p.H] + p.pool(pool))["dim"] == pos
    assert dla_of(p, p.pool("G_all"))["dim"] == {4: 15, 5: 276}[n]
    assert dla_of(p, p.pool("pos"))["dim"] == {4: 4, 5: 12}[n]
    r2 = dla_of(p, [p.H, p.mixer], primes=(P_SECOND,))
    assert r2["dim"] == hm


def test_T4_tsp3_and_squared():
    p = tsp(3)
    for gens in ([p.H, p.mixer], [p.H] + p.pool("city"), [p.H] + p.pool("pos")):
        assert dla_of(p, gens)["dim"] == 2
    p = tsp(5, squared=True)
    r = dla_of(p, [p.H, p.mixer])
    assert (r["dim"], r["dim_sector_Rp"], r["dim_sector_Rm"]) == (287, 144, 144)


def test_T4_ring_path():
    for n in (4, 5, 6, 7, 8):
        pr = make_problem({"type": "ring", "n": n})
        assert dla_of(pr, [pr.H, P.sum_x(n)])["dim"] == 3 * n - 1
    for n in (4, 5, 6):
        pr = make_problem({"type": "ring", "n": n, "weighted": True})
        assert dla_of(pr, [pr.H, P.sum_x(n)])["dim"] == 2 * n * (2 * n - 1)
        assert dla_of(pr, [pr.H] + P.x_single(n))["dim"] == 2 * n * (2 * n - 1)
        pp = make_problem({"type": "path", "n": n})
        assert dla_of(pp, [pp.H, P.sum_x(n)])["dim"] == n * n
        assert dla_of(pp, [pp.H] + P.x_single(n))["dim"] == n * (2 * n - 1)
        pw = make_problem({"type": "path", "n": n, "weighted": True})
        assert dla_of(pw, [pw.H, P.sum_x(n)])["dim"] == n * (2 * n - 1)
    pr = make_problem({"type": "ring", "n": 6})
    assert [dla_of(pr, [pr.H] + P.x_single(6)[:k])["dim"] for k in range(1, 7)] == [5, 16, 29, 46, 66, 132]
    pr = make_problem({"type": "ring", "n": 6, "weighted": True})
    assert [dla_of(pr, [pr.H] + P.x_single(6)[:k])["dim"] for k in range(1, 7)] == [7, 16, 29, 46, 66, 132]
    pp = make_problem({"type": "path", "n": 6})
    assert [dla_of(pp, [pp.H] + P.x_single(6)[:k])["dim"] for k in range(1, 7)] == [4, 11, 22, 37, 55, 66]


def test_T4_maxcut6_unweighted_and_growth():
    for seed, u in ((1000, 176), (1001, 63)):
        pu = make_problem({"type": "maxcut", "n": 6, "weighted": False, "seed": seed})
        assert dla_of(pu, [pu.H, P.sum_x(6)])["dim"] == u
    pw = make_problem({"type": "maxcut", "n": 6, "weighted": True, "seed": 1000})
    adds = [P.single(6, "X0"), P.single(6, "Y1Z2"), P.single(6, "Y3"), P.single(6, "X4X5")]
    t = AlgebraTracker(pw, time_cap_s=None, hint_gens=[pw.H] + adds)
    t.add("HC", pw.H)
    dims = [t.add(g.name, g)["dim"] for g in adds]
    assert dims == [13, 61, 253, 511]


@pytest.mark.slow
def test_T4_maxcut6_weighted():
    for seed, w in ((1000, 2046), (1001, 1056)):
        pw = make_problem({"type": "maxcut", "n": 6, "weighted": True, "seed": seed})
        assert dla_of(pw, [pw.H, P.sum_x(6)], draws=(0, 1))["dim"] == w


def test_T4_molecules_sector():
    for name, (whole, singles, doubles) in (("h2", (6, 2, 1)), ("h4", (630, 12, 153)), ("lih", (300, 20, 136))):
        pr = make_problem({"preset": name})
        pool = pr.pool("fermionic")
        S = [g for g in pool if g.name.startswith("s")]
        D = [g for g in pool if g.name.startswith("d")]
        assert dla_of(pr, pool, spaces=("sector",))["dim"] == whole
        assert dla_of(pr, S, spaces=("sector",))["dim"] == singles
        assert dla_of(pr, D, spaces=("sector",))["dim"] == doubles


def test_N5_qubit_pool_block():
    pr = make_problem({"preset": "h4"})
    r = dla_of(pr, pr.pool("qubit"))
    assert r["dim"] == 8064 and r["block_size"] == 64 and r["dim_block"] == 2016


@pytest.mark.slow
def test_N5_lih_qubit_pool_block():
    pr = make_problem({"preset": "lih"})
    r = dla_of(pr, pr.pool("qubit"), dim_cap=None)  # 130560 > the default cap of 20000
    assert r["dim"] == 130560 and r["block_size"] == 256 and r["dim_block"] == 32640


def test_T5_no_float_closure_in_harness():
    bad, scanned = [], 0
    for dp, _, fs in os.walk(os.path.join(ROOT, "src", "hpcqc")):
        scanned += len(fs)
        for f in fs:
            if not f.endswith(".py") or f == "legacy_float.py":
                continue
            src = open(os.path.join(dp, f)).read()
            if re.search(r"lie_closure\(|_compute_dla_dim|import legacy_float|from hpcqc.dla.legacy_float", src):
                if f not in ("report.py",):
                    bad.append(f)
    assert scanned > 50, "the package source was not found: this check would pass vacuously"
    assert not bad, bad
    # ill-conditioned distances: one city almost on top of another -> still 145 (generic integer weights)
    p = tsp(5)
    assert dla_of(p, [p.H, p.mixer])["dim"] == 145


def test_T6_two_qubit_sanity():
    pr = make_problem({"type": "ring", "n": 2})
    X1, X2, ZZ = P.single(2, "X0"), P.single(2, "X1"), P.single(2, "Z0Z1")
    assert dla_of(pr, [X1, ZZ])["dim"] == 3
    assert dla_of(pr, [X1, X2, ZZ])["dim"] == 6
    assert dla_of(pr, [P.sum_x(2), ZZ])["dim"] == 4


def test_T19_symbolic_equals_dense():
    pr = make_problem({"preset": "h4"})
    pool = pr.pool("qubit")
    rng = np.random.default_rng(0)
    for _ in range(6):
        k = int(rng.integers(2, 8))
        sub = [pool[i] for i in rng.choice(len(pool), k, replace=False)]
        S, _ = string_closure([g.strings()[0] for g in sub])
        dense, _ = closure_dim([g.gfp() for g in sub])
        assert len(S) == dense
    h2 = make_problem({"preset": "h2"})
    pool = h2.pool("qubit")
    S, _ = string_closure([g.strings()[0] for g in pool])
    assert len(S) == closure_dim([g.gfp() for g in pool])[0]


def test_N3_incremental_equals_scratch_with_removals():
    rng = np.random.default_rng(1)
    p = tsp(5)
    gens = [p.H] + p.pool("pos") + p.pool("city")
    for _ in range(5):
        order = [0] + list(rng.permutation(np.arange(1, len(gens))))[:5]
        C = LieClosure(p.d)
        for k, i in enumerate(order):
            C.add_generator(gens[i].gfp())
            assert C.dim == closure_dim([gens[j].gfp() for j in order[: k + 1]])[0]
    t = AlgebraTracker(p, time_cap_s=None, hint_gens=gens)
    names = [f"g{i}" for i in range(len(gens))]
    for nm, g in zip(names[:4], gens[:4]):
        t.add(nm, g)
    r = t.remove(names[2])
    assert r["dim"] == closure_dim([gens[i].gfp() for i in (0, 1, 3)])[0]


def test_N4_sentences_and_phase_table():
    n = 3
    rng = np.random.default_rng(2)
    p = 16777213
    from hpcqc.dla.gfp import sqrt_minus_one

    io = sqrt_minus_one(p)
    for x1 in range(4):
        for z1 in range(4):
            for x2 in range(4):
                for z2 in range(4):
                    A = Sentence([x1], [z1], [1])
                    B = Sentence([x2], [z2], [1])
                    C = commutator(A, B, p, io, 2)
                    Md = pauli_dense(x1, z1, 2) @ pauli_dense(x2, z2, 2) - pauli_dense(x2, z2, 2) @ pauli_dense(
                        x1, z1, 2
                    )
                    Mc = sentence_dense(C, 2, p) if len(C) else np.zeros((4, 4))
                    Md_gfp = to_gfp(Md, p)
                    assert np.array_equal(Mc % p, Md_gfp)
    for _ in range(5):
        sents = []
        for _ in range(3):
            k = 3
            xs, zs = rng.integers(0, 8, k), rng.integers(0, 8, k)
            sents.append(
                Sentence.from_terms(
                    [(int(c), int(x), int(z)) for c, x, z in zip(rng.integers(1, p, k), xs, zs) if x or z], p
                )
            )
        SC = SentenceClosure(n, p)
        for s in sents:
            SC.add_generator(s)
        dense, _ = closure_dim([sentence_dense(s, n, p) for s in sents])
        assert SC.dim == dense


def test_N6_guard_timeout():
    pr = make_problem({"preset": "maxcut8"})
    t = AlgebraTracker(pr, time_cap_s=2, worker=True, hint_gens=[pr.H, pr.mixer])
    t0 = time.time()
    t.add("HC", pr.H)
    r = t.add("sumX", pr.mixer)
    assert time.time() - t0 < 6
    assert r["status"] == "timeout" and r["lower_bound"] > 0
    t.close()
    assert t._proc is None


def test_N8_gate_level_conjugation():
    from hpcqc.core.ir import FixedGate
    from hpcqc.core.policy import conjugate_string

    rng = np.random.default_rng(3)
    n = 3
    for _ in range(20):
        x, z = int(rng.integers(8)), int(rng.integers(8))
        if not (x or z):
            continue
        gates = []
        for _ in range(4):
            kind = rng.choice(["cx", "cz", "h", "s"])
            if kind in ("cx", "cz"):
                a, b = rng.choice(n, 2, replace=False)
                gates.append(FixedGate(kind, (int(a), int(b)), n))
            else:
                gates.append(FixedGate(kind, (int(rng.integers(n)),), n))
        W = np.eye(8)
        for G in gates:
            W = G.dense() @ W
        Pm = W @ pauli_dense(x, z, n) @ W.conj().T
        x2, z2 = conjugate_string(x, z, gates, n)
        Q = pauli_dense(x2, z2, n)
        ratio = Pm[np.abs(Q) > 0.5] / Q[np.abs(Q) > 0.5]
        assert np.allclose(ratio, ratio[0]) and abs(abs(ratio[0]) - 1) < 1e-12


def test_N9_pennylane_lie_closure_agrees():
    qml = pytest.importorskip("pennylane")
    cases = [(["X0", "Z0 Z1"], 2), (["X0", "X1", "Z0 Z1"], 2)]
    for words, n in cases:
        ops = [qml.pauli.string_to_pauli_word(w.replace(" ", "")) if False else _pw(qml, w) for w in words]
        d_float = len(qml.lie_closure(ops))
        pr = make_problem({"type": "ring", "n": n})
        gens = [P.single(n, w.replace(" ", "")) for w in words]
        assert dla_of(pr, gens)["dim"] == d_float
    for n in (4, 5):
        pr = make_problem({"type": "ring", "n": n})
        ops = [_pw(qml, f"Z{i} Z{(i + 1) % n}") for i in range(n)]
        Hc = qml.sum(*ops)
        Mx = qml.sum(*[qml.PauliX(i) for i in range(n)])
        d_float = len(qml.lie_closure([Hc, Mx]))
        assert dla_of(pr, [pr.H, P.sum_x(n)])["dim"] == d_float


def _pw(qml, w):
    ops = []
    for t in w.split():
        o, q = t[0], int(t[1:])
        ops.append({"X": qml.PauliX, "Y": qml.PauliY, "Z": qml.PauliZ}[o](q))
    out = ops[0]
    for o in ops[1:]:
        out = out @ o
    return out
