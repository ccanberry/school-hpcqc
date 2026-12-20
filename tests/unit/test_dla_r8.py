"""Rung R8 (dla/gpu.py): exact GF(p2) closure with blocked GEMMs must give the R1 dimensions (gfp.LieClosure).

The numpy path (device='cpu') runs everywhere; the CuPy path is skipped without a usable GPU."""

import numpy as np
import pytest

from hpcqc.dla.gfp import closure_dim
from hpcqc.dla.gpu import (
    P2_PRIMES,
    GpuLieClosure,
    ModGemm,
    closure_dim_gpu,
    commutes_with_perm,
    involution_split,
    spin_flip_perm,
)
from hpcqc.problems import make_problem
from hpcqc.problems import pools as P


def _has_gpu():
    try:
        import cupy as cp

        cp.cuda.runtime.getDeviceCount()
        cp.zeros(1).sum()
        return True
    except Exception:
        return False


GPU = _has_gpu()
DEVICES = ["cpu"] + (["gpu"] if GPU else [])
needs_gpu = pytest.mark.skipif(not GPU, reason="CuPy / CUDA not available")


def _r1(gens):
    return closure_dim([g.gfp() for g in gens])[0]


def _r8(gens, p=P2_PRIMES[0], draw=0, **kw):
    return closure_dim_gpu([g.gfp(p, draw) for g in gens], p=p, **kw)[0]


# ---------------------------------------------------------------- arithmetic


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["fp64", "fp32x9"])
def test_modgemm_exact_at_the_bound(device, mode):
    if device == "gpu":
        import cupy as xp
    else:
        xp = np
    for p in P2_PRIMES:
        G = ModGemm(xp, p, mode)
        assert G.self_test(m=32, k=5000, n=40, seed=1)  # k > 2 K-blocks, rows/cols of p-1 (worst case)


def test_r8_refuses_large_primes():
    with pytest.raises(ValueError):
        ModGemm(np, 16_777_213)


def test_involution_split_preserves_brackets():
    rng = np.random.default_rng(3)
    p, d = P2_PRIMES[0], 16
    f = spin_flip_perm(d)
    mats = []
    for _ in range(2):
        A = rng.integers(0, p, (d, d)).astype(float)
        mats.append((A + A[np.ix_(f, f)]) % p)  # commutes with the flip
    A, B = mats
    assert commutes_with_perm(A, f, p) and commutes_with_perm(B, f, p)
    C = (A @ B - B @ A) % p  # d = 16: exact in float64 (16 * p^2 < 2^53)
    for Cb, Ab, Bb in zip(involution_split(C, f, p), involution_split(A, f, p), involution_split(B, f, p)):
        assert np.array_equal(Cb, (Ab @ Bb - Bb @ Ab) % p)


# ---------------------------------------------------------------- dims equal R1


def _cases():
    out = []
    pr = make_problem({"type": "tsp", "cities": 4, "encoding": "feasible", "seed": 9100})
    out += [("tsp4 HC+HM", pr, [pr.H, pr.mixer]), ("tsp4 HC+city", pr, [pr.H] + pr.pool("city"))]
    pr = make_problem({"type": "tsp", "cities": 5, "encoding": "feasible", "seed": 9100})
    out += [("tsp5 HC+city", pr, [pr.H] + pr.pool("city"))]
    for fam in ("ring", "path"):
        for n in (4, 5, 6):
            for w in (False, True):
                pr = make_problem({"type": fam, "n": n, "weighted": w, "seed": 9200})
                out.append((f"{fam}{n}{'w' if w else 'u'} qaoa", pr, [pr.H, P.sum_x(n)]))
                if n == 5:
                    out.append((f"{fam}{n}{'w' if w else 'u'} PX", pr, [pr.H] + P.x_single(n)))
    return out


CASES = _cases()


@pytest.mark.parametrize("name,pr,gens", CASES, ids=[c[0] for c in CASES])
def test_r8_equals_r1(name, pr, gens):
    d1 = _r1(gens)
    for dev in DEVICES:
        assert _r8(gens, device=dev, involution=None) == d1, (name, dev)
    # joint block closure (spin flip for qubit problems when it applies, tour reversal for the feasible TSP)
    inv = pr.dla.get("R") if pr.kind == "feasible" else "auto"
    assert _r8(gens, device=DEVICES[-1], involution=inv) == d1


@pytest.mark.parametrize("name,pr,gens", [CASES[2], CASES[-1]], ids=[CASES[2][0], CASES[-1][0]])
def test_r8_two_draws_two_primes(name, pr, gens):
    d1 = _r1(gens)
    got = {_r8(gens, p=p, draw=s, device=DEVICES[-1]) for p in P2_PRIMES for s in (0, 1)}
    assert got == {d1}


@pytest.mark.parametrize("seed", range(6))
def test_r8_random_generator_sets(seed):
    rng = np.random.default_rng(100 + seed)
    d = int(rng.integers(4, 9))
    k = int(rng.integers(2, 4))
    gens = []
    for _ in range(k):
        M = np.zeros((d, d))
        nz = rng.random((d, d)) < 0.3
        M[nz] = rng.integers(-3, 4, int(nz.sum()))
        gens.append(M)
    d1 = closure_dim([g % 16_777_213 for g in gens])[0]
    for dev in DEVICES:
        p = P2_PRIMES[0]
        assert closure_dim_gpu([g % p for g in gens], p=p, device=dev, involution=None)[0] == d1


def test_r8_incremental_contains_and_caps():
    pr = make_problem({"type": "ring", "n": 5, "weighted": True, "seed": 9200})
    p = P2_PRIMES[0]
    gens = [pr.H] + P.x_single(5)
    C = GpuLieClosure(pr.d, p, device=DEVICES[-1], batch=16, panel=8)
    for g in gens:
        C.add_generator(g.gfp(p, 0))
    assert C.complete and C.dim == _r1(gens)
    assert C.contains(P.sum_x(5).gfp(p, 0))  # sum of the X_i is in the algebra
    # R6 bound -> saturated; dim cap -> cap; memory budget too small for the basis -> cap
    assert closure_dim_gpu([g.gfp(p, 0) for g in gens], p=p, max_dim=50, device="cpu")[:2] == (50, "saturated")
    assert closure_dim_gpu([g.gfp(p, 0) for g in gens], p=p, dim_cap=40, device="cpu")[:2] == (40, "cap")
    r = closure_dim_gpu([g.gfp(p, 0) for g in gens], p=p, mem_budget_gb=1.0, batch=1, device="cpu")
    assert r[1] == "cap"  # the workspace reserve alone exceeds 1 GB: no room for basis rows
