"""Rung R8 on weighted MaxCut-6 QAOA (about 10-50 s: R1 with the bound, then R8 without it). Unit tests:
tests/unit/test_dla_r8.py."""

import pytest

from hpcqc.dla.gfp import closure_dim
from hpcqc.dla.gpu import P2_PRIMES, closure_dim_gpu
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


needs_gpu = pytest.mark.skipif(not _has_gpu(), reason="CuPy / CUDA not available")


@needs_gpu
def test_r8_weighted_maxcut6_qaoa_gpu():
    """Weighted MaxCut-6 QAOA: R1 = 2046 (E0 census); R8 without any bound must find exactly the same."""
    pr = make_problem({"type": "maxcut", "n": 6, "weighted": True, "graph": "3regular", "seed": 1090})
    gens = [pr.H, P.sum_x(6)]
    d1, st = closure_dim([g.gfp() for g in gens], max_dim=2046)  # commutant bound 2 (32^2 - 1)
    assert (d1, st) == (2046, "saturated")
    p = P2_PRIMES[0]
    assert closure_dim_gpu([g.gfp(p, 0) for g in gens], p=p, device="gpu", involution="auto")[0] == 2046
