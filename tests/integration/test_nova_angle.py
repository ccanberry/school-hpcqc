"""NoVa-ADAPT exact angle for G^3 = G generators (fermionic excitations).
Regression for the stuck-at-theta=0 bug found by `hpcqc demo nova_adapt` on 2026-12-08: the coarse 5-point scan on
[-pi/2, pi/2] returned 0 from Hartree-Fock, so the energy never moved."""

import numpy as np

from hpcqc.methods.feedback.nova import _min_trig2


def test_trig2_reconstruction_finds_global_minimum():
    rng = np.random.default_rng(2026)
    grid = np.linspace(-np.pi, np.pi, 20001)
    for _ in range(200):
        c = rng.normal(size=5)

        def E(t, c=c):
            return c[0] + c[1] * np.cos(t) + c[2] * np.sin(t) + c[3] * np.cos(2 * t) + c[4] * np.sin(2 * t)

        th = _min_trig2(E(0.0), E)
        assert E(th) <= E(grid).min() + 1e-9


def test_nova_adapt_reaches_chemical_accuracy_on_h4():
    import tempfile

    from hpcqc.experiments.demo import run_inprocess

    with tempfile.TemporaryDirectory() as d:
        st = run_inprocess("nova_adapt_linesearch", "h4", verbosity=0, dla=False, device="cpu", out=d)
    assert st["status"] == "OK", st
