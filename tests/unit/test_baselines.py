import numpy as np
import pytest

from hpcqc.analysis.baselines import goemans_williamson
from hpcqc.problems import make_problem


def test_five_ring_by_hand():
    """neighbours stand at 144 degrees: relaxation 5 (1 + cos 36) / 2 = 4.5225, average cut 5 * 144 / 180 = 4"""
    r = goemans_williamson(5, [(i, (i + 1) % 5) for i in range(5)], [1.0] * 5)
    assert r["bound"] == pytest.approx(2.5 * (1 + np.cos(np.pi / 5)), abs=1e-6)
    assert r["mean"] == pytest.approx(4.0, abs=1e-4)


@pytest.mark.parametrize("seed", [9000, 9001, 9002])
def test_bound_mean_and_guarantee(seed):
    p = make_problem({"type": "maxcut", "n": 8, "graph": "complete", "weighted": True, "seed": seed})
    r = goemans_williamson(8, p.meta["edges"], p.meta["weights"])
    assert r["bound"] >= p.meta["C_max"] - 1e-6 and 0.878 * r["bound"] <= r["mean"] <= p.meta["C_max"] + 1e-9
