"""Dynamic-ADAPT-QAOA (arXiv:2309.00047): the test "gamma* = 0 is a local minimum" needs B * D > delta2 with delta2 > 0.
With delta2 = 0 a product that is zero up to rounding noise passes it, and the method drops its cost layers."""

from __future__ import annotations

import numpy as np

from hpcqc.core.policy import Ctx, grow
from hpcqc.methods.registry import make_policy
from hpcqc.problems.base import make_problem


def _run(**kw):
    pr = make_problem({"type": "maxcut", "n": 6, "graph": "complete", "weighted": True, "seed": 9001})
    s = grow(make_policy("dynamic_adapt_qaoa", p_max=6, **kw), Ctx(pr))
    return s, [h.get("n_cost_layers", 0) for h in s.history]


def test_default_delta2_is_positive_and_keeps_cost_layers():
    s, cost = _run()
    assert 0 < make_policy("dynamic_adapt_qaoa").p["dyn_delta2"] <= 1e-4
    assert cost[-1] > 0, "no cost layer at all: rounding noise passed the local-minimum test"


def test_result_does_not_depend_on_delta2_inside_the_range_of_the_paper():
    e = [_run(dyn_delta2=d)[0].history[-1]["E"] for d in (1e-8, 1e-6, 1e-4)]
    assert np.ptp(e) < 1e-6
