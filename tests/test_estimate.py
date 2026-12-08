"""`hpcqc estimate`: estimates exist for every demo method, grow with size, and the guard stops long runs."""
import pytest

from hpcqc.demo import DEMOS
from hpcqc.estimate import estimate, guard, worst_seconds


def test_every_demo_method_has_an_estimate():
    for m, (preset, params, _) in DEMOS.items():
        e = estimate(m, preset, params, dla=False)
        assert e["rtx_s"] is not None and e["rtx_s"] > 0, m
        assert e["mem_gb"] > 0


@pytest.mark.parametrize("method,typ,sizes", [("adapt_qaoa", "maxcut", [8, 12, 16, 20, 24]),
                                              ("adapt_vqe", "molecule", [8, 12, 14, 16]),
                                              ("falqon", "onehot", [3, 4, 5, 6])])
def test_time_grows_with_size(method, typ, sizes):
    def prob(s):
        if typ == "molecule":
            return {"type": "molecule", "name": {8: "H4", 12: "H6", 14: "BeH2", 16: "H8"}[s]}
        if typ == "onehot":
            return {"type": "tsp", "cities": s, "encoding": "onehot_ring_xy"}
        return {"type": typ, "n": s}
    t = [estimate(method, prob(s))["rtx_s"] for s in sizes]
    assert t[-1] > t[0] and all(b >= 0.5 * a for a, b in zip(t, t[1:])), t


def test_dla_adds_time_and_is_cpu_bound_on_the_a100():
    e = estimate("adapt_qaoa", {"type": "maxcut", "n": 18}, dla=True)
    assert e["dla_range_s"][1] > e["rtx_s"]
    assert e["a100_dla_s"] > e["a100_s"]


def test_guard_stops_a_run_that_will_not_finish():
    with pytest.raises(SystemExit):
        guard("falqon", {"type": "tsp", "cities": 6, "encoding": "onehot_ring_xy"}, {}, False, 1800, quiet=True)
    assert guard("adapt_qaoa", "maxcut6", {}, False, 1800, quiet=True) is not None
    assert worst_seconds(estimate("adapt_qaoa", "maxcut6", dla=True)) < 1800
