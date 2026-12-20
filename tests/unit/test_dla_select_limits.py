"""Scores that use dim(DLA) must not depend on the speed of the machine (FINDINGS 22.33)."""

from types import SimpleNamespace

import pytest

from hpcqc.dla import AlgebraTracker
from hpcqc.methods.grow.rules import select as S
from hpcqc.problems import make_problem


def _maxcut(n):
    return make_problem({"type": "maxcut", "n": n, "graph": "complete", "weighted": True, "seed": 1090})


@pytest.fixture
def tracker():
    pr = _maxcut(4)
    tr = AlgebraTracker(pr, worker=False, time_cap_s=None, backend="cpu")
    tr.add("H_C", pr.HC)
    yield pr, tr
    tr.close()


def test_delta_gives_no_number_when_the_time_is_over(tracker):
    pr, tr = tracker
    assert tr.delta(pr.mixer, mode="full", time_cap_s=-1.0) == (None, "timeout")
    d, st = tr.delta(pr.mixer, mode="full", time_cap_s=1e9)
    assert st == "exact" and d == 126 - tr.current()["dim"]  # free-mixer algebra of a weighted graph: 2^(2n-1) - 2


def test_reference_dimension_is_stopped_by_size_not_by_time(monkeypatch):
    import hpcqc.dla as D

    seen, real = {}, D.dla_of
    monkeypatch.setattr(D, "dla_of", lambda *a, **k: (seen.update(k), real(*a, **k))[1])
    assert S._d0(SimpleNamespace(problem=_maxcut(4))) == 126
    assert seen == {"dim_cap": S.D0_CAP} and S.D0_CAP >= 2046  # 6 dots stay exact


def test_cap_rule_rejects_operators_of_unknown_size():
    tr = SimpleNamespace(enabled=True, gens={"c": None}, views=("full",))
    tr.current = lambda: {"dim": 1, "status": "exact"}
    tr.delta = lambda *a, **k: (None, "timeout")
    p = {"dla_cap_abs": 50, "dla_cap_c": 1.0, "dla_cap_power": 2, "dla_delta_cap_s": 2.0, "dla_cap_finish_s": 1.0}
    pol = SimpleNamespace(eps=1e-3, p=p)
    cand = SimpleNamespace(name="X0", gens=[None])
    ctx = SimpleNamespace(tracker=tr, problem=SimpleNamespace(n=4, d=16, meta={}))
    pick, why = S.dla_cap_pick(pol, SimpleNamespace(info={}), [cand], [0.5], [0], ctx)
    assert pick is None and why.startswith("algebra cap")


def test_unknown_sizes_are_named_in_the_log():
    tr = SimpleNamespace(views=("full",), delta=lambda gen, **k: (3, "exact") if gen == "a" else (None, "timeout"))
    p = {"dla_lambda": 10.0, "dla_c": 0.5, "dla_delta": "full", "dla_delta_cap_s": 2.0, "dla_d0": 30}
    pol = SimpleNamespace(p=p)
    s = SimpleNamespace(info={})
    cands = [SimpleNamespace(name="a", gens=["a"]), SimpleNamespace(name="b", gens=["b"])]
    sc = S.dla_scores(pol, s, cands, [0.5, 0.4], SimpleNamespace(tracker=tr, problem=None), "algebra_aware")
    assert sc == pytest.approx([0.25, 0.2])  # 3 dimensions each: the unknown one counts as the largest known
    assert "1 of 2 sizes unknown" in s.info["extra"]["dla_select"]
