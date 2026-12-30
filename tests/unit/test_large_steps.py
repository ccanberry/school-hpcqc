"""SO-FALQON and BLS-FALQON (Arai 2024, Huang 2026)."""

import pytest

from hpcqc.methods.feedback.large_steps import second_order
from hpcqc.problems.base import make_problem


def test_second_order_terms_predict_the_energy():
    """dE = b dt A + b^2 dt^2 B + b dt^2 C + third order (Huang 2026, Eq. 16)"""
    p = make_problem({"preset": "maxcut6"})
    psi = p.mixer.expm(0.4, p.HC.expm(0.3, p.psi0))
    A, B, C = second_order(psi, p.HC, p.mixer)
    E0, dt = p.energy(psi), 1e-3
    for b in (1.0, -2.0):
        dE = p.energy(p.mixer.expm(b * dt, p.HC.expm(dt, psi))) - E0
        want = b * dt * A + b * b * dt * dt * B + b * dt * dt * C
        assert dE == pytest.approx(want, abs=5e-7) and abs(dE - b * dt * A) > 20 * abs(dE - want)


@pytest.mark.parametrize("name", ["so_falqon", "bls_falqon"])
def test_large_steps_stay_downhill(name):
    from hpcqc.experiments.config import expand, load_config
    from hpcqc.experiments.runner import run_one

    cfg = load_config({"name": "t", "problems": [{"preset": "maxcut6"}], "backend": {"device": "cpu"},
                       "methods": [{"name": name, "params": {"layers": 40, "dt": 0.12}}],
                       "diagnostics": {"dla": {"enabled": False}, "metric_rank": False}})  # fmt: skip
    s = run_one(expand(cfg)[0][0], cfg)["steps"]
    E = [x["metrics"]["E"] for x in s]
    if name == "bls_falqon":
        assert max(b - a for a, b in zip(E, E[1:])) < 1e-9
        assert any((x["feedback"] or {}).get("steps_back") for x in s)
    assert E[-1] < E[0] - 1
