"""T16 (skip until instances are frozen), N10 adapters (skip if not set up)."""

import os

import pytest

from hpcqc.paths import ROOT  # noqa: E402

ROOT = str(ROOT)


@pytest.mark.skip(
    reason="T16: instance hashes are checked once scripts/generate_instances.py freezes the instances (E0)"
)
def test_T16_instance_hashes():
    pass


@pytest.mark.slow  # runs every official code end to end (minutes each)
@pytest.mark.parametrize(
    "name", ["rl_qas", "crlqas", "tensorrl_qas", "gqe", "dqas", "evqe", "quantumnas", "conditional_gqe"]
)
def test_N10_adapters(name, tmp_path):
    py = os.path.join(ROOT, "adapters", name, ".venv", "bin", "python")
    if not os.path.exists(py):
        pytest.skip(f"adapter {name} not set up (adapters/{name}/setup.sh)")
    from hpcqc.core.policy import Ctx, grow
    from hpcqc.methods.registry import make_policy
    from hpcqc.problems import make_problem

    pr = make_problem({"preset": "maxcut6" if name == "conditional_gqe" else "h2"})  # GQCO: diagonal Ising only
    # EVQE (QUEASARS): population 10 x SPSA(33) exceeds 500 evaluations before the first generation is scored, and
    # QUEASARS then raises "terminated without having evaluated any population"; 2000 is the demo budget
    s = grow(make_policy(name, budget_evals=2000 if name == "evqe" else 500), Ctx(pr))
    assert s.layers, s.history[-1] if s.history else s.info
