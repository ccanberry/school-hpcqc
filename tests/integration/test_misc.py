"""T16 (frozen instance hashes), N10 adapters (skip if not set up)."""

import os

import pytest

from hpcqc.paths import ROOT  # noqa: E402

ROOT = str(ROOT)


def test_T16_instance_hashes():
    """T16: every frozen instance rebuilds to its hash; test seeds (>= 2000) are disjoint from 1000-1099."""
    import importlib.util
    import json

    path = os.path.join(ROOT, "scripts", "thesis", "generate_instances.py")
    if not os.path.exists(path):
        pytest.skip("the frozen instances are not part of the public repository")
    spec = importlib.util.spec_from_file_location("gi", path)
    import sys

    sys.path.insert(0, os.path.join(ROOT, "scripts", "thesis"))
    gi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gi)
    for fam in gi.FAMILIES:
        path = os.path.join(ROOT, "data", "instances", f"{fam}.json")
        assert os.path.exists(path), f"{path} missing: run scripts/thesis/generate_instances.py"
        frozen = json.load(open(path))["instances"]
        for rec in frozen:
            if rec["spec"]["type"] == "molecule":
                continue  # qchem build is cached; molecules are checked through their FCI energies (T18)
            assert gi.record(rec["spec"])["sha256"] == rec["sha256"], rec["name"]
            seed = rec["spec"].get("seed")
            if fam != "calibration" and seed is not None:
                assert seed >= 2000, rec["name"]
            if fam == "calibration":
                assert 1090 <= seed <= 1099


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
