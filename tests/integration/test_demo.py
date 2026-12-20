"""`hpcqc demo` table: every registered method has a demo problem that exists and suits it."""

from hpcqc.experiments.demo import _registry, demos
from hpcqc.methods.registry import compatible
from hpcqc.problems import make_problem
from hpcqc.problems.presets import PRESETS


def test_every_method_has_a_demo():
    reg = _registry()
    assert set(reg) == set(demos()), f"missing: {set(reg) - set(demos())}, unknown: {set(demos()) - set(reg)}"


def test_demo_problems_exist_and_fit():
    reg = _registry()
    cache = {}
    for m, (preset, _, _) in demos().items():
        assert preset in PRESETS, f"{m}: unknown preset {preset}"
        if preset not in cache:
            cache[preset] = make_problem({"preset": preset})
        ok, why = compatible(reg[m], cache[preset])
        assert ok, f"{m} on {preset}: {why}"
