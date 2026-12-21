"""A method that selects with the exact algebra is refused when dim(DLA) is off (found in the GUI, 2026-12-21)."""

from hpcqc.experiments.config import validate


def _cfg(method, dla):
    return {"name": "x", "problems": [{"preset": "maxcut6"}], "methods": [{"name": method}],
            "diagnostics": {"dla": {"enabled": dla}}}


def test_dla_capped_needs_dla():
    errs = validate(_cfg("adapt_dla_capped", False))
    assert any("dim(DLA) must be on" in e for e in errs), errs
    assert not any("dim(DLA) must be on" in e for e in validate(_cfg("adapt_dla_capped", True)))


def test_other_methods_run_without_dla():
    assert not any("dim(DLA) must be on" in e for e in validate(_cfg("adapt_qaoa", False)))
