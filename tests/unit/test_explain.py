"""`hpcqc explain`: every method can be explained, and the text comes from the code that runs."""

import pytest

from hpcqc.methods.explain import explain, parameters
from hpcqc.methods.registry import get, load_methods, make_policy


@pytest.mark.parametrize("name", sorted(load_methods()))
def test_every_method_has_an_explanation(name):
    text = explain(name)
    assert name in text and "## parameters" in text


def test_explanation_uses_the_rule_docstrings():
    assert "decision factor" in explain("pruned_adapt")  # rules/prune.py docstring
    assert "Newton" in explain("nova_adapt_newton")  # feedback/nova.py docstring
    assert "earlier angles stay fixed" in explain("nova_adapt")  # NoVa never re-optimises
    assert "re-optimise all angles" in explain("adapt_vqe")


def test_irrelevant_rule_parameters_are_hidden_but_available():
    shown, hidden = parameters(get("adapt_vqe"))
    names = {k for k, _, _ in shown}
    assert "geo_kappa" not in names and hidden > 0
    shown, _ = parameters(get("geo_adapt"))
    assert "geo_kappa" in {k for k, _, _ in shown}


def test_unknown_parameter_error_suggests_the_name():
    with pytest.raises(ValueError, match="p_max"):
        make_policy("adapt_qaoa", pmax=3)
    with pytest.raises(KeyError, match="adapt_qaoa"):
        get("adapt_qoaa")
