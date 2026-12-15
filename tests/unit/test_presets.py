"""The problem presets (FINDINGS 20): learning seeds only, the TSP memory guard, the molecule correlation fields."""

import types

import pytest

from hpcqc.problems import make_problem
from hpcqc.problems import tsp as T
from hpcqc.problems.presets import PRESETS


def test_presets_use_learning_seeds_only():
    for k, p in PRESETS.items():
        if "seed" in p:
            assert 9000 <= p["seed"] < 10000, k  # never pilot (1000-1089), calibration (1090-1099) or test (>= 2000)


def test_large_presets_exist():
    assert {"maxcut20", "tsp10f", "h4_stretched", "h2o", "n2"} <= set(PRESETS)


def test_tsp_memory_guard(monkeypatch):
    monkeypatch.delenv("HPCQC_TSP_MEMORY_OK", raising=False)
    import psutil

    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=9 * 2**30))
    with pytest.raises(ValueError, match="12 cities has 39,916,800 tours.*at most 11 cities"):
        T._check_tour_memory(12)
    T._check_tour_memory(11)  # about 2 GB: allowed
    monkeypatch.setenv("HPCQC_TSP_MEMORY_OK", "1")
    T._check_tour_memory(12)  # explicit override


def test_molecule_logs_correlation():
    m = make_problem({"preset": "h4_stretched"}).meta
    assert 0.45 < m["HF_weight"] < 0.5 and 0.3 < m["E_corr"] < 0.35  # FINDINGS 20: 0.48, 322 mHa
    assert make_problem({"preset": "h2"}).meta["HF_weight"] > 0.98
