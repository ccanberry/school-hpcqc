"""Shared test setup: single-threaded BLAS (stable timings, no oversubscription with --jobs), and the
`integration` marker on everything under tests/integration/ (end-to-end runs; `make test-unit` skips them)."""

import os

import pytest

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def pytest_collection_modifyitems(config, items):
    for item in items:
        if f"{os.sep}integration{os.sep}" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
