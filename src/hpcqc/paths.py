"""Every filesystem location the package uses, in one place.

All defaults are anchored at the project root (the folder holding pyproject.toml), so commands behave the same from
any working directory. An installed copy (no pyproject.toml next to the package, e.g. the Windows installer) uses the
data folder ~/hpcqc-lab instead. Override the root with $HPCQC_ROOT, the molecule cache with $HPCQC_CACHE, and the
pilot oracle folder (tests only) with $HPCQC_PILOT.

    configs/              experiment configs (YAML)
    results/              run outputs, one JSON per run (gitignored)
    reports/              hand-written logs (FINDINGS.md, STATUS.md)
    reports/generated/    machine-written reports, tables and figures (probes, wall study, estimates, D1)
    adapters/             Family 4 adapters around the official codes
"""

from __future__ import annotations

import os
from pathlib import Path


def _default_root() -> Path:
    src = Path(__file__).resolve().parents[2]
    return src if (src / "pyproject.toml").exists() else Path.home() / "hpcqc-lab"


ROOT = Path(os.environ.get("HPCQC_ROOT") or _default_root())
CONFIGS = ROOT / "configs"
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
GENERATED = REPORTS / "generated"
ADAPTERS = ROOT / "adapters"
CACHE = Path(os.environ.get("HPCQC_CACHE", Path.home() / ".cache" / "hpcqc"))


def results(*parts: str) -> str:
    """A path under results/ (as str, for os.path / json users)."""
    return str(RESULTS.joinpath(*parts))


def generated(*parts: str) -> str:
    """A path under reports/generated/."""
    return str(GENERATED.joinpath(*parts))


def configs(*parts: str) -> str:
    return str(CONFIGS.joinpath(*parts))


def resolve(path: str | os.PathLike) -> str:
    """A relative path is taken from the current directory if it exists there, else from the project root."""
    p = Path(path)
    return str(p if p.is_absolute() or p.exists() else ROOT / p)
