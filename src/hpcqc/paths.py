"""Every filesystem location the package uses, in one place.

All defaults are anchored at the project root (the folder holding pyproject.toml), so commands behave the same from
any working directory. An installed copy (no pyproject.toml next to the package, e.g. the Windows installer) uses the
data folder ~/hpcqc-lab instead. Override the root with $HPCQC_ROOT, the molecule cache with $HPCQC_CACHE, the
results folder with $HPCQC_RESULTS (e.g. to run an old script on archived runs), the experiments folder with
$HPCQC_EXPERIMENTS (or `hpcqc gui --experiments DIR`), and the pilot oracle folder (tests only) with $HPCQC_PILOT.

    configs/              experiment configs (YAML): examples, and what the GUI writes (configs/gui/)
    results/              run outputs, one JSON per run (gitignored)
    experiments/          prepared experiments, one folder each: <name>/README.md, configs/*.yaml, results/. The files
                          are made in an editor and a file browser; the GUI only shows and runs them
    plugins/methods/, plugins/commands/
                          own Python files: methods (like methods/extra/) and commands of `hpcqc` (a file with
                          add_parser(sub)). They are loaded at every start; move the folder with $HPCQC_PLUGINS
    examples/experiments/ a small example, shown as long as there is no experiments/ folder
    reports/              hand-written logs (FINDINGS.md, STATUS.md)
    reports/generated/    machine-written reports, tables and figures (probes, wall study, estimates, D1)
    adapters/             Family 4 adapters around the official codes
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _default_root() -> Path:
    src = Path(__file__).resolve().parents[2]
    return src if (src / "pyproject.toml").exists() else Path.home() / "hpcqc-lab"


ROOT = Path(os.environ.get("HPCQC_ROOT") or _default_root())
CONFIGS = ROOT / "configs"
RESULTS = Path(os.environ.get("HPCQC_RESULTS") or ROOT / "results")



def _default_experiments() -> Path:
    own, example = ROOT / "experiments", ROOT / "examples" / "experiments"
    return example if example.is_dir() and not own.is_dir() else own


EXPERIMENTS = Path(os.environ.get("HPCQC_EXPERIMENTS") or _default_experiments()).absolute()
REPORTS = ROOT / "reports"
GENERATED = REPORTS / "generated"
ADAPTERS = ROOT / "adapters"
CACHE = Path(os.environ.get("HPCQC_CACHE") or ROOT / ".cache")  # what the program remembers; deleting it is safe


PLUGINS = Path(os.environ.get("HPCQC_PLUGINS") or ROOT / "plugins").absolute()
PLUGIN_FOLDERS = {  # package -> the folder in plugins/ whose files belong to it
    "hpcqc.methods.extra": "methods",
    "hpcqc.experiments": "commands",
    "hpcqc.analysis": "commands",
}


def plugin_path(package: str) -> list[str]:
    """For the __path__ of a package: its files in plugins/ are found like its own files."""
    return [str(PLUGINS / PLUGIN_FOLDERS[package])]


def plugin_files() -> list[Path]:
    return [f for d in sorted(set(PLUGIN_FOLDERS.values())) for f in sorted((PLUGINS / d).glob("*.py"))]


def attach(experiments: str | os.PathLike | None = None, plugins: str | os.PathLike | None = None) -> None:
    """Use another experiments or plugins folder from now on, also in the programs that this one starts."""
    global EXPERIMENTS, PLUGINS
    if experiments is not None:
        EXPERIMENTS = Path(experiments).absolute()
        os.environ["HPCQC_EXPERIMENTS"] = str(EXPERIMENTS)
    if plugins is not None:
        old = {p: plugin_path(p) for p in PLUGIN_FOLDERS}
        PLUGINS = Path(plugins).absolute()
        os.environ["HPCQC_PLUGINS"] = str(PLUGINS)
        for p in PLUGIN_FOLDERS:
            if p in sys.modules:
                m = sys.modules[p]
                m.__path__ = [x for x in m.__path__ if x not in old[p]] + plugin_path(p)


def results(*parts: str) -> str:
    """A path under results/ (as str, for os.path / json users)."""
    return str(RESULTS.joinpath(*parts))


def generated(*parts: str) -> str:
    """A path under reports/generated/."""
    return str(GENERATED.joinpath(*parts))


def configs(*parts: str) -> str:
    return str(CONFIGS.joinpath(*parts))


def experiment_folders() -> list[Path]:
    """The numbered experiments: every folder in experiments/ that has a configs/ folder, in the order of the names."""
    try:
        return sorted(d for d in EXPERIMENTS.iterdir() if (d / "configs").is_dir())
    except OSError:
        return []


def result_roots() -> list[Path]:
    """Every folder that holds result folders: results/ and the results/ of each numbered experiment."""
    return [RESULTS, *(d / "results" for d in experiment_folders())]


def in_experiments(path: str | os.PathLike) -> bool:
    """Does a file or folder lie in the experiments folder?"""
    p, root = os.path.realpath(path), os.path.realpath(EXPERIMENTS)
    return p == root or p.startswith(root + os.sep)


def experiment_of(path: str | os.PathLike) -> Path | None:
    """The numbered experiment a file or folder belongs to, else None."""
    if not in_experiments(path):
        return None
    d = EXPERIMENTS / os.path.relpath(os.path.realpath(path), os.path.realpath(EXPERIMENTS)).split(os.sep)[0]
    return d if (d / "configs").is_dir() else None


def _moved() -> bool:
    return EXPERIMENTS != ROOT / "experiments"


def locate(path: str | os.PathLike) -> Path:
    """The absolute path of a path in the project. experiments/... is the experiments folder, wherever that lies, so
    a prepared config (output.dir: experiments/<name>/results/{name}) works in every place."""
    p = Path(path)
    if not p.is_absolute() and _moved() and p.parts[:1] == ("experiments",):
        return EXPERIMENTS.joinpath(*p.parts[1:])
    return ROOT / p


def relative(path: str | os.PathLike) -> str:
    """The opposite of locate(): the path as it is shown and stored."""
    if _moved():
        for root in (str(EXPERIMENTS), os.path.realpath(EXPERIMENTS)):
            if str(path) == root or str(path).startswith(root + os.sep):
                return os.path.normpath(os.path.join("experiments", os.path.relpath(path, root)))
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:  # another drive (Windows)
        return str(path)


def resolve(path: str | os.PathLike) -> str:
    """A relative path is taken from the current directory if it exists there, else from the project root."""
    p, q = Path(path), locate(path)
    return str(p if p.is_absolute() or (p.exists() and q == ROOT / p) else q)
