"""Architecture rules: the package is layered and imports only point downward.

    paths, core.conventions  <  dla  <  core, sim  <  problems  <  methods, diagnostics
        <  experiments, analysis  <  cli

`analysis` (reading results) and `experiments` (running them) are siblings: experiments may use analysis to draw
figures, analysis never starts runs. Lazy imports inside functions count too.
"""

import ast

from hpcqc.paths import ROOT  # noqa: E402

SRC = ROOT / "src" / "hpcqc"

FORBIDDEN = {  # package -> packages it must not import
    "core": {"problems", "methods", "diagnostics", "experiments", "analysis", "gui", "cli"},
    "sim": {"problems", "methods", "diagnostics", "experiments", "analysis", "gui", "cli"},
    "dla": {"core.policy", "sim", "problems", "methods", "diagnostics", "experiments", "analysis", "gui", "cli"},
    "problems": {"methods", "diagnostics", "experiments", "analysis", "gui", "cli"},
    "methods": {"experiments", "analysis", "gui", "cli"},
    "diagnostics": {"methods", "experiments", "analysis", "gui", "cli"},
    "analysis": {"experiments", "gui", "cli"},
    "experiments": {"gui", "cli"},
    "gui": {"cli"},
}


def _imports(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("hpcqc"):
            yield node.module, node.lineno
            if node.module == "hpcqc":
                for a in node.names:
                    yield f"hpcqc.{a.name}", node.lineno
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("hpcqc"):
                    yield a.name, node.lineno


def violations():
    out = []
    files = list(SRC.rglob("*.py"))
    assert len(files) > 50, f"package source not found under {SRC}"
    for f in files:
        rel = f.relative_to(SRC).parts
        pkg = rel[0] if len(rel) > 1 else None
        if pkg not in FORBIDDEN:
            continue
        for mod, line in _imports(f):
            target = mod.split(".", 1)[1] if "." in mod else ""
            for bad in FORBIDDEN[pkg]:
                if target == bad or target.startswith(bad + "."):
                    out.append(f"{f.relative_to(SRC)}:{line} imports {mod} ({pkg} must not import {bad})")
    return out


def test_imports_point_downward():
    v = violations()
    assert not v, "layering violations:\n" + "\n".join(v)


def test_every_method_in_the_catalogue_is_complete():
    from hpcqc.methods.registry import load_methods

    for name, s in load_methods().items():
        assert s.doc, name
        assert s.reference and s.code_source, name
        assert s.demo is not None, f"{name}: no demo entry in the catalogue"
