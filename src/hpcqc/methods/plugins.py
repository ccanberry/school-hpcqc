"""Import a method as a plugin: one Python file, checked and then kept in plugins/methods/.

The check runs the file in a program of its own, next to the methods that are there already. It must register at least
one new method, and every new method must be built and described without an error. Whether the method is any good is
not checked. A plugin is a program: it can do everything that you can do on this computer, so import only files that
you trust."""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from hpcqc import paths
from hpcqc.methods import registry

MAX_BYTES = 1_000_000
_CHECK = """
import json, sys
from hpcqc.methods import hyper, registry
have = set(registry.load_methods())
stem = sys.argv[1]
out = {"methods": registry.PLUGINS.get(stem, []), "error": registry.PLUGIN_ERRORS.get(stem)}
try:
    for m in out["methods"]:
        registry.make_policy(m)
        hyper.describe(registry.get(m))
        json.dumps(sorted(registry.get(m).applies_to))
except Exception as e:
    out["error"] = f"{m}: {type(e).__name__}: {e}"
print("RESULT " + json.dumps(out))
"""


class PluginError(ValueError):
    """The file cannot be used as a plugin; the text says why."""


def folder() -> Path:
    return paths.PLUGINS / "methods"


def stem_of(filename: str) -> str:
    stem = re.sub(r"\W+", "_", Path(filename.replace("\\", "/")).name.removesuffix(".py")).strip("_").lower()
    if not filename.endswith(".py") or not re.fullmatch(r"[a-z][a-z0-9_]*", stem):
        raise PluginError(f"{filename!r} is not a Python file with a usable name (letters, digits, _)")
    if (Path(registry.__file__).parent / "extra" / f"{stem}.py").exists():
        raise PluginError(f"{stem}.py is a file of the program itself: choose another name")
    return stem


def check(filename: str, code: str) -> list[str]:
    """The names of the methods in this file; PluginError if it does not work. Nothing is stored."""
    stem = stem_of(filename)
    if len(code.encode()) > MAX_BYTES:
        raise PluginError("the file is larger than 1 MB")
    try:
        ast.parse(code)
    except SyntaxError as e:
        raise PluginError(f"line {e.lineno}: {e.msg}") from None
    with tempfile.TemporaryDirectory() as t:
        d = Path(t) / "methods"
        if folder().is_dir():
            shutil.copytree(folder(), d, ignore=shutil.ignore_patterns("__pycache__", "*.bak"))
        d.mkdir(exist_ok=True)
        (d / f"{stem}.py").write_text(code, encoding="utf-8")
        env = {**os.environ, "HPCQC_PLUGINS": t, "PYTHONDONTWRITEBYTECODE": "1"}
        env["PYTHONPATH"] = os.pathsep.join([str(Path(paths.__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
        try:
            cmd = [sys.executable, "-c", _CHECK, stem]
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)
        except subprocess.TimeoutExpired:
            raise PluginError("loading the file takes longer than two minutes") from None
    line = next((x for x in r.stdout.splitlines() if x.startswith("RESULT ")), None)
    if line is None:
        raise PluginError("the program stops when it loads the file: " + (r.stderr.strip().splitlines() or ["?"])[-1])
    out = json.loads(line[7:])
    if out["error"]:
        raise PluginError(out["error"])
    if not out["methods"]:
        raise PluginError("the file registers no method: it needs a call of hpcqc.methods.registry.add(...)")
    return out["methods"]


def install(filename: str, code: str, replace: bool = False) -> dict:
    """Check the file, keep it in plugins/methods/ and load it. An older version is kept as <name>.py.bak."""
    stem = stem_of(filename)
    to = folder() / f"{stem}.py"
    if to.exists() and not replace:
        return {"exists": to.name, "methods": registry.PLUGINS.get(stem, [])}
    check(filename, code)
    to.parent.mkdir(parents=True, exist_ok=True)
    if to.exists():
        shutil.copy2(to, to.with_suffix(".py.bak"))
    to.write_text(code, encoding="utf-8")
    registry.load_methods()
    names = registry.PLUGINS.get(stem) if stem in registry.PLUGINS and not replace else registry.load_plugin(stem)
    return {"file": str(to), "methods": names}
