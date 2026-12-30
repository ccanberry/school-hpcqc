"""Plugins (methods and commands of your own) and the examples that are shown without an experiments folder."""

import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from hpcqc import paths
from hpcqc.methods import plugins, registry

TEMPLATE = (Path(paths.__file__).parent / "gui" / "static" / "method_template.py").read_text(encoding="utf-8")
COMMAND = """
def add_parser(sub):
    sub.add_parser("my-command", help="a test").set_defaults(f=lambda a: print("it works"))
"""


def _hpcqc(*args, **env):
    cmd = [sys.executable, "-m", "hpcqc.cli", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, env=os.environ | env, timeout=90)
    return r.returncode, r.stdout + r.stderr


@pytest.fixture()
def folder(tmp_path):
    """An empty plugins folder, and the old one again at the end."""
    registry.load_methods()
    old = paths.PLUGINS
    paths.attach(plugins=tmp_path / "plugins")
    yield tmp_path / "plugins"
    for stem in [s for s in registry.PLUGINS if s.startswith("t_")]:
        for m in registry.PLUGINS.pop(stem):
            registry.REGISTRY.pop(m, None)
    paths.attach(plugins=old)
    if old == paths.ROOT / "plugins":
        os.environ.pop("HPCQC_PLUGINS")


def test_the_template_is_a_working_method(tmp_path):
    (tmp_path / "mine.py").write_text(TEMPLATE)
    env = {"HPCQC_PLUGINS": str(tmp_path / "plugins"), "HPCQC_RESULTS": str(tmp_path / "results")}
    code, text = _hpcqc("import-method", str(tmp_path / "mine.py"), **env)
    assert code == 0 and "short_operators" in text and (tmp_path / "plugins" / "methods" / "mine.py").exists(), text
    assert "short_operators" in _hpcqc("list", "methods", **env)[1]
    cfg = tmp_path / "a.yaml"
    cfg.write_text("name: a\nproblems: [{preset: maxcut6}]\nmethods: [{name: short_operators, params: {p_max: 3}}]\n"
                   f"output: {{dir: '{tmp_path}/out/{{name}}', plots: false}}\n")  # fmt: skip
    code, text = _hpcqc("run", str(cfg), **env)
    assert code == 0, text
    run = json.loads(next((tmp_path / "out" / "a").glob("a-*.json")).read_text())
    assert run["final"]["metrics"]["r"] > 0.8 and run["versions"]["plugins"]
    assert _hpcqc("import-method", str(tmp_path / "mine.py"), **env)[0] != 0  # it is there already
    assert _hpcqc("import-method", str(tmp_path / "mine.py"), "--replace", **env)[0] == 0


def test_commands(tmp_path):
    (tmp_path / "commands").mkdir()
    (tmp_path / "commands" / "say.py").write_text(COMMAND)
    assert _hpcqc("my-command", HPCQC_PLUGINS=str(tmp_path)) == (0, "it works\n")
    assert _hpcqc("my-command", HPCQC_PLUGINS=str(tmp_path / "nothing"))[0] != 0


@pytest.mark.parametrize("name, code, why", [
    ("t_a.py", "x = (", "line 1"),
    ("t_a.py", "x = 1", "registers no method"),
    ("t_a.py", "import no_such_package", "no_such_package"),
    ("t_a.py", TEMPLATE.replace('"short_operators"', '"adapt_qaoa"'), "registered twice"),
    ("t_a.txt", TEMPLATE, "not a Python file"),
    ("../../1.py", TEMPLATE, "usable name"),
])  # fmt: skip
def test_a_file_that_does_not_work_is_not_kept(folder, name, code, why):
    with pytest.raises(plugins.PluginError, match=why):
        plugins.install(name, code)
    assert not list(folder.rglob("*.py"))


def test_install_replace_and_a_broken_file(folder, capsys):
    code = TEMPLATE.replace('"short_operators"', '"t_first"')
    r = plugins.install("t my file.py", code)
    assert r["methods"] == ["t_first"] and r["file"].endswith("t_my_file.py") and "t_first" in registry.REGISTRY
    assert plugins.install("t my file.py", code) == {"exists": "t_my_file.py", "methods": ["t_first"]}
    r = plugins.install("t my file.py", code.replace("t_first", "t_second"), replace=True)
    assert r["methods"] == ["t_second"] and "t_first" not in registry.REGISTRY
    assert "t_first" in (folder / "methods" / "t_my_file.py.bak").read_text()
    (folder / "methods" / "t_broken.py").write_text(code.replace("t_first", "t_third") + "\n1 / 0\n")
    assert registry.load_plugin("t_broken") == [] and "ZeroDivisionError" in registry.PLUGIN_ERRORS.pop("t_broken")
    assert "t_third" not in registry.REGISTRY and "t_broken.py was not loaded" in capsys.readouterr().err


def test_only_the_own_page_can_import(folder):
    from http.server import ThreadingHTTPServer

    from hpcqc.gui import server

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    at = f"127.0.0.1:{httpd.server_address[1]}"
    body = json.dumps({"name": "t_page.py", "code": TEMPLATE.replace('"short_operators"', '"t_page"')}).encode()

    def post(**headers):
        head = {k.replace("_", "-"): v for k, v in headers.items()}
        q = urllib.request.Request(f"http://{at}/api/import_method", body, head)
        try:
            with urllib.request.urlopen(q, timeout=90) as f:
                return f.status, json.load(f)
        except urllib.error.HTTPError as e:
            return e.code, {}

    try:
        js = "application/json"
        assert post(Content_Type=js, Origin="http://somewhere.example")[0] == 403
        assert post(Content_Type=js, Origin="http://evil.example", Host="evil.example")[0] == 403
        assert post(Content_Type="text/plain", Origin=f"http://{at}")[0] == 403
        assert post(Content_Type=js)[0] == 403
        assert not list(folder.rglob("*.py"))
        code, r = post(Content_Type=js, Origin=f"http://{at}")
        assert code == 200 and r["ok"] and r["methods"] == ["t_page"]
        assert next(m for m in server.catalog()["methods"] if m["name"] == "t_page")["plugin"]
    finally:
        httpd.shutdown()
        server._CATALOG = server._PRESET_COMPAT = None


def test_a_new_installation_starts_fresh(tmp_path, monkeypatch):
    env = {k: v for k, v in os.environ.items() if not k.startswith("HPCQC_")} | {"HPCQC_ROOT": str(tmp_path / "new")}
    code = (
        "from hpcqc import paths\nfrom hpcqc.analysis import cache\nfrom hpcqc.gui import server\n"
        "from hpcqc.problems import molecules\n"
        "places = [paths.CACHE, cache._dir(), molecules.cache_dir(), server._chosen_file()]\n"
        "assert all(str(p).startswith(str(paths.ROOT)) for p in places), places\n"
        "assert server.installation() == server.installation() and len(server.installation()) == 16\n"
        "print(server.installation(), len(server.preset_compat()))\n"
    )
    names = set()
    for n in ("one", "two"):
        env["HPCQC_ROOT"] = str(tmp_path / n)
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=60)
        assert r.returncode == 0, r.stderr
        names.add(r.stdout.split()[0])
    assert len(names) == 2


def test_the_table_of_presets_that_comes_with_the_program_is_right():
    import hashlib

    from hpcqc.gui import server
    from hpcqc.problems.presets import PRESETS

    ready = json.load(open(server.PRESET_INFO))
    text = json.dumps([server._PRESET_INFO_VERSION, PRESETS], sort_keys=True, default=str)
    assert ready["sig"] == hashlib.sha1(text.encode()).hexdigest(), "presets changed: write gui/preset_info.json again"
    for k in ("maxcut6", "h2", "tsp4f", "tfim4"):
        assert ready["info"][k] == server.compat({"preset": k}, keep=False)["problem"], k


def test_choose_another_experiments_folder(tmp_path, monkeypatch):
    from hpcqc.gui import server

    assert server._chosen_file().parent == paths.ROOT  # a new installation knows nothing of an older one
    monkeypatch.setattr(server, "_chosen_file", lambda: tmp_path / "chosen")
    monkeypatch.setattr(paths, "CACHE", tmp_path / "cache")
    monkeypatch.setattr(server, "JOBS", {})
    old, given = paths.EXPERIMENTS, os.environ.get("HPCQC_EXPERIMENTS")
    for n in ("a", "b"):
        (tmp_path / "mine" / n / "configs").mkdir(parents=True)
        (tmp_path / "mine" / n / "README.md").write_text(f"# Title {n}\n")
    (tmp_path / "program" / "configs").mkdir(parents=True)
    (tmp_path / "program" / "pyproject.toml").touch()
    try:
        r = server.browse({"path": str(tmp_path)})
        assert r["folders"] == ["mine", "program"] and r["experiments"] == 0 and r["parent"] == str(tmp_path.resolve().parent)
        assert server.browse({"path": f' "{tmp_path}/mine" '})["experiments"] == 2
        assert server.browse({"path": f"{tmp_path}/mine/a"})["one"]
        for bad in (str(tmp_path), str(tmp_path / "nothing"), "relative"):
            with pytest.raises((ValueError, OSError)):
                server.choose_folder({"path": bad})
        assert paths.EXPERIMENTS == old
        assert server.choose_folder({"path": str(tmp_path / "mine")})["experiments"] == 2
        assert [f["title"] for f in server.experiment_folders()["folders"]] == ["Title a", "Title b"]
        assert server._chosen_file().read_text() == str((tmp_path / "mine").resolve())
        monkeypatch.setattr(server.EXP, "waiting", [{"id": "x"}])
        with pytest.raises(RuntimeError, match="running or waiting"):
            server.choose_folder({"path": str(tmp_path / "mine")})
    finally:
        paths.attach(experiments=old)
        if given is None:
            os.environ.pop("HPCQC_EXPERIMENTS", None)
        server._EXP_SIG = None


def test_the_examples_are_shown_as_long_as_there_is_no_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ROOT", tmp_path)
    (tmp_path / "examples" / "experiments").mkdir(parents=True)
    assert paths._default_experiments() == tmp_path / "examples" / "experiments"
    (tmp_path / "experiments").mkdir()
    assert paths._default_experiments() == tmp_path / "experiments"


def test_the_examples_load():
    from hpcqc.experiments.config import expand, load_config

    files = sorted((paths.ROOT / "examples" / "experiments").glob("*/configs/*.yaml"))
    assert len(files) == 3 and all(expand(load_config(str(f)))[0] for f in files)
