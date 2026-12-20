"""Browser end-to-end tests of the GUI: a real Chromium (Playwright) clicks through the page like a user, and every
step is saved as a screenshot under tests/e2e/artifacts/<test>/ (plus an HTML report there) for review.

These tests need Playwright, which is NOT in the main environment (like the adapters, it lives in its own venv):

    uv venv ~/.venvs/hpcqc-e2e --python 3.11 && VIRTUAL_ENV=~/.venvs/hpcqc-e2e uv pip install playwright pytest pillow
    ~/.venvs/hpcqc-e2e/bin/playwright install chromium-headless-shell
    make test-e2e            # = scripts/e2e.sh: starts nothing by hand, the fixture below starts the GUI

The GUI server runs in the main environment ($HPCQC_PY, default ~/.venvs/hpcqc/bin/python) on a free port.
On a WSL install without the browser's system libraries, scripts/e2e.sh unpacks libnss3/libnspr4/libasound2 into
~/.local/share/hpcqc-e2e (no sudo) and puts them on LD_LIBRARY_PATH.
Experiments created by the tests are named _e2e_* and removed afterwards.
"""

from __future__ import annotations

import html
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api", reason="Playwright not installed (see tests/e2e/conftest.py)")

from playwright.sync_api import sync_playwright  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ART = Path(__file__).parent / "artifacts"
PREFIX = "_e2e"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def start_server(port=None, env=None, log_name="gui_server.log"):
    """Start `hpcqc gui` (main environment) on `port` (free port if None) with extra environment variables;
    returns (process, base URL) once it answers. Jobs it starts are detached and survive stop_server()."""
    py = os.environ.get("HPCQC_PY", str(Path.home() / ".venvs" / "hpcqc" / "bin" / "python"))
    port = port or _free_port()
    ART.mkdir(parents=True, exist_ok=True)
    log = open(ART / log_name, "a")
    proc = subprocess.Popen([py, "-m", "hpcqc.cli", "gui", "--port", str(port)], cwd=str(ROOT), stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True,
                            env={**os.environ, **(env or {})})  # fmt: skip
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(base + "/api/catalog", timeout=5)
            return proc, base
        except Exception:  # noqa: BLE001
            if proc.poll() is not None:
                break
            time.sleep(0.5)
    proc.kill()
    pytest.fail(f"the GUI server did not start (tests/e2e/artifacts/{log_name})")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


@pytest.fixture(scope="session")
def gui():
    """The GUI server shared by the tests; stopped and cleaned up at the end."""
    proc, base = start_server()
    yield base
    stop_server(proc)
    for d in (ROOT / "results").glob(PREFIX + "*"):
        _stop_job(d)
        shutil.rmtree(d, ignore_errors=True)
    for f in (ROOT / "configs" / "gui").glob(PREFIX + "*.yaml"):
        f.unlink()


def _stop_job(d: Path):
    pid = d / "gui_job.pid"
    if pid.exists() and not (d / "gui_job.rc").exists():
        try:
            os.killpg(int(pid.read_text().strip()), 15)
        except (OSError, ValueError):
            pass


@pytest.fixture(scope="session")
def browser():
    with sync_playwright() as p:
        b = p.chromium.launch()
        yield b
        b.close()


class Shots:
    """Numbered screenshots of one test + an HTML report; image checks (not blank, changed)."""

    def __init__(self, page, name):
        self.page, self.dir, self.items = page, ART / name, []
        shutil.rmtree(self.dir, ignore_errors=True)
        self.dir.mkdir(parents=True)

    JUNK = re.compile(r"\bNaN\b|\bundefined\b|\[object Object\]|\d\.?\d*e-1[2-9]\b")

    def __call__(self, label, el=None, note=""):
        path = self.dir / f"{len(self.items) + 1:02d}_{label}.png"
        (el or self.page).screenshot(path=str(path))
        self.items.append((path.name, label, note))
        self._report()
        if "FAILED" not in label:  # every screenshot is also a check that the page shows no broken values
            text = self.page.locator("body").inner_text(timeout=10000)
            m = self.JUNK.search(text)
            near = text[max(0, m.start() - 80) : m.end() + 40] if m else ""
            assert not m, f"{path.name}: the page shows {m.group(0)!r} near {near!r}"
        return path

    def _report(self):
        rows = "".join(f'<figure><figcaption><b>{html.escape(lab)}</b> {html.escape(n)}</figcaption><img src="{f}"></figure>'  # noqa: E501
                       for f, lab, n in self.items)  # fmt: skip
        (self.dir / "report.html").write_text(
            f"<!doctype html><meta charset=utf-8><title>{self.dir.name}</title><style>body{{font:14px sans-serif;"
            f"margin:20px}}figure{{margin:0 0 24px}}img{{max-width:100%;border:1px solid #ccc}}</style>"
            f"<h1>{self.dir.name}</h1>{rows}")

    @staticmethod
    def stats(path):
        from PIL import Image, ImageStat

        im = Image.open(path).convert("L")
        st = ImageStat.Stat(im)
        return st.stddev[0], im

    def assert_not_blank(self, path, min_std=6.0):
        std, _ = self.stats(path)
        assert std > min_std, f"{path.name} looks blank (pixel stddev {std:.1f})"

    def assert_changed(self, a, b, min_diff=1.0):
        from PIL import ImageChops, ImageStat

        _, ia = self.stats(a)
        _, ib = self.stats(b)
        if ia.size != ib.size:
            return
        d = ImageStat.Stat(ImageChops.difference(ia, ib)).mean[0]
        assert d > min_diff, f"{b.name} did not change visibly from {a.name} (mean diff {d:.2f})"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    out = yield
    rep = out.get_result()
    setattr(item, "rep_" + rep.when, rep)


def new_page(browser, base, name):
    """A page in a fresh browser context, with JavaScript errors collected in page.js_errors."""
    ctx = browser.new_context(viewport={"width": 1600, "height": 1000})
    pg = ctx.new_page()
    pg.js_errors = []
    pg.on("pageerror", lambda e: pg.js_errors.append(str(e)))
    pg.base = base
    pg.shots = Shots(pg, name)
    return ctx, pg


@pytest.fixture()
def page(browser, gui, request):
    ctx = browser.new_context(viewport={"width": 1600, "height": 1000})
    pg = ctx.new_page()
    errors = []
    pg.on("pageerror", lambda e: errors.append(str(e)))
    pg.base = gui
    pg.shots = Shots(pg, request.node.name)
    yield pg
    rep = getattr(request.node, "rep_call", None)
    if rep is not None and rep.failed:  # the page as it was when the test failed
        try:
            pg.shots("zz_FAILED_here")
        except Exception:  # noqa: BLE001
            pass
    ctx.close()
    assert not errors, f"JavaScript errors on the page: {errors}"
