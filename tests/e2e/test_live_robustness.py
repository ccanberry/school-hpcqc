"""The Live banner must never show a wrong or stuck state. Each test drives a real run through the situations that
went wrong in practice, watches the banner the whole time (a sample every ~250 ms), and saves screenshots:

* Stop, then Run again: the old run must not be shown as the running one while the new launch starts, and the new
  run must count its steps from 0 (the page once kept reading the old file's offsets).
* The run process is killed (as the OOM killer does): the banner says so, with the reason, and never shows a red
  "no sign of life" for a process that is known to be gone.
* The GPU is not usable and the run falls back to the CPU: the banner says so (it once ran 4.7 h unnoticed).
* The GUI server restarts during a run: the page says it lost the server (amber, not red), then picks the run up
  again, and the job is re-attached.

The runs are weighted MaxCut-16, ADAPT-QAOA on the CPU (1-7 s per step), named _e2e_* and removed afterwards.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.request

from playwright.sync_api import expect

from conftest import new_page, start_server, stop_server

PREFIX = "_e2e"


def _api(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def _slow_cfg(name, device="cpu"):
    return {"name": name, "seeds_policy": "learn",
            "problems": [{"type": "maxcut", "n": 16, "graph": "3regular", "weighted": True, "seed": 9000}],
            "methods": [{"name": "adapt_qaoa", "params": {"p_max": 40}}],
            "backend": {"engine": "numpy", "device": device},
            "diagnostics": {"dla": {"enabled": False}, "metric_rank": False}, "output": {"plots": False}}  # fmt: skip


def _start(base, name, **kw):
    r = _api(base, "/api/run", {"cfg": _slow_cfg(name, **kw), "jobs": 1})
    assert r["ok"], r
    return r["job"]


def _job(base, name):
    js = [j for j in _api(base, "/api/jobs") if j["name"] == name]
    return js[-1] if js else None


def _stop(base, name):
    j = _job(base, name)
    if j and j["state"] == "running":
        _api(base, "/api/stop", {"id": j["id"]})


class Banner:
    """Reads the Live banner ("now" card) and keeps every sample, so a test can assert over the whole history."""

    BAD = ("no sign of life",)

    def __init__(self, page):
        self.page, self.samples = page, []

    def read(self):
        body = self.page.locator("#l-now-body")
        txt = body.inner_text(timeout=10000)
        st = self.page.locator("#l-now-body .now-run .st").first
        status = st.inner_text(timeout=2000).strip() if st.count() else ""
        m = re.search(r"(\d+) steps? done", txt)
        s = {"t": time.time(), "text": txt, "status": status, "steps": int(m.group(1)) if m else None,
             "starting": self.page.locator("#now-starting").count() > 0}  # fmt: skip
        self.samples.append(s)
        for bad in self.BAD:
            assert bad not in txt, f"the banner shows '{bad}':\n{txt}"
        whole = self.page.locator("main, body").first.inner_text(timeout=10000)
        junk = re.search(r"\bNaN\b|\bundefined\b|\[object Object\]|\d\.?\d*e-1[2-9]\b", whole)
        assert not junk, f"the page shows '{junk.group(0)}' near: {whole[max(0, junk.start() - 80): junk.end() + 40]!r}"
        if (s["steps"] or 0) >= 1:
            s["dir_label"] = self.page.locator("#l-dir option:checked").inner_text(timeout=2000)
        return s

    def wait(self, cond, timeout_s, what):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            s = self.read()
            if cond(s):
                return s
            self.page.wait_for_timeout(250)
        raise AssertionError(f"banner: {what} not seen in {timeout_s} s; last text:\n{self.samples[-1]['text']}")


def _open_live(page, name):
    page.goto(f"{page.base}/?dir=results/{name}#live")
    expect(page.locator("#l-dir")).to_have_value(f"results/{name}", timeout=30000)


def _children(pid):
    out = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out]


# ------------------------------------------------------------------------------------------ stop, run again
def test_stop_and_run_again_shows_only_the_new_run(page):
    S, name = page.shots, PREFIX + "_rerun"
    _start(page.base, name)
    _open_live(page, name)
    b = Banner(page)
    s = b.wait(lambda s: s["status"] == "running" and (s["steps"] or 0) >= 4, 120, "4 steps of the first launch")
    n_old = s["steps"]
    S("first_launch_running")

    page.once("dialog", lambda d: d.accept())
    page.click("#l-stop")
    expect(page.locator("#l-job .pill")).to_contain_text("stopped", timeout=20000)
    s = b.wait(lambda s: "Stopped with the Stop button" in s["text"], 20, "the stop reason")
    assert s["status"] == "stopped", s
    expect(page.locator("#l-queue-card")).to_be_hidden(timeout=10000)
    S("stopped_with_reason")

    page.once("dialog", lambda d: d.accept())
    page.click("#l-rerun")
    # from the click on: every sample is "starting" or the NEW run (its own step count, from 0 up)
    seen = []
    s = None
    t0 = time.time()
    while time.time() - t0 < 120:
        s = b.read()
        if s["starting"]:
            seen.append(("starting", None))
        elif s["status"] == "running":
            seen.append(("running", s["steps"]))
            if (s["steps"] or 0) >= 2:
                break
        page.wait_for_timeout(250)
        if len(seen) == 4:
            S("after_run_again")
    running = [n for k, n in seen if k == "running"]
    assert running, f"the new run never showed as running: {seen[-5:]}"
    first = running[0]
    assert first is None or first <= 1, f"after Run again the banner showed {first} steps (old launch had {n_old})"
    assert all((a or 0) <= (c or 0) for a, c in zip(running, running[1:])), f"step count went back: {running}"
    S("new_launch_counts_from_zero")
    _stop(page.base, name)


# ------------------------------------------------------------------------------------------ killed process
def test_killed_process_is_reported(page):
    S, name = page.shots, PREFIX + "_kill"
    _start(page.base, name)
    _open_live(page, name)
    b = Banner(page)
    b.wait(lambda s: s["status"] == "running" and (s["steps"] or 0) >= 2, 120, "2 steps")
    S("running")
    kids = _children(_job(page.base, name)["pid"])  # the wrapper's child is the run (python -m hpcqc.cli run ...)
    assert kids, "no run process under the job wrapper"
    for k in kids:
        os.kill(k, signal.SIGKILL)  # what the OOM killer does
    expect(page.locator("#l-job .pill")).to_contain_text("failed", timeout=30000)
    s = b.wait(lambda s: "killed by the system" in s["text"], 30, "the kill reason")
    assert "exit code 137" in s["text"] and s["status"] == "stopped", s
    S("killed_with_reason")
    assert "starting" not in b.read().get("dir_label", ""), "the folder list still says (starting…)"
    # the reason stays (no flip to a red 'no sign of life' later)
    for _ in range(12):
        b.read()
        page.wait_for_timeout(250)


# ------------------------------------------------------------------------------------------ GPU fallback
def test_gpu_fallback_is_shown(browser):
    proc, base = start_server(env={"HPCQC_SIMULATE_GPU_FULL": "1"}, log_name="gui_server_fallback.log")
    ctx, page = new_page(browser, base, "test_gpu_fallback_is_shown")
    name = PREFIX + "_fallback"
    try:
        _start(base, name, device="auto")
        _open_live(page, name)
        b = Banner(page)
        b.wait(lambda s: s["status"] == "running" and (s["steps"] or 0) >= 1, 120, "the first step")
        expect(page.locator("#l-now-body .now-fallback")).to_be_visible(timeout=20000)
        expect(page.locator("#l-now-body .now-fallback")).to_contain_text("continues on the CPU")
        expect(page.locator("#l-now-body .badge.warn")).to_contain_text("GPU not usable")
        page.shots("fallback_warning")
        assert not page.js_errors, page.js_errors
    finally:
        _stop(base, name)
        ctx.close()
        stop_server(proc)


# ------------------------------------------------------------------------------------------ server restart
def test_server_restart_during_a_run(browser):
    proc, base = start_server(log_name="gui_server_restart.log")
    port = int(base.rsplit(":", 1)[1])
    ctx, page = new_page(browser, base, "test_server_restart_during_a_run")
    name = PREFIX + "_restart"
    try:
        _start(base, name)
        _open_live(page, name)
        b = Banner(page)
        s = b.wait(lambda s: s["status"] == "running" and (s["steps"] or 0) >= 2, 120, "2 steps")
        page.shots("before_restart")
        stop_server(proc)
        s = b.wait(lambda s: "has not heard from the GUI server" in s["text"], 30, "the lost-server note")
        page.shots("server_gone")
        n_before = s["steps"] or 0
        proc, base2 = start_server(port=port, log_name="gui_server_restart.log")
        assert base2 == base
        s = b.wait(lambda s: s["status"] == "running" and "progressing" in s["text"] and (s["steps"] or 0) > n_before,
                   120, "the run progressing again after the restart")  # fmt: skip
        expect(page.locator("#l-job .pill")).to_contain_text("running", timeout=20000)  # job re-attached
        page.shots("after_restart")
        assert not page.js_errors, page.js_errors
    finally:
        _stop(base, name)
        ctx.close()
        stop_server(proc)

