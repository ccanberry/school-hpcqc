"""Browser tests of the Live view's "In the graphs" box: runs of several folders on the same charts, each with its own
colour; the detail panels follow the run clicked last; runs and folders can be deleted; the panels collapse."""

from __future__ import annotations

import re
import shutil
import time

from playwright.sync_api import expect
from test_user_flows import _api

from conftest import PREFIX, ROOT


def _start(base, name, presets, **dla):
    cfg = {"name": name, "seeds_policy": "learn", "problems": [{"preset": p} for p in presets],
           "methods": [{"name": "ceo_adapt", "params": {"p_max": 3}}, {"name": "geo_adapt", "params": {"p_max": 3}}],
           "diagnostics": {"dla": {"enabled": False, **dla}}, "output": {"plots": False}}  # fmt: skip
    r = _api(base, "/api/run", {"cfg": cfg, "jobs": 2})
    assert r["ok"], r
    t0 = time.time()
    while time.time() - t0 < 120:
        js = [j for j in _api(base, "/api/jobs") if j["name"] == name]
        if js and js[-1]["state"] != "running":
            assert js[-1]["state"] == "done", js[-1]["log_tail"]
            return
        time.sleep(0.5)
    raise AssertionError(f"{name} did not finish")


def _chips(page):
    return page.locator("#l-picked .pick")


def _colours(page):
    return page.eval_on_selector_all("#l-picked .pick > i", "els => els.map(e => getComputedStyle(e).borderTopColor)")


def test_pick_runs_from_several_folders(page):
    S = page.shots
    a, b = PREFIX + "_ga", PREFIX + "_gb"
    _start(page.base, a, ["h2", "h4"])
    _start(page.base, b, ["h4"])
    page.goto(f"{page.base}/?dir=results/{a}#live")
    rows = page.locator("#l-runs .run-row")
    expect(rows).to_have_count(4, timeout=30000)
    expect(_chips(page)).to_have_count(1)  # a finished folder: only the first run, the user adds the others
    h4 = page.locator("#l-runs .run-row", has_text="h4")
    h4.filter(has_text="ceo_adapt").locator(".run-add").click()
    expect(_chips(page)).to_have_count(2)
    S("two_runs_of_one_folder")

    # another folder: the picked runs stay, its runs are listed, + adds one
    page.select_option("#l-dir", f"results/{b}")
    expect(rows).to_have_count(2, timeout=30000)
    expect(_chips(page)).to_have_count(2)
    rows.filter(has_text="geo_adapt").click()  # a click adds it and makes it the active run
    expect(_chips(page)).to_have_count(3)
    expect(page.locator("#l-picked .pick.active")).to_contain_text("geo_adapt")
    expect(page.locator("#i-title")).to_contain_text("geo_adapt · h4")
    cols = _colours(page)
    assert len(set(cols)) == 3, cols
    S.assert_not_blank(S("three_runs_of_two_folders", page.locator("#l-charts")))

    # save: a picture, a vector graphic, the numbers, and all graphs in one picture; in the folder being shown
    out = ROOT / "results" / b / "graphs"
    for kind, ext in (("picture (PNG)", "png"), ("vector graphic (SVG)", "svg"), ("numbers (CSV)", "csv")):
        page.locator('#l-charts .chart-card[data-c="q_step"]').click(button="right", position={"x": 60, "y": 12})
        page.locator("#ctx-menu button", has_text=kind).click()
        expect(page.locator(".toast").last).to_contain_text("." + ext, timeout=15000)
        (f,) = out.glob(f"energy-error*per-step*.{ext}")
        assert f.stat().st_size > 500
        if ext == "svg":
            text = f.read_text(encoding="utf-8")
            assert "var(--" not in text and text.count("<path") >= 3 and "geo_adapt" in text
        if ext == "csv":
            lines = f.read_text().splitlines()
            assert lines[0].startswith("experiment,run_id,line,step") and len({x.split(",")[1] for x in lines[1:]}) == 3
    page.click("#l-save-all")
    expect(page.locator(".toast").last).to_contain_text("all-graphs", timeout=15000)
    assert next(out.glob("all-graphs*.png")).stat().st_size > 20000

    # every detail panel follows the run clicked last
    page.locator("#l-picked .pick", has_text="ceo_adapt · h4").click()
    for el in ("#i-title", "#t-sub", "#pv-sub"):
        expect(page.locator(el)).to_contain_text("ceo_adapt · h4", timeout=10000)
    expect(page.locator("#i-body")).to_contain_text("chosen", timeout=10000)
    S("details_of_the_active_run")

    # − takes a run out; the others keep their colours
    page.locator("#l-picked .pick").first.locator("button").click()
    expect(_chips(page)).to_have_count(2)
    assert _colours(page) == cols[1:]

    # panels collapse and stay collapsed after a reload
    for card in ("pv-card", "i-card", "t-card", "c-card"):
        page.click(f'[data-collapse="{card}"]')
        expect(page.locator(f"#{card}")).to_have_class(re.compile("collapsed"))
    S("panels_collapsed")
    page.reload()
    expect(page.locator("#i-card")).to_have_class(re.compile("collapsed"), timeout=20000)
    page.click('[data-collapse="i-card"]')
    expect(page.locator("#i-card")).not_to_have_class(re.compile("collapsed"))


def test_dim_dla_of_the_picked_runs_only_fills_live(page):
    """Runs made without dim(DLA): its graph is switched on and filled for the picked runs; nothing runs again."""
    name = PREFIX + "_ge"
    _start(page.base, name, ["h2", "h4"])
    before = {p.name: p.read_text() for p in (ROOT / "results" / name).glob(f"{name}*.json")}
    page.goto(f"{page.base}/?dir=results/{name}#live")
    expect(_chips(page)).to_have_count(1, timeout=30000)
    page.locator('#l-chartpick .chip[data-c="dla"]').click()  # the graph is off
    card = page.locator('#l-charts .chart-card[data-c="dla"]')
    expect(card).to_be_hidden()
    page.locator("#l-runs .run-row", has_text="h4").filter(has_text="geo_adapt").locator(".run-add").click()
    expect(page.locator("#l-dla")).to_contain_text("2 runs")
    _api(page.base, "/api/dla_jobs", {"parallel": 1})  # one after another: one runs, one waits
    page.click("#l-dla")
    queue = page.locator("#l-queue .q-row")
    expect(queue).to_have_count(2)
    expect(queue.nth(0)).to_contain_text("running")
    expect(queue.nth(1)).to_contain_text("waiting 1")
    page.shots("queue")
    expect(card).to_be_visible()
    expect(page.locator("#l-dla")).to_be_hidden(timeout=60000)
    page.wait_for_function("""() => S.charts.dla.series.length === 2
        && S.charts.dla.series.every(s => s.pts.length > 1 && s.pts.every(p => p[1] !== null))""", timeout=60000)
    page.shots("dla_filled")
    expect(page.locator("#l-queue-card")).to_be_hidden(timeout=60000)
    t0 = time.time()
    while any(x["state"] in ("running", "waiting") for x in _api(page.base, "/api/dla_jobs")["items"]):
        assert time.time() - t0 < 60
        time.sleep(0.3)
    changed = {n for n, t in before.items() if (ROOT / "results" / name / n).read_text() != t}
    assert len(changed) == 2 and len([j for j in _api(page.base, "/api/jobs") if j["name"] == name]) == 1


def test_a_started_experiment_fills_the_graphs_and_clear_empties_them(page):
    name = PREFIX + "_gc"
    cfg = {"name": name, "seeds_policy": "learn", "problems": [{"preset": "h6"}],
           "methods": [{"name": "ceo_adapt", "params": {"p_max": 12}}, {"name": "adapt_vqe", "params": {"p_max": 12}}],
           "diagnostics": {"dla": {"enabled": False}}, "output": {"plots": False}}  # fmt: skip
    assert _api(page.base, "/api/run", {"cfg": cfg, "jobs": 2})["ok"]
    page.goto(f"{page.base}/?dir=results/{name}#live")
    expect(_chips(page)).to_have_count(2, timeout=60000)  # running: both runs join by themselves
    page.click("#l-clear")
    expect(_chips(page)).to_have_count(0)
    page.wait_for_timeout(2500)  # the next polls do not put them back
    expect(_chips(page)).to_have_count(0)
    page.click("#l-add-all")
    expect(_chips(page)).to_have_count(2)


def test_experiments_wait_in_the_queue(page):
    """While one experiment runs, others can be added; they wait, can change order, and start by themselves."""
    a, b, c = (PREFIX + x for x in ("_qa", "_qb", "_qc"))

    def cfg(name, preset, p_max):
        return {"name": name, "seeds_policy": "learn", "problems": [{"preset": preset}],
                "methods": [{"name": "ceo_adapt", "params": {"p_max": p_max}}],
                "diagnostics": {"dla": {"enabled": False}}, "output": {"plots": False}}  # fmt: skip

    t0 = time.time()
    while any(j["state"] == "running" for j in _api(page.base, "/api/jobs")):  # left over from the test before
        assert time.time() - t0 < 90
        time.sleep(0.5)
    assert "job" in _api(page.base, "/api/run", {"cfg": cfg(a, "h6", 25)})
    page.goto(page.base + "/#configure")
    page.wait_for_function("document.querySelector('#btn-run').textContent.includes('Add to queue')", timeout=30000)
    assert _api(page.base, "/api/run", {"cfg": cfg(b, "h2", 2)})["queued"] == 1
    assert _api(page.base, "/api/run", {"cfg": cfg(c, "h2", 2)})["queued"] == 2
    assert not _api(page.base, "/api/run", {"cfg": cfg(c, "h2", 2)})["ok"]  # the same name twice
    page.goto(f"{page.base}/?dir=results/{a}#live")
    rows = page.locator("#l-queue .q-row")
    expect(rows).to_have_count(3, timeout=20000)
    expect(rows.nth(1)).to_contain_text(b)
    page.locator("#l-queue [data-first]").click()
    expect(rows.nth(1)).to_contain_text(c)
    page.shots("experiments_waiting")
    assert not (ROOT / "results" / b).exists()
    t0 = time.time()
    while len([j for j in _api(page.base, "/api/jobs") if j["name"] in (a, b, c) and j["state"] == "done"]) < 3:
        assert time.time() - t0 < 150
        time.sleep(1)
    t = {j["name"]: j["started"] for j in _api(page.base, "/api/jobs")}
    assert t[a] < t[c] < t[b]
    expect(page.locator("#l-queue-card")).to_be_hidden(timeout=20000)


def test_delete_a_run_and_the_folder(page):
    name = PREFIX + "_gd"
    _start(page.base, name, ["h2"])
    page.on("dialog", lambda d: d.accept())
    page.goto(f"{page.base}/?dir=results/{name}#live")
    rows = page.locator("#l-runs .run-row")
    expect(rows).to_have_count(2, timeout=30000)
    folder, trash = ROOT / "results" / name, ROOT / "results" / "_deleted"
    try:
        rows.filter(has_text="geo_adapt").click(button="right")
        page.shots("run_menu")
        page.click("#ctx-menu >> text=Delete run…")
        expect(rows).to_have_count(1, timeout=10000)
        assert not list(folder.glob("*geo_adapt*")) and not list(folder.glob("live/*geo_adapt*"))
        assert len(list(folder.glob("*ceo_adapt*.json"))) == 1
        moved = list(trash.glob(f"{name}-runs-*"))
        assert len(moved) == 1 and list(moved[0].glob("*geo_adapt*.json")) and list(moved[0].glob("live/*.jsonl"))
        page.wait_for_timeout(2500)
        expect(rows).to_have_count(1)  # the polls do not bring it back
        # run again: the old result moves away, the run comes back by itself
        rows.filter(has_text="ceo_adapt").click(button="right")
        page.click("#ctx-menu >> text=Run again…")
        t0 = time.time()
        while [j["state"] for j in _api(page.base, "/api/jobs") if j["name"] == name] != ["done", "done"]:
            assert time.time() - t0 < 90
            time.sleep(0.3)
        expect(rows.filter(has_text="ceo_adapt").locator(".st")).to_have_text("✓ target", timeout=60000)
        expect(rows).to_have_count(1)
        for _ in range(15):  # the page hears of it with its next poll; a busy computer needs a few seconds
            page.click("#l-dir", button="right")
            if page.locator("#ctx-menu >> text=Delete folder…").count():
                break
            page.keyboard.press("Escape")
            page.wait_for_timeout(1000)
        page.shots("folder_menu")
        page.click("#ctx-menu >> text=Delete folder…")
        expect(page.locator(f'#l-dir option[value="results/{name}"]')).to_have_count(0, timeout=15000)
        assert not folder.exists()
    finally:
        for p in trash.glob(f"{name}-*"):
            shutil.rmtree(p, ignore_errors=True)
