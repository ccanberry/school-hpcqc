"""User flows through the GUI in a real browser, with a screenshot after every step (tests/e2e/artifacts/<test>/,
open report.html there). Each test clicks and types like a person, asserts what the page shows, and checks the
screenshots: key regions are not blank, and change when they should (canvas after clicks, picture after the step
slider moves, theme switch)."""

from __future__ import annotations

import json
import time
import urllib.request

from playwright.sync_api import expect

PREFIX = "_e2e"


def _api(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())


def _wait_runs_done(page, n, timeout_s=240):
    """Wait until n runs are listed and none is still running."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        rows = page.locator("#l-runs .run-row")
        if rows.count() >= n and page.locator("#l-runs .st.running").count() == 0:
            return
        page.wait_for_timeout(1000)
    raise AssertionError(f"runs not finished after {timeout_s} s")


def _next(page):
    page.click("#w-next")
    page.wait_for_timeout(300)


def _builder(page, fam):
    """Open the folded "Build your own problem" box and choose the problem type (already chosen when the selected
    methods allow only one type)."""
    page.evaluate("document.querySelector('#b-box').open = true")
    page.click(f'[data-fam="{fam}"]')


# ------------------------------------------------------------------------------------------ the main flow
def test_wizard_build_run_and_watch(page):
    S = page.shots
    page.goto(page.base + "/#configure")
    page.wait_for_selector('[data-m="adapt_qaoa"]')
    S("01_wizard_start")

    # step 1: find and pick the method, open its advanced settings, limit the steps
    page.fill("#m-search", "adapt_qaoa")
    page.click('[data-m="adapt_qaoa"]')
    expect(page.locator("#m-selected")).to_contain_text("adapt_qaoa")
    page.click("#m-selected [data-adv]")
    p_max = page.locator('#m-selected input[data-k="p_max"]')
    p_max.fill("3")
    p_max.press("Tab")
    expect(page.locator("#m-selected [data-adv]")).to_contain_text("hide")
    S("method_picked_p_max_3")

    # step 2: QAOA builder: set the parameters, Create, the classical optimum is drawn in red, add
    _next(page)
    _builder(page, "qaoa")
    page.click('#b-mode button[data-v="maxcut"]')
    page.fill("#b-n", "8")
    page.select_option("#b-kind", "3regular")
    canvas_empty = S("maxcut_not_created", page.locator("#b-svg"))
    page.click("#b-create")
    expect(page.locator(".b-info")).to_contain_text("8 qubits")
    expect(page.locator(".b-info")).to_contain_text("maximum cut")
    canvas_graph = S("maxcut_created", page.locator("#b-svg"))
    S.assert_changed(canvas_empty, canvas_graph)
    page.click("#b-add")
    expect(page.locator("#p-selected")).to_contain_text("maxcut")

    page.click('#b-mode button[data-v="tsp"]')
    page.fill("#b-n", "5")
    page.fill("#b-seed", "9101")
    page.click("#b-create")
    expect(page.locator(".b-info")).to_contain_text("tsp5f-s9101")  # the same instance as preset tsp5f
    expect(page.locator(".b-info")).to_contain_text("17 qubits")
    expect(page.locator(".b-tour.opt")).to_have_count(1)
    S("tsp5_created")
    page.click("#b-add")
    expect(page.locator("#p-selected .sel-card")).to_have_count(2)
    S("two_problems_selected")

    # step 3: the estimate and the recommended setup
    _next(page)
    expect(page.locator("#r-est")).to_contain_text("Recommended device", timeout=180000)
    expect(page.locator("#r-est")).to_contain_text("worst case")
    expect(page.locator("#r-est .est-tbl tr")).to_have_count(3)  # header + 2 runs
    S("resources_estimate")

    # step 4: name the experiment; the advanced box holds the diagnostics
    _next(page)
    page.fill("#c-name", PREFIX + "_flow")
    page.locator("details.adv summary").last.click()
    expect(page.locator("#c-dla")).to_be_checked()
    S("plots_and_scope")

    # step 5: review and run -> Live opens on the right folder
    _next(page)
    expect(page.locator("#v-out")).to_contain_text("adapt_qaoa", timeout=60000)
    S("review")
    page.click("#btn-run")
    try:
        page.wait_for_function("location.hash === '#live'", timeout=60000)
    except Exception:
        S("run_click_did_not_open_live")
        raise
    expect(page.locator("#l-dir")).to_have_value(f"results/{PREFIX}_flow", timeout=20000)
    page.wait_for_selector("#l-runs .run-row", timeout=60000)
    S("live_running", note="the 'now' banner shows the phase while runs go")
    _wait_runs_done(page, 2)
    expect(page.locator("#l-now-body")).to_contain_text("finished", timeout=30000)  # the selected run's status
    S("live_finished")

    # the problem picture of each run, and the step slider
    page.locator("#l-runs .run-row", has_text="maxcut").first.click()
    expect(page.locator("#pv-body svg")).to_be_visible()
    expect(page.locator("#pv-body")).to_contain_text("Most likely cuts")
    pic_last = S("maxcut_picture_last_step", page.locator("#pv-body"))
    S.assert_not_blank(pic_last)
    page.eval_on_selector("#i-range", "el => { el.value = 0; el.dispatchEvent(new Event('input')); }")
    expect(page.locator("#pv-sub")).to_contain_text("step 0")
    pic_first = S("maxcut_picture_step_0", page.locator("#pv-body"))
    S.assert_changed(pic_first, pic_last, min_diff=0.3)

    page.locator("#l-runs .run-row", has_text="tsp").first.click()
    expect(page.locator("#pv-body")).to_contain_text("City × position")
    S.assert_not_blank(S("tsp_picture", page.locator("#pv-body")))

    # hover text on a number
    page.locator(".kpi").first.hover()
    tip = page.locator(".tipbox")
    expect(tip).to_be_visible(timeout=3000)
    expect(tip).to_contain_text("Steps taken")
    S("hover_description")

    # right-click a run: the method panel with its tabs
    page.locator("#l-runs .run-row").first.click(button="right")
    expect(page.locator("#ctx-menu")).to_be_visible()
    S("right_click_menu")
    page.click('#ctx-menu button[data-t="summary"]')
    expect(page.locator("#drawer-body .mp-tabs")).to_be_visible()
    expect(page.locator("#drawer-body")).to_contain_text("Zhu")  # adapt_qaoa's paper
    S("method_panel_summary")
    page.click('.mp-tabs button[data-t="how"]')
    expect(page.locator("#drawer-body")).to_contain_text("ADAPT loop")
    S("method_panel_how")
    page.click('.mp-tabs button[data-t="paper"]')
    expect(page.locator("#drawer-body").locator("a, iframe").first).to_be_visible()
    S("method_panel_paper")
    page.keyboard.press("Escape")

    # dark theme
    light = S("theme_light")
    page.click("#theme")
    page.wait_for_timeout(500)
    dark = S("theme_dark")
    S.assert_changed(light, dark, min_diff=20)


# ------------------------------------------------------------------------------------------ compare
def test_compare_two_experiments(page):
    S = page.shots
    for name, preset in ((PREFIX + "_a", "maxcut6"), (PREFIX + "_b", "maxcut6u")):
        cfg = {"name": name, "seeds_policy": "learn", "problems": [{"preset": preset}],
               "methods": [{"name": "adapt_qaoa", "params": {"p_max": 3}}],
               "diagnostics": {"dla": {"enabled": False}}, "output": {"plots": False}}  # fmt: skip
        assert _api(page.base, "/api/run", {"cfg": cfg, "jobs": 1})["ok"]
    page.goto(f"{page.base}/?dir=results/{PREFIX}_a#live")
    _wait_runs_done(page, 1)
    t0 = time.time()
    while time.time() - t0 < 120:  # the second experiment finished too
        if _api(page.base, "/api/live", {"dir": f"results/{PREFIX}_b", "offsets": {}})["runs"]:
            break
        time.sleep(1)
    S("one_experiment")
    page.click("#l-compare")
    row = page.locator(".cmp-row", has_text=PREFIX + "_b")
    expect(row).to_be_visible(timeout=30000)  # the picker lists every result folder first
    row.locator("input").check()
    S("compare_picker")
    page.click("#cmp-apply")
    expect(page.locator("#l-extra")).to_contain_text(PREFIX + "_b")
    expect(page.locator("#l-colorby button.on")).to_have_text("experiment")
    expect(page.locator("#l-legend span")).to_have_count(2, timeout=20000)
    expect(page.locator("#l-runs .exp-sep")).to_have_count(2)
    S.assert_not_blank(S("compared_charts"))
    page.click("#l-extra [data-x]")
    expect(page.locator("#l-extra .chip")).to_have_count(0)
    S("comparison_cleared")


# ------------------------------------------------------------------------------------------ QAOA builder details
def _set_range(page, sel, v):
    page.eval_on_selector(sel, f"el => {{ el.value = {v}; el.dispatchEvent(new Event('input')); "
                          "el.dispatchEvent(new Event('change')); }")  # fmt: skip


def test_builder_create_shows_the_classical_optimum(page):
    """MaxCut: connectivity p (1 = complete, 0 = a tree), weighted or not; TSP: n cities, the harness's own
    instance. Create draws the instance with its classical optimum in red; changing a parameter marks the picture
    stale and disables Add until Create is pressed again; a bad parameter shows an error, not a broken page."""
    S = page.shots
    page.goto(page.base + "/#configure")
    page.wait_for_selector('[data-m="adapt_qaoa"]')
    page.click('[data-m="adapt_qaoa"]')
    _next(page)
    _builder(page, "qaoa")
    page.click('#b-mode button[data-v="maxcut"]')
    expect(page.locator("#b-add")).to_be_disabled()
    info = page.locator(".b-info")
    page.fill("#b-n", "6")
    _set_range(page, "#b-p", 1)
    expect(page.locator("#b-pv")).to_have_text("1.00")
    page.click("#b-create")
    expect(info).to_contain_text("maxcut6w-connected1-s9000")
    expect(info).to_contain_text("15 edges")  # p = 1: complete
    expect(page.locator(".b-edge.opt")).to_have_count(9)  # complete K6: the best cut is 3|3 = 9 edges
    S("maxcut_complete")
    _set_range(page, "#b-p", 0)
    expect(info).to_contain_text("parameters changed")
    expect(page.locator("#b-add")).to_be_disabled()
    page.select_option("#b-wmode", "unit")
    page.click("#b-create")
    expect(info).to_contain_text("5 edges")  # p = 0: a random spanning tree
    expect(info).to_contain_text("maximum cut 5")  # a tree is bipartite: every edge is cut
    expect(page.locator(".b-edge.opt")).to_have_count(5)
    expect(page.locator("#b-add")).to_be_enabled()
    S("maxcut_tree")
    page.select_option("#b-kind", "3regular")
    page.fill("#b-n", "7")
    page.click("#b-create")
    expect(page.locator(".b-info .alert.bad")).to_be_visible()  # 3-regular needs an even number of nodes
    S("maxcut_error")

    page.click('#b-mode button[data-v="tsp"]')
    page.fill("#b-n", "6")
    page.fill("#b-seed", "9102")
    page.click("#b-create")
    expect(info).to_contain_text("tsp6f-s9102")
    expect(info).to_contain_text("26 qubits")  # (6-1)^2 + 1 ancilla
    expect(page.locator(".b-road")).to_have_count(15)  # every pair connected
    expect(page.locator(".b-tour.opt")).to_have_count(1)
    S("tsp6_created")
    page.click("#b-add")
    expect(page.locator("#p-selected")).to_contain_text("tsp")


# ------------------------------------------------------------------------------------------ VQE builder
def test_vqe_builder_and_method_panel(page):
    S = page.shots
    page.goto(page.base + "/#configure")
    page.wait_for_selector('[data-m="ceo_adapt"]')
    page.locator('[data-m="adapt_vqe"]').click(button="right")  # right-click a method tile
    expect(page.locator("#ctx-menu")).to_be_visible()
    page.click('#ctx-menu button[data-t="paper"]')
    expect(page.locator("#drawer-body")).to_contain_text("adaptive variational algorithm")  # Grimsley 2019
    S("adapt_vqe_paper_tab")
    page.keyboard.press("Escape")

    page.click('[data-m="ceo_adapt"]')
    expect(page.locator("#m-selected [data-adv]")).to_contain_text("paper defaults")  # settings collapsed
    S("ceo_adapt_selected")
    _next(page)
    _builder(page, "vqe")
    page.wait_for_selector('[data-mol="H2"]')
    page.click('[data-mol="H6"]')
    expect(page.locator(".b-info")).to_contain_text("12 qubits")
    expect(page.locator(".b-info")).to_contain_text("CPU recommended")
    S("molecule_h6")
    page.click('[data-mol="H8"]')
    expect(page.locator(".b-info")).to_contain_text("16 qubits")
    expect(page.locator(".b-info")).to_contain_text("GPU recommended")
    S("molecule_h8")
    page.click("#b-add")
    expect(page.locator("#p-selected")).to_contain_text("molecule")
    expect(page.locator(".toast").last).to_contain_text("H8 molecule")
    page.click('#b-vkind button[data-v="spin"]')
    page.eval_on_selector("#b-spinn", "el => { el.value = 10; el.dispatchEvent(new Event('input')); }")
    expect(page.locator(".b-info")).to_contain_text("10 qubits")
    S("spin_chain_10")
    _next(page)
    expect(page.locator("#r-est")).to_contain_text("GPU", timeout=180000)  # H8 runs on the GPU
    S("estimate_h8")


# ------------------------------------------------------------------------------------------ every method panel
def test_every_method_panel_renders(page):
    """Right-click every method of the catalogue and open every tab of its panel: each tab has content and no
    broken values (NaN, undefined, [object Object]). One screenshot per family."""
    import re

    S = page.shots
    junk = re.compile(r"\bNaN\b|\bundefined\b|\[object Object\]")
    cat = _api(page.base, "/api/catalog")
    names = list(cat["methods"]) if isinstance(cat["methods"], dict) else [m["name"] for m in cat["methods"]]
    page.goto(page.base + "/#configure")
    page.wait_for_selector('[data-m="adapt_qaoa"]')
    shot_fams = set()
    problems = []
    for name in names:
        page.fill("#m-search", name)
        tile = page.locator(f'[data-m="{name}"]').first
        tile.wait_for(state="visible", timeout=10000)
        tile.click(button="right")
        page.locator('#ctx-menu button[data-t]').first.click()
        tabs = page.locator("#drawer-body .mp-tabs button")
        expect(tabs.first).to_be_visible(timeout=10000)
        for i in range(tabs.count()):
            t = tabs.nth(i)
            label = t.inner_text()
            t.click()
            body = page.locator("#drawer-body .mp-body")
            txt = body.inner_text(timeout=10000).strip()
            has_media = body.locator("iframe, a, pre, img, table").count() > 0
            if not txt and not has_media:
                problems.append(f"{name} / {label}: empty")
            m = junk.search(txt)
            if m:
                near = txt[max(0, m.start() - 60) : m.end() + 30]
                problems.append(f"{name} / {label}: shows {m.group(0)!r} near {near!r}")
        fam = name.split("_")[0]
        if len(shot_fams) < 6 and fam not in shot_fams:
            shot_fams.add(fam)
            S(f"panel_{name}")
        page.keyboard.press("Escape")
    assert not problems, "method panels with problems:\n" + "\n".join(problems)


# ------------------------------------------------------------------------------------------ results tab
def test_results_tab_compare_figures_and_open_live(page):
    S, name = page.shots, PREFIX + "_res"
    cfg = {"name": name, "seeds_policy": "learn", "problems": [{"preset": "maxcut6"}],
           "methods": [{"name": "adapt_qaoa", "params": {"p_max": 3}}, {"name": "qaoa", "params": {"p": 2}}],
           "diagnostics": {"dla": {"enabled": False}}, "output": {"plots": False}}  # fmt: skip
    assert _api(page.base, "/api/run", {"cfg": cfg, "jobs": 1})["ok"]
    t0 = time.time()
    while time.time() - t0 < 120:  # both runs finished (their JSON exists)
        js = [j for j in _api(page.base, "/api/jobs") if j["name"] == name]
        if js and js[-1]["state"] != "running":
            break
        time.sleep(1)
    assert js[-1]["state"] == "done", js[-1]
    page.goto(page.base + "/#results")
    page.fill("#r-search", name)
    box = page.locator(f'#r-dirs input[data-d="results/{name}"]')
    expect(box).to_be_visible(timeout=30000)
    box.check()
    expect(page.locator("#r-sel")).to_contain_text("1 selected")
    S("folder_ticked")
    page.click("#r-go")
    expect(page.locator("#r-cmp table")).to_be_visible(timeout=60000)
    expect(page.locator("#r-runs table tr")).to_have_count(3, timeout=20000)  # header + 2 runs
    expect(page.locator("#r-cmp")).to_contain_text("adapt_qaoa")
    expect(page.locator("#r-cmp")).to_contain_text("qaoa")
    S("compared")
    page.click("#r-figs")
    expect(page.locator("#r-figures img").first).to_be_visible(timeout=120000)
    S.assert_not_blank(S("figures", page.locator("#r-figures")))
    page.click("#r-open-live")
    expect(page.locator("#l-dir")).to_have_value(f"results/{name}", timeout=20000)
    expect(page.locator("#l-runs .run-row")).to_have_count(2, timeout=30000)
    s = page.locator("#l-now-body").inner_text()
    assert "Nothing is running right now" in s and "finished" in s, s
    S("opened_in_live")
