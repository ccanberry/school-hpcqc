"""Browser tests of the GUI features added in December 2026: the problem list filtered by the method type, the
"Your experiment" bar, the dim(DLA) switch of the estimate, light ("slim") finished runs in Live that load in full
when selected, collapsible Runs cards, deleting an experiment with the bin icon, and Explore on packed data. The last
test opens the largest result folders of this machine, if they are there, to catch slow or crashing pages."""

from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

import pytest
from playwright.sync_api import expect
from test_user_flows import _api, _next

from conftest import PREFIX, ROOT


def _done(base, name, timeout_s=180):
    """Wait until the last launch of experiment `name` has ended; returns its job record."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        js = [j for j in _api(base, "/api/jobs") if j["name"] == name]
        if js and js[-1]["state"] != "running":
            return js[-1]
        time.sleep(1)
    raise AssertionError(f"{name} did not finish in {timeout_s} s")


def _pick_method(page, name):
    page.fill("#m-search", name)
    page.click(f'[data-m="{name}"]')
    page.fill("#m-search", "")


# ------------------------------------------------------------------------------------------ Configure
def test_parallel_default_sequential_gpu_and_quick_review(page):
    """16 runs at a time by default, GPU runs one after another unless the switch is off; the review of a 16-qubit
    molecule answers at once (it used to rebuild the molecule, 14 s) and the YAML shows every choice."""
    S = page.shots
    page.goto(page.base + "/#configure")
    page.wait_for_selector('[data-m="ceo_adapt"]')
    _pick_method(page, "ceo_adapt")
    _pick_method(page, "geo_adapt")
    _next(page)
    page.click('#p-presets .tile[data-p="h8_stretched"]', timeout=60000)
    _next(page)
    expect(page.locator("#r-est .est-opt")).to_have_count(2, timeout=5000)
    cores = os.cpu_count() or 1
    expect(page.locator("#c-jobs-v")).to_have_text(str(min(16, cores)))
    expect(page.locator("#r-est")).to_contain_text("one after another")
    page.evaluate("document.querySelector('#adv-res').open = true")
    S("resources_default")
    page.click("label:has(#c-seq)")
    expect(page.locator("#r-est")).to_contain_text("2 at a time", timeout=5000)
    S("gpu_parallel")
    page.fill("#c-wall", "86400")
    _next(page)
    page.fill("#c-name", PREFIX + "_review")
    _next(page)
    expect(page.locator("#v-out")).to_contain_text("2 runs", timeout=5000)
    page.evaluate("document.querySelector('#y-box').open = true")
    yaml = page.locator("#y-preview")
    for text in (PREFIX + "_review", "sequential: false", "max_wall_s: 86400", "h8_stretched"):
        expect(yaml).to_contain_text(text, timeout=5000)
    S("review")


def test_problems_follow_the_method_type(page):
    """A VQE-type method shows molecules and spin models, a QAOA-type method graphs and cities; "show all problems"
    brings back the other type, dimmed. The bar under the menu names what is chosen; the estimate card switches the
    dim(DLA) logging, the same box as in Plots & scope."""
    S = page.shots
    page.goto(page.base + "/#configure")
    page.wait_for_selector('[data-m="adapt_vqe"]')
    _pick_method(page, "adapt_vqe")
    expect(page.locator("#w-sum")).to_contain_text("adapt_vqe")
    _next(page)
    tiles = page.locator("#p-presets .tile")
    expect(page.locator('#p-presets .tile[data-p="h2"]')).to_be_visible(timeout=30000)
    expect(page.locator('#p-presets .tile[data-p="maxcut6"]')).to_have_count(0)
    expect(page.locator("#p-presets")).to_contain_text("of another type")
    n_vqe = tiles.count()
    S("vqe_method_molecules_only")
    page.click("#p-showall")
    expect(page.locator("#p-all")).to_be_checked()
    other = page.locator('#p-presets .tile[data-p="maxcut6"]')
    expect(other).to_be_visible()
    expect(other).to_have_class(re.compile(r"\boff\b"))  # other type: dimmed, still selectable
    assert tiles.count() > n_vqe
    S("show_all_problems")
    page.click("label:has(#p-all)")  # the switch (its checkbox is hidden)
    expect(page.locator("#p-all")).not_to_be_checked()
    page.click('#p-presets .tile[data-p="h2"]')
    expect(page.locator("#w-sum")).to_contain_text("h2")

    # the estimate: two options, dim(DLA) off / on, the same switch as the checkbox in Plots & scope
    _next(page)
    expect(page.locator("#r-est .est-opt")).to_have_count(2, timeout=30000)
    dla = page.locator("#c-dla").is_checked()
    page.click(f'#r-est .est-opt[data-dla="{0 if dla else 1}"]')
    expect(page.locator("#c-dla")).to_be_checked(checked=not dla)
    expect(page.locator(f'#r-est .est-opt.on[data-dla="{0 if dla else 1}"]')).to_have_count(1, timeout=10000)
    scope = page.locator("#w-sum .sum-row", has_text="Scope")
    expect(scope).to_contain_text("DLA") if not dla else expect(scope).not_to_contain_text("DLA")
    S("dla_switched_in_estimate")

    # a QAOA-type method: graphs and cities, no molecules (the selection is reset first)
    page.reload()  # the choices are not kept over a reload
    page.wait_for_selector('[data-m="adapt_qaoa"]')
    _pick_method(page, "adapt_qaoa")
    _next(page)
    expect(page.locator('#p-presets .tile[data-p="maxcut6"]')).to_be_visible(timeout=30000)
    expect(page.locator('#p-presets .tile[data-p="h2"]')).to_have_count(0)
    S("qaoa_method_graphs_only")


# ------------------------------------------------------------------------------------------ Live / Results
def test_slim_runs_collapse_and_delete(page, gui):
    """Finished runs come to Live as light overviews; selecting one loads all of it (candidate scores, narration).
    The Runs cards fold away and stay folded after a reload. The bin icon moves an experiment to results/_deleted/."""
    S, name = page.shots, PREFIX + "_slim"
    cfg = {"name": name, "seeds_policy": "learn", "problems": [{"preset": "maxcut6"}],
           "methods": [{"name": "adapt_qaoa", "params": {"p_max": 3}}, {"name": "qaoa", "params": {"p": 2}}],
           "diagnostics": {"dla": {"enabled": False}}, "output": {"plots": False}}  # fmt: skip
    assert _api(page.base, "/api/run", {"cfg": cfg, "jobs": 1})["ok"]
    assert _done(page.base, name)["state"] == "done"

    # a page opened after the runs finished gets them light, and the selected run in full
    page.goto(f"{page.base}/?dir=results/{name}#live")
    expect(page.locator("#l-runs .run-row")).to_have_count(2, timeout=30000)
    page.locator("#l-runs .run-row", has_text="adapt_qaoa").click()
    page.wait_for_function("(() => { const r = S.live.runs[S.live.focus]; return r && !r.slim && !r.loading; })()",
                           timeout=20000)  # fmt: skip
    expect(page.locator("#i-body .cands")).to_be_visible()  # candidate scores: only in the full events
    slim = page.evaluate("Object.values(S.live.runs).filter((r) => r.slim).length")
    assert slim == 1, f"the run that is not selected should stay light, {slim} light runs"
    expect(page.locator("#ch-q_step path").first).to_be_attached()
    S("selected_run_in_full")

    # collapsible Runs card, remembered
    page.click('[data-collapse="l-runs-card"]')
    expect(page.locator("#l-runs-card")).to_have_class(re.compile("collapsed"))
    page.reload()
    expect(page.locator("#l-runs-card")).to_have_class(re.compile("collapsed"), timeout=20000)
    page.click('[data-collapse="l-runs-card"]')
    expect(page.locator("#l-runs-card")).not_to_have_class(re.compile("collapsed"))
    S("runs_card_unfolded")

    # delete with the bin icon (Results tab): confirm, the folder leaves the list and moves to results/_deleted/
    page.goto(page.base + "/#results")
    page.fill("#r-search", name)
    expect(page.locator(f'#r-dirs input[data-d="results/{name}"]')).to_be_visible(timeout=30000)
    page.once("dialog", lambda d: d.accept())
    page.click(f'#r-dirs .del[data-del="results/{name}"]')
    expect(page.locator(f'#r-dirs input[data-d="results/{name}"]')).to_have_count(0, timeout=20000)
    S("deleted")
    assert not (ROOT / "results" / name).exists()
    moved = sorted((ROOT / "results" / "_deleted").glob(name + "*"))
    assert moved, "the folder was not moved to results/_deleted/"
    for m in moved:  # only what this test made
        shutil.rmtree(m, ignore_errors=True)


# ------------------------------------------------------------------------------------------ Explore
def test_explore_reads_packed_data(page):
    """Explore gets its tables packed (base64 columns, analysis/explore.py _pack) and unpacks them in the page: the
    values must arrive intact (numbers as numbers, missing as null) and the charts draw."""
    S, name = page.shots, PREFIX + "_explore"
    cfg = {"name": name, "seeds_policy": "learn", "problems": [{"preset": "maxcut6"}],
           "methods": [{"name": "adapt_qaoa", "params": {"p_max": 3}}],
           "diagnostics": {"dla": {"enabled": False}}, "output": {"plots": False}}  # fmt: skip
    assert _api(page.base, "/api/run", {"cfg": cfg, "jobs": 1})["ok"]
    assert _done(page.base, name)["state"] == "done"
    page.goto(page.base + "/#explore")
    page.fill("#x-search", name)
    box = page.locator(f'#x-dirs input[data-d="results/{name}"]')
    expect(box).to_be_visible(timeout=30000)
    box.check()
    page.wait_for_function("window.EXPLORE.data && document.querySelectorAll('#x-panels canvas').length > 0",
                           timeout=30000)  # fmt: skip
    got = page.evaluate("""(() => { const d = EXPLORE.data.steps.data, n = EXPLORE.data.steps.n;
        return { n, steps: d.step, methods: [...new Set(d.method)], E: d.E.slice(0, 3),
                 nulls: d.dla_dim ? d.dla_dim.filter((v) => v === null).length : n }; })()""")
    assert got["n"] >= 2 and got["steps"] == list(range(got["n"])), got
    assert got["methods"] == ["adapt_qaoa"], got
    assert all(isinstance(e, (int, float)) for e in got["E"]), got
    assert got["nulls"] == got["n"], "dla_dim was not logged: every value must be null (missing), not 0 or NaN"
    S.assert_not_blank(S("explore_one_run", page.locator("#x-panels")))


# ------------------------------------------------------------------------------------------ large folders
BIG = [d for d in ("results/thesis/e1_maxcut", "results/thesis/e0_calibration") if (ROOT / d).is_dir()]


@pytest.mark.skipif(not BIG or os.environ.get("HPCQC_E2E_SKIP_BIG") == "1", reason="no large result folder here")
@pytest.mark.parametrize("folder", BIG)
def test_large_folder_opens_in_every_view(page, folder):
    """The largest result folders of this machine (hundreds of runs, about 100 000 steps) open in Live, Results and
    Explore without a page error (a spread of 100 000 values into Math.max overflows the stack) and in reasonable
    time. Generous bounds: the first open of a folder reads every file; later opens use the caches."""
    S = page.shots
    n = len(list((ROOT / folder / "live").glob("*.jsonl"))) or len(list((ROOT / folder).glob("*.json")))
    page.goto(page.base + "/")
    page.wait_for_selector("#m-list .tile")
    t0 = time.time()
    page.evaluate(f"openLive('{folder}')")
    page.wait_for_function(f"document.querySelectorAll('#l-runs .run-row').length >= {n} && !S.live.more",
                           timeout=180000)  # fmt: skip
    t_live = time.time() - t0
    expect(page.locator("#ch-q_step path").first).to_be_attached()
    S("live")
    page.goto(page.base + "/#explore")
    page.fill("#x-search", Path(folder).name)
    page.locator(f'#x-dirs input[data-d="{folder}"]').check()
    page.wait_for_function("window.EXPLORE.data && document.querySelectorAll('#x-panels canvas').length > 0",
                           timeout=180000)  # fmt: skip
    S("explore")
    page.locator(f'#x-dirs input[data-d="{folder}"]').uncheck()  # leave the remembered choice as it was
    assert t_live < 120, f"Live took {t_live:.0f} s for {n} runs"
