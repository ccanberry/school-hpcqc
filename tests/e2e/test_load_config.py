"""Browser tests (2026-12-21): "load a saved config…" in the top bar fills steps 1-4 from the file without picking
anything first; "↺ New experiment" restores the defaults; after a load or a run, the first method click asks
"New experiment" or "Edit it"."""

from __future__ import annotations

from playwright.sync_api import expect
from test_user_flows import _next

CFG = "configs/learn/families_maxcut10.yaml"
FIVE = ["qaoa_layerwise", "adapt_qaoa", "pruned_adapt", "falqon", "conditional_gqe"]


def _load(page):
    page.goto(page.base + "/#configure")
    page.fill("#m-search", "")  # a second load in the same page: clear the filter of the last click
    page.wait_for_selector('[data-m="adapt_qaoa"]')
    page.once("dialog", lambda d: d.accept())  # "Replace your current choices?" when something is picked
    page.wait_for_function(f"[...document.querySelectorAll('#y-load option')].some(o => o.value === '{CFG}')")
    page.select_option("#y-load", CFG)
    expect(page.locator("#ws-0")).to_have_text(", ".join(FIVE))


def _tile(page, name):
    page.fill("#m-search", name)
    page.click(f'#m-list [data-m="{name}"]')


def test_load_fills_steps_one_to_four(page):
    S = page.shots
    _load(page)
    expect(page.locator("#ws-1")).to_have_text("maxcut10")
    S("loaded_step1")
    _next(page)
    _next(page)  # step 3: the file's hyperparameter is in the conditional_gqe tab
    page.click('#h-tabs button:has-text("conditional_gqe")')
    expect(page.locator('#h-body [data-row="budget_evals"] input')).to_have_value("2000")
    S("loaded_step3")
    _next(page)
    expect(page.locator("#c-name")).to_have_value("families_maxcut10")
    expect(page.locator("#c-dla")).not_to_be_checked()
    expect(page.locator("#c-wall")).to_have_value("600")
    _next(page)
    expect(page.locator("#v-out")).to_contain_text("5 runs", timeout=60000)
    S("loaded_review")


def test_click_after_load_asks_new_or_edit(page):
    S = page.shots
    _load(page)
    _tile(page, "random_adapt")
    expect(page.locator(".ask-bg")).to_be_visible()
    S("ask")
    page.click('.ask-bg button:has-text("Edit it")')
    expect(page.locator("#ws-0")).to_contain_text("random_adapt")
    expect(page.locator("#ws-0")).to_contain_text("falqon")
    _tile(page, "random_adapt")  # asked once only
    expect(page.locator(".ask-bg")).to_have_count(0)

    _load(page)
    _tile(page, "random_adapt")
    page.click('.ask-bg button:has-text("New experiment")')
    expect(page.locator("#ws-0")).to_have_text("random_adapt")
    expect(page.locator("#c-dla")).to_be_checked()  # back to the defaults


def test_new_experiment_button_resets(page):
    _load(page)
    page.once("dialog", lambda d: d.accept())
    page.click("#w-reset")
    expect(page.locator("#ws-0")).to_have_text("")
    expect(page.locator("#c-wall")).to_have_value("")
    expect(page.locator("#c-name")).to_have_value("")
    expect(page.locator("#c-dla")).to_be_checked()
