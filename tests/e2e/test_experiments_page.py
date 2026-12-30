"""Page "Experiments": pick a folder, read its README, run a config and find the result in the same folder. The page
shows and runs the folder; it never changes its files."""

import pytest
from playwright.sync_api import expect

from conftest import new_page, start_server, stop_server

NAME = "00_demo"


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """A server with an experiments folder of its own: the real one is not touched."""
    root = tmp_path_factory.mktemp("exp") / "experiments"
    for name, title in ((NAME, "Demo experiment"), ("01_other", "Another one")):
        (root / name / "configs").mkdir(parents=True)
        (root / name / "README.md").write_text(f"# {title}\n\n| a | b |\n|---|---|\n| **1** | `2` |\n")
    proc, base = start_server(env={"HPCQC_EXPERIMENTS": str(root)}, log_name=f"gui_server_{root.parent.name}.log")
    yield root, base
    stop_server(proc)


@pytest.fixture
def folder(served):
    f = served[0] / NAME / "configs" / "small.yaml"
    f.write_text(
        "# a comment that must stay\nname: small\ndescription: one small run\nproblems: [{preset: maxcut6}]\n"
        "methods: [{name: qaoa, params: {p: 1}}]\ndiagnostics: {dla: {enabled: false}, metric_rank: false}\n"
        f"output: {{dir: 'experiments/{NAME}/results/{{name}}', plots: false}}\n")  # fmt: skip
    return served[0] / NAME


@pytest.fixture
def page(browser, served, request):
    ctx, pg = new_page(browser, served[1], request.node.name)
    yield pg
    ctx.close()
    assert not pg.js_errors


def test_run_a_config_from_its_folder(folder, page):
    page.goto(f"{page.base}/#experiments")
    page.click(f'#e-list button[data-e="{NAME}"]', timeout=60000)
    expect(page.locator("#e-readme h1")).to_have_text("Demo experiment")
    expect(page.locator("#e-readme td b")).to_have_text("1")
    row = page.locator('.e-row:has(b:text-is("small"))')
    expect(row).to_contain_text("not run")
    row.locator('button[data-a="run"]').click()
    expect(page.locator("#view-live")).to_have_class("view active", timeout=30000)
    for _ in range(120):
        if list((folder / "results" / "small").glob("small-*.json")):
            break
        page.wait_for_timeout(500)
    page.click("#tab-experiments")
    expect(row).to_contain_text("done", timeout=20000)
    assert (folder / "configs" / "small.yaml").read_text().startswith("# a comment that must stay")


def test_folders_are_read_again_and_boxes_fold(folder, page):
    page.goto(f"{page.base}/#experiments")
    page.click(f'#e-list button[data-e="{NAME}"]', timeout=60000)
    expect(page.locator("#e-where")).to_contain_text(str(folder.parent))
    (folder / "configs" / "later.yaml").write_text(
        (folder / "configs" / "small.yaml").read_text().replace("name: small", "name: later"))  # fmt: skip
    page.evaluate("window.dispatchEvent(new Event('focus'))")  # back from the file browser
    expect(page.locator('.e-row:has(b:text-is("later"))')).to_be_visible()
    for card, inside in (("e-readme-card", "#e-readme"), ("e-configs-card", "#e-configs"), ("e-list-card", "#e-list")):
        page.click(f'[data-collapse="{card}"]')
        expect(page.locator(inside)).to_be_hidden()
    page.reload()
    expect(page.locator("#e-readme")).to_be_hidden(timeout=30000)  # remembered
    for card in ("e-readme-card", "e-configs-card", "e-list-card"):
        page.click(f'[data-collapse="{card}"]')
    expect(page.locator("#e-readme h1")).to_have_text("Demo experiment", timeout=60000)


def test_a_changed_config_becomes_an_own_experiment(folder, page):
    before = (folder / "configs" / "small.yaml").read_text()
    page.goto(f"{page.base}/#experiments")
    page.click(f'#e-list button[data-e="{NAME}"]', timeout=60000)
    page.locator('.e-row:has(b:text-is("small"))').locator('button[data-a="load"]').click()
    path = f"experiments/{NAME}/configs/small.yaml"
    expect(page.locator("#y-cli")).to_have_text(f"hpcqc run {path}", timeout=60000)
    page.evaluate("document.querySelector('#c-plots').click()")
    expect(page.locator("#y-cli")).to_have_text("hpcqc run configs/gui/small.yaml", timeout=20000)
    expect(page.locator("#c-out-hint")).to_contain_text("an experiment of your own")
    page.evaluate("document.querySelector('#c-plots').click()")  # and back
    expect(page.locator("#y-cli")).to_have_text(f"hpcqc run {path}", timeout=20000)
    assert (folder / "configs" / "small.yaml").read_text() == before
