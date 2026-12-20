# Common tasks. The virtual environment lives outside the repo (Windows-mounted folders are slow for many small
# files): override with `make VENV=.venv ...`.
VENV ?= $(HOME)/.venvs/hpcqc
export UV_PROJECT_ENVIRONMENT := $(VENV)
RUN  := uv run --no-sync
RUFF ?= uvx ruff

.PHONY: help setup test test-unit test-all test-e2e lint format check demo clean

help:            ## list the targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

setup:           ## create the environment and install hpcqc (editable) with the dev tools
	uv sync --extra dev

test:            ## unit + integration tests (about 2 min); slow ones excluded
	$(RUN) pytest -q

test-unit:       ## unit tests only (about 20 s)
	$(RUN) pytest -q -m "not slow and not integration"

test-e2e:        ## GUI in a real browser (Playwright, own venv); screenshots in tests/e2e/artifacts
	scripts/e2e.sh

test-all:        ## everything, including the slow tests (official codes, big closures; 10+ min)
	$(RUN) pytest -q -m ""

lint:            ## style and static checks (ruff), no changes
	$(RUFF) check src tests scripts
	$(RUFF) format --check src tests scripts

format:          ## apply formatting and safe lint fixes
	$(RUFF) format src tests scripts
	$(RUFF) check --fix src tests scripts

check: lint test ## what CI runs

demo:            ## every method on its small default problem (results/demo/SUMMARY.md)
	$(RUN) hpcqc demo --all --jobs 4

clean:           ## caches (not results)
	find . -name __pycache__ -type d -prune -exec rm -rf {} + ; rm -rf .pytest_cache .ruff_cache
