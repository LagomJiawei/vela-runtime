.DEFAULT_GOAL := help
PY := .venv/Scripts/python.exe
ifeq ($(OS),)
PY := .venv/bin/python
endif

.PHONY: help install fmt lint type test test-fast bench contract demos clean

help:  ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  %-12s %s\n", $$1, $$2}'

install:  ## Create the virtualenv and install the package in editable mode
	uv venv --python 3.13 .venv
	uv pip install --python $(PY) -e ".[dev]"

fmt:  ## Format and auto-fix imports
	$(PY) -m ruff format src tests scripts examples
	$(PY) -m ruff check --fix src tests scripts examples

lint:  ## Lint + strict type check
	$(PY) -m ruff check src tests scripts examples
	$(PY) -m mypy src tests scripts examples

test:  ## Full test suite
	$(PY) -m pytest -q

test-fast:  ## Test suite without slow cases
	$(PY) -m pytest -q -m "not benchmark"

bench:  ## Regenerate every benchmark artifact under benchmarks/results
	$(PY) scripts/bench_tool_concurrency.py
	$(PY) scripts/bench_tokenizer_accuracy.py
	$(PY) scripts/verify_permission_bypass.py

contract:  ## Live contract check against DashScope (needs DASHSCOPE_API_KEY)
	$(PY) scripts/verify_provider_contract.py

demos:  ## Run the end-to-end demos (offline, mock provider)
	$(PY) scripts/demo_session_resume.py
	$(PY) scripts/demo_hook_audit.py

clean:  ## Remove caches (never touches runtime state)
	rm -rf .pytest_cache .ruff_cache .mypy_cache

