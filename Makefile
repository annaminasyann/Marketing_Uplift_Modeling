PYTHON ?= python

.PHONY: install report test lint clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

report:
	$(PYTHON) -m uplift.report --out reports

test:
	$(PYTHON) -m pytest

lint:
	ruff check .
	ruff format --check .

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
