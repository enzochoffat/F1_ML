.PHONY: install install-dev lint format type test check run clean

install:
	python3.11 -m venv .venv
	.venv/bin/pip install -e .

install-dev:
	.venv/bin/pip install -e ".[dev]"
	.venv/bin/pre-commit install

lint:
	.venv/bin/ruff check .
	.venv/bin/ruff format --check .

format:
	.venv/bin/ruff check --fix
	.venv/bin/ruff format .

type:
	.venv/bin/mypy src/

test:
	.venv/bin/pytest

check:
	lint type test

run:
	.venv/bin/python -m f1_predict

clean:
	rm -rf .ruff_cache .mypy_cache .pytest_cache
	find . -name "__pycache__" -type d -exec rm -rf {} +
