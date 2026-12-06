.PHONY: install lint format format-check test refactor all run-api

install:
	uv sync --locked

lint:
	uv run pylint mylib cli api

format:
	uv run black mylib cli api tests

format-check:
	uv run black --check mylib cli api tests

test:
	uv run pytest -v

refactor: format lint

all: install format-check lint test

run-api:
	uv run python -m api.api
