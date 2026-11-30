.PHONY: sync test lint format check replay-baseline

sync:
	uv sync --locked --extra inference

test:
	uv run --locked --extra inference pytest

lint:
	uv run --locked --extra inference ruff check .

format:
	uv run --locked --extra inference ruff format .

check: lint
	uv run --locked --extra inference ruff format --check .
	uv run --locked --extra inference pytest

replay-baseline:
	uv run --locked --extra inference python scripts/check_replay_baseline.py
