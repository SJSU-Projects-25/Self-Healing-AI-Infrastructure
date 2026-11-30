.PHONY: sync test lint format check replay-baseline integration

sync:
	uv sync --locked --extra inference --extra api

test:
	uv run --locked --extra inference --extra api pytest

lint:
	uv run --locked --extra inference --extra api ruff check .

format:
	uv run --locked --extra inference --extra api ruff format .

check: lint
	uv run --locked --extra inference --extra api ruff format --check .
	uv run --locked --extra inference --extra api pytest

replay-baseline:
	uv run --locked --extra inference --extra api python scripts/check_replay_baseline.py

integration:
	docker compose -p lens-ingestion-test -f compose.test.yaml up --build --abort-on-container-exit --exit-code-from tests
