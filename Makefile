.PHONY: sync test lint format check replay-baseline integration

sync:
	uv sync --locked --extra inference --extra api --extra dashboard

test:
	uv run --locked --extra inference --extra api --extra dashboard pytest

lint:
	uv run --locked --extra inference --extra api --extra dashboard ruff check .

format:
	uv run --locked --extra inference --extra api --extra dashboard ruff format .

check: lint
	uv run --locked --extra inference --extra api --extra dashboard ruff format --check .
	uv run --locked --extra inference --extra api --extra dashboard pytest

replay-baseline:
	uv run --locked --extra inference --extra api --extra dashboard python scripts/check_replay_baseline.py

integration:
	docker compose -p lens-ingestion-test -f compose.test.yaml up --build --abort-on-container-exit --exit-code-from tests
