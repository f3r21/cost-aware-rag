.PHONY: up down install ingest ask eval api lint test

up:
	docker compose up -d

down:
	docker compose down

install:
	uv sync

ingest:
	uv run python -m src.cli ingest

ask:
	uv run python -m src.cli ask "$(Q)"

eval:
	uv run python -m src.cli eval

api:
	uv run uvicorn src.api.main:app --reload --port 8080

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

test:
	uv run pytest -q
