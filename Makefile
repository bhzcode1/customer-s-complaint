.PHONY: install download-model test lint run run-demo smoke docker-build docker-up docker-down docker-config eval-json drift clean

install:
	uv sync --group dev --group ml

# Download the fine-tuned model from its pinned release (resumes; skips files that are already valid).
# Without make: python3 scripts/download_model.py
download-model:
	uv run --no-project --python 3.11 python scripts/download_model.py

test:
	uv run pytest -q

lint:
	uvx ruff check label train serve monitor eval tests scripts

# Run the real model (set MODEL_DIR, e.g. MODEL_DIR=models/qwen7b_student_05b_balanced/merged make run)
run:
	uv run --group ml uvicorn serve.app:app --host 127.0.0.1 --port 8000 --no-server-header

# Run with the deterministic rule-based demo extractor: no model download needed.
run-demo:
	DEMO_MODE=1 uv run --group ml uvicorn serve.app:app --host 127.0.0.1 --port 8000 --no-server-header

# End-to-end HTTP smoke test against a running server (pass API_KEY=... if auth is enabled).
smoke:
	uv run python scripts/smoke_test.py --base-url http://127.0.0.1:8000 $(if $(API_KEY),--api-key "$(API_KEY)",)

docker-build:
	docker build -t complaint-extraction:latest .

docker-config:
	API_KEY=$${API_KEY:-ci-placeholder} docker compose config -q

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

eval-json:
	uv run python eval/evaluate.py data/predictions/student_qwen7b_05b_val_gold.jsonl --json-out reports/eval.json

drift:
	uv run --group ml python monitor/drift.py --log data/logs/requests.jsonl --ref-accuracy 0.482 --json-out reports/drift_summary.json

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
