.PHONY: help install data train api test lint drift loadtest up down clean

PYTHON ?= python3

help:
	@echo "Available targets:"
	@echo "  make install   - Install Python dependencies from requirements.txt"
	@echo "  make data      - Generate 1M synthetic card transactions & load PostgreSQL"
	@echo "  make train     - Run Optuna LightGBM + CatBoost training, ONNX export & PR curve"
	@echo "  make api       - Start FastAPI scoring server locally on port 8000"
	@echo "  make test      - Run pytest unit and contract test suite"
	@echo "  make lint      - Run ruff linter"
	@echo "  make drift     - Generate Evidently data/prediction drift report"
	@echo "  make loadtest  - Run Locust headless load test (100 users, 60s)"
	@echo "  make up        - Start full Docker Compose stack (api, redis, postgres, prometheus, grafana)"
	@echo "  make down      - Stop Docker Compose stack"

install:
	$(PYTHON) -m pip install -r requirements.txt

data:
	$(PYTHON) -m data.ingest --source synthetic --rows 1000000 --fraud-rate 0.002 --output-dir artifacts/data

train:
	$(PYTHON) -m models.train --source parquet --data-dir artifacts/data --output-dir artifacts/models --version v1 --n-trials 20

api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest

lint:
	ruff check config db data features models explainability api monitoring scripts tests

drift:
	$(PYTHON) -m monitoring.drift_report --hours 24 --reference-split val --output-dir artifacts/reports

loadtest:
	locust -f scripts/locustfile.py --headless -u 100 -r 20 -t 60s --host http://localhost:8000

up:
	docker compose up --build -d

down:
	docker compose down

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ */__pycache__ artifacts/data artifacts/reports
