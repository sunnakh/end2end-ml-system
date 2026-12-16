# Load local secrets (LATE_DELIVERY_PII_SALT) from .env if present; .env is gitignored.
-include .env
export

.PHONY: setup test lint format typecheck check pipeline rerun training-set train serve check-api load-test prediction-drift prediction-performance monitor airflow-dag data

setup:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy

check: lint typecheck test

# Daily pipeline replay. Defaults to the configured replay range.
pipeline:
	uv run late-delivery backfill $(if $(START),--start $(START)) $(if $(END),--end $(END))

rerun:
	uv run late-delivery rerun --ds $(DS)

training-set:
	uv run late-delivery training-set --cutoff $(CUTOFF)

# Train, evaluate, write the run report and register the candidate in MLflow.
train:
	uv run late-delivery train $(if $(RUN_ID),--run-id $(RUN_ID))

serve:
	uv run --locked uvicorn late_delivery.api:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log

check-api:
	uv run --locked python scripts/check_api.py $(if $(DS),--ds $(DS))

load-test:
	uv run --locked python scripts/load_test.py $(if $(DS),--ds "$(DS)") \
		$(if $(REQUESTS),--requests "$(REQUESTS)") $(if $(CONCURRENCY),--concurrency "$(CONCURRENCY)")

prediction-drift:
	uv run --locked late-delivery prediction-drift --ds "$(or $(DS),2018-08-26)" $(if $(filter 1,$(SCORE_MISSING)),--score-missing)

prediction-performance:
	uv run --locked late-delivery prediction-performance --ds "$(or $(DS),2018-08-26)" $(if $(CUTOFF),--cutoff "$(CUTOFF)")

monitor:
	uv run --locked late-delivery monitor --ds "$(or $(DS),2018-08-26)" \
		$(if $(CUTOFF),--cutoff "$(CUTOFF)") $(if $(filter 1,$(STRICT)),--strict)

airflow-dag:
	uv run python -m late_delivery.platform.pipeline.airflow > pipelines/airflow_dag.py

data:
	./scripts/download_olist.sh
