# end2end-ml-system — Late Delivery Risk

Predict, at carrier handoff, whether an Olist e-commerce order will arrive after
its promised date, and choose which orders get a proactive heads-up message
each day within a fixed budget.

Data is real (Olist, anonymised); the daily flow is a replay of history and all
business numbers are simulated. Full design: [docs/design](docs/design/README.md).

## Quick start

```bash
make setup                 # install dependencies with uv
make check                 # lint, type check, tests
cp .env.example .env       # then set LATE_DELIVERY_PII_SALT (see the file)
make data                  # download Olist from Kaggle (needs a Kaggle API token)
make pipeline              # replay 2016-09 → 2018-10 into data/lake
make train                 # evaluate a candidate and register it in local MLflow
```

If registration fails after training, retry with `uv run late-delivery register --run-id <run_id>` to resume registration and any eligible automatic promotion.
See the [registry layout and UI command](docs/design/20-metrics-and-report.md#mlflow).

## Score one order locally

The API replays a historical carrier handoff from the same gold features as
batch scoring. It returns a probability or a rule flag. Only the batch job
ranks the day and allocates the contact budget.

With the local lake and trusted champion artifacts in place, run these
commands from the repository root. Skip the first command if the matching
batch already exists. It replaces that day's batch file.

```bash
uv run --locked late-delivery score-day --ds 2018-08-20
make serve
```

In a second terminal at the repository root, run `make check-api`. It sends
the first saved order to `POST /v1/predictions` and checks its identity,
model lineage and probability against the batch. A match prints `PASS` and
the request ID. Use `make check-api DS=2018-08-21` to check a different day.
Each request adds one trace to the local prediction table.

See [the API contract and fallback behavior](docs/design/24-logging-and-tracing.md#online-replay)
or open [the interactive API docs](http://127.0.0.1:8000/docs) while serving.
