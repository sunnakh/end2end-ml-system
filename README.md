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

## Measure prediction latency

With `make serve` running, use a second terminal at the project root.
The load client uses the development dependencies installed by `make setup`.

```bash
make load-test
# Optional custom run
make load-test DS=2018-08-21 CONCURRENCY=1,2,4 REQUESTS=200
```

The default run checks that the server loaded the same champion as the
August 20, 2018 batch. It then replays the same 100 orders at 1, 4 and 8
concurrent clients. Each level starts with one warm-up per client. A full
successful run creates 313 API prediction files and corresponding log events.
The batch file stays intact. Each client waits for its response before taking
another order. Short batches repeat in a fixed shuffled order.

Read each concurrency level separately.

- p50, p95 and p99 are nearest-rank client latencies for matching predictions,
  from sending the POST through reading the body. Warm-ups are excluded.
- Throughput counts all measured attempts per elapsed second. The error rate
  includes timeouts, HTTP errors, invalid responses and batch mismatches.
  Fallback is counted separately. Both rates use all measured requests.
- A level passes only when **p95 is below 100 ms** and every response,
  including warm-ups, matches the order, day, champion lineage and probability.
  Requests have a five-second timeout and are never retried.

The command prints the JSON report path under `data/lake/reports/load-test/`
and exits nonzero if any level fails. Use its request IDs to find matching
serving events and exclude test traffic from monitoring. These measurements
describe the local replay at the tested client counts. Repeat with more
requests to investigate tail latency or compare revisions.

## Monitor prediction drift

From the repository root, compare August 20–26, 2018 with August 13–19.
With the local gold partitions and trusted champion in place, use the first
command once to score any missing days. The second command reads the saved
batches and refreshes only the report.

```bash
make prediction-drift DS=2018-08-26 SCORE_MISSING=1
make prediction-drift DS=2018-08-26
```

The report is saved at
`data/lake/reports/prediction-drift/ds=2018-08-26/report.json`.
It includes the score distribution comparison, sample sizes, mean and 95th
percentile of predicted risk, model lineage and daily batch checksums.
No running API or MLflow server is required. See
[how to interpret prediction drift](docs/design/13-validation-and-quarantine.md#prediction-drift).

## Evaluate saved predictions as delivery outcomes arrive

From the repository root, use the same August 20–26 batches at two different
cutoffs. This requires the saved daily predictions, scoring manifests and local
replay history. It runs independently of the drift report, API and MLflow.

```bash
make prediction-performance DS=2018-08-26 CUTOFF=2018-09-01
make prediction-performance DS=2018-08-26 CUTOFF=2018-10-17
```

The cutoff is exclusive. Compare `evaluated` and `not_yet_due` first. A change
in recall can come from more orders becoming eligible for evaluation while
the model and its original contact decisions stay fixed.

Each command writes a separate report under
`data/lake/reports/prediction-performance/ds=2018-08-26/cutoff=<date>/report.json`.
The defaults are August 26 for `DS` and `training.evaluation_cutoff` for `CUTOFF`.
See [delayed outcomes](docs/design/06-evaluation.md#delayed-outcomes) for how
the report handles exclusions, missing data and undefined metrics.

## Check the replay with one command

From the project root with the locked environment, saved scoring batches and
manifests for August 13–26, and local order history through the requested cutoff,
run the following checks. No running API or MLflow server is needed.

```bash
make monitor                         # August 20–26 handoffs, October 17 cutoff
make monitor CUTOFF=2018-09-01       # same predictions with fewer mature labels
make monitor DS=2018-08-26 STRICT=1  # exit nonzero on warnings or incomplete checks
```

The monitor recomputes prediction drift and performance from verified batches,
reads the saved feature drift report and selects the latest matching local load
test. It writes only `data/lake/reports/monitor/ds=<day>/cutoff=<date>/report.json`.
It never scores, sends requests, retrains or promotes a model.

- `warning` means at least one check fired. Inspect both `alerts` and `unavailable`.
- `incomplete` means a check lacks evidence and no warnings fired. Missing feature
  reports, missing matching benchmarks and immature labels can cause this.
- `ok` means all checks were available and none fired.

Invalid inputs fail the command and preserve the previous report. A successful
refresh exits zero by default. Strict mode writes the same report first.
See the [monitor runbook](docs/runbooks/monitor.md) for thresholds and next steps.
