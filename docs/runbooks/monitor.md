# Investigate a replay monitoring report

From the project root, run `make monitor DS=2018-08-26 CUTOFF=2018-10-17`.
Open the printed JSON path. Check `alerts` and `unavailable` together. A warning
can coexist with missing evidence. The cutoff applies to delivery outcomes.
The local benchmark has its own timestamp.

## Did the inputs or scores shift?

- **`feature_drift`** means at least one feature has PSI above 0.25. Start with
  `feature_drift.significant` and check units, missing values and promise lengths
  against the configured historical reference. The saved feature report must
  match the window dates, order count and reference dates. It has no order-level
  checksum. If the gold features were rebuilt, verify the report was refreshed.
- **`prediction_drift`** means score PSI exceeds 0.25 against the immediately
  preceding window. Compare both windows' row counts, means and upper percentiles.
  Check the model run and batch checksums. Both weeks can share the same change
  from the older feature reference, so stable score PSI can coexist with feature drift.

For both checks, 0.10 through 0.25 is moderate. Investigate unexpected source
changes with the pipeline owner before attributing a shift to the model.

## Are the outcomes mature enough to evaluate?

Read `performance.coverage`, `excluded` and `metrics.orders`. Below 95% coverage
or 200 evaluated orders, the report shows descriptive values and withholds
both model warnings. These are configurable starting points for this replay.
Compare the same handoff dates at a later cutoff within the replay. Check
quarantine and closed orders if coverage stays low. Missing partitions or
inconsistent trusted handoffs stop publication.

## Does risk match outcomes and does selection help?

- **`calibration`** means the absolute difference between mean predicted risk
  and late rate exceeds five percentage points on the same eligible orders.
  Positive means overprediction. This initial tolerance is half the project's
  10% contact threshold. Inspect the reliability curve and compare promise-length
  groups. Opposing errors across groups can cancel in the average.
- **`contact_lift`** means precision among selected orders is at or below the
  eligible cohort's late rate. Lift is undefined without selected orders or
  late outcomes. Check the counts, recall and PR-AUC. Compare `delivered_only`
  with `metrics` to assess sensitivity to overdue orders without delivery records.

The warnings describe one window. Check additional mature windows and review
the evidence with the model owner before considering a change. These checks
do not establish statistical significance or the effect of contacting customers.

## Did the local API benchmark pass?

**`api_benchmark`** uses the most recent matching test by `started_at`, including
failed runs. Match requires a nonempty day in the current window, the same batch
digest and row count, model run, commit and snapshot. Check `failed_concurrency`
and the measured p95, errors and fallback rates. The benchmark requires p95
below its recorded target and successful matches including warmup. Consult
the original load-test file for warmup details.

If the API is already running on the same model, repeat `make load-test DS=2018-08-20`
for the example batch. Keep the concurrency levels and request count fixed.
Investigate repeated latency misses with the serving owner using the request
logs and host load. The benchmark describes one local run. Live availability
requires separate telemetry.
