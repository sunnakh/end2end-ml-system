# Validation and quarantine

Validation runs between bronze and silver, per table and per `ds`.

## Two levels

| Level | Examples | Action |
| --- | --- | --- |
| **File level** | Missing or renamed column, unreadable file, empty file when rows were expected | Fail the step for that partition; nothing written to silver; alert |
| **Row level** | Bad values in otherwise valid files | Move the row to quarantine, keep the rest |

## Reason codes

| Code | Rule |
| --- | --- |
| `TYPE_PARSE_ERROR` | Value cannot be cast to its declared type (including `nan`, `inf` and integers beyond the 64-bit range) |
| `NULL_REQUIRED` | Required field is null (including a `delivered` event with no delivery date) |
| `DUPLICATE_KEY` | Key already seen in this partition (first copy kept) |
| `NEGATIVE_AMOUNT` | Price, freight or payment value below zero |
| `TS_ORDER_VIOLATION` | Lifecycle out of order (approved < purchase, delivered < handoff). Handoff may precede purchase by up to **2 hours**: 160 of 166 such real orders fall within it, a clock or time-zone difference between the website and carrier systems; only larger gaps are quarantined |
| `ORPHAN_FK` | Item, payment or review for an unknown order |
| `INVALID_ENUM` | Status or state code outside the allowed set |
| `OUT_OF_RANGE` | Lat/lng outside Brazil, impossible weight or size |

A row with several problems is recorded once, with all its codes.

## Quarantine format

`quarantine/<table>/ds=…`: the original bronze row, plus `reason_codes`,
`reason_detail`; the run that produced it is recorded in the manifest. Quarantined rows are never silently fixed; a fix
is a code or contract change followed by a rerun of the partition.

## Circuit breaker

If more than 5% of a table's rows for one `ds` are quarantined, the run fails
instead of continuing with a thin partition. The threshold lives in config;
it applies only to table-days with at least 100 rows, so sparse early days are
not stopped by a single bad row. Every table is checked before anything is
written, so a failed day leaves the previous silver and quarantine untouched.

## Real-data issues

Olist contains genuine anomalies (for example lifecycle timestamps out of
order, products without category or dimensions, geolocation points outside
Brazil). EDA counts them; each is either quarantined by a rule above or
handled explicitly (e.g. null category → `unknown`) and documented in the data
contract.

## Drift report

Each day a report compares the scoring features against a reference period
(June–August 2017) using PSI, and records row counts and quarantine rates.
M2 writes the report; alerting on it comes in M5.

- **Trailing 7-day window, not one day.** A single day (~150 orders) is too
  small: comparing the reference period with one of its own days gave PSI
  0.19, close to the "moderate drift" line, although nothing had changed. A
  week of the same period gave 0.03.
- **Calendar features are excluded.** One day's weekday and month always
  differ from a multi-month reference.
- **Minimum sample.** Below 200 orders in the window the status is
  `too_few_orders` and no PSI is reported (most of 2016).
- **Reading PSI:** < 0.1 stable, 0.1–0.25 moderate, > 0.25 significant.

## Prediction drift

After batch scoring, compare the distribution of predicted late-delivery
probabilities over the last `drift.window_days` handoff dates with the
immediately preceding window of equal length. Both windows include their
endpoints. For August 26 with a seven-day window the reference is August
13–19 and the current window is August 20–26. The 2017 feature reference
predates the champion's refit cutoff and cannot be scored with that model.

Only `predictions/ds=<day>/part-0.parquet` contributes. This excludes all API
calls, including retries and load tests. Each file must match a successful
scoring manifest by date, SHA-256, row count and model run. A typed zero-row
batch counts as a complete day. Missing files, invalid scores, duplicate
orders or mixed model lineage stop the comparison and leave the last report
intact. Check the command exit status before relying on an existing report.

The optional `--score-missing` flag uses the current champion and the normal
scoring cutoff checks. Run it with a single writer and keep the champion
fixed during the replay. If a day fails, earlier successful batches remain
available for a retry. Without this flag the monitor never scores orders.

PSI uses reference quantiles and the same interpretation bands as feature
drift. Both windows need at least `drift.min_rows` orders (default 200) and
must be nonempty. Otherwise the report says `too_few_orders`. A constant
reference has no useful quantile boundaries and yields `constant_reference`.
Neither status reports a PSI. The bands are investigation thresholds, not a
statistical test. Compare mean and p95 risk to see the direction of a shift,
then inspect feature drift, quarantine rates and changes in delivery promises.
This rolling comparison can miss gradual changes. Measuring predictive
quality requires resolved labels. No status triggers retraining or promotion.
