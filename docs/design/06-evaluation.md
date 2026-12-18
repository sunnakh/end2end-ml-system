# Evaluation design


- **Time-based split by handoff date** (dates final after EDA):
  train 2017-01 → 2018-03, validation 2018-04 → 2018-05, test 2018-06 → 2018-08.
  2016 data is too sparse to use.
- **Label maturity:** near the end of the data, orders may not have resolved
  yet. Keep only orders whose estimated delivery date is before the data
  cut-off, so every evaluated order has a known outcome. Without this rule a
  not-yet-due order enters only if it already arrived (on time), never while
  it is still travelling: on the real data the last weeks before a 2018-09-01
  cut-off showed 5–8% late instead of the true 11–17%. Each snapshot records
  how many orders were set aside (`excluded_not_yet_due`).
- **Untrusted outcomes:** an order with any quarantined lifecycle event (e.g.
  delivered with no delivery date) is left out of training; its label cannot
  be trusted.
- **Undelivered orders:** labels that rest on non-delivery (overdue, never
  delivered) are reported per snapshot; headline metrics are shown with and
  without them, so a data gap in delivery records cannot drive conclusions.
- **Leakage demonstration:** also train on a random split and report the metric
  gap against the time split, with an explanation.
- **Known risk:** a nationwide truckers' strike in late May 2018 may cause a
  late-delivery spike inside the validation window. Check in EDA; if
  confirmed, report its slice separately rather than tuning to it.
- **Gate:** a challenger is registered only if it beats both the rule baseline
  and the current champion on validation recall@K by a set margin, with no
  major slice (customer region, seller size) much worse.

## Delayed outcomes

`prediction-performance` evaluates the trailing `drift.window_days` ending on
`--ds`. It reads each saved batch and verifies its checksum against a successful
scoring manifest. API calls and retries are excluded. The selected model and
the original daily contact decisions stay fixed across cutoffs.

For a September 1 cutoff, the report uses events through August 31. An order
promised for September 1 stays out even if it arrived on August 29. An order
promised for August 31 that is still in transit counts as late. The report
also shows `delivered_only` metrics to reveal sensitivity to missing deliveries.

The report requires continuous daily order history in silver and quarantine
from the replay start through the day before the cutoff. Missing files could
hide a delivery. A gap or unmatched trusted handoff stops publication.
Each excluded order counts once, with quarantine taking precedence over
canceled or unavailable status, followed by orders still awaiting their due date.

- `coverage` is evaluated orders divided by all predictions. A `partial` report
  describes only the eligible subset, which may favor shorter promises.
- `contacts_selected` counts all saved selections. Precision@K uses selected
  orders with eligible outcomes. Recall@K uses all eligible late orders.
  No excluded order frees a slot for another order.
- PR-AUC uses average precision. ROC-AUC measures ranking and the Brier score
  measures probability error. Undefined metrics are JSON `null`.
- Each cutoff has its own report with daily batch hashes, model lineage and
  a hash of the joined evaluation rows. These are historical replay results.
  The report makes no promotion or retraining decisions.
