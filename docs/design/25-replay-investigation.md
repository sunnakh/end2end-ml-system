# August replay investigation

**Recommendation — hold promotion.** The current logistic regression gave
too much risk to orders with ample delivery time. The existing rule identified
more late orders at the same daily budget in both weeks. In the saved replay,
overdue orders counted themselves in seller history.

This is a post-hoc investigation of the local Olist replay. It uses champion
`20261121T090615Z-8bee679` and the evaluation snapshot `05fca140a8e8` with an
exclusive cutoff of 2018-10-17. It measures selection quality. No customers
were contacted and the effect of sending a warning is unknown.

## Where the model missed

The [monitor](../runbooks/monitor.md) flagged a calibration gap above five
percentage points for August 20–26. The preceding week shows the same pattern.

| 2018 handoffs | Evaluated / scored | Mean predicted risk | Observed late rate | Gap in percentage points | Late orders caught by model / rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aug 13–19 | 1,948 / 1,949 | 16.07% | 7.80% | +8.26 | 29 / 38 |
| Aug 20–26 | 1,637 / 1,639 | 14.42% | 4.83% | +9.60 | 19 / 30 |

Gaps use unrounded values. Both policies selected 96 orders in the first week
and 79 in the second. One second-week rule selection was still awaiting its
due date. It kept its slot and contributed no observed hit. Excluding all
ten overdue orders without delivery records in the second week leaves a
10.20 percentage point gap.

| Aug 20–26, time left at handoff | Evaluated | Mean predicted risk | Late | Model selections | Late orders selected |
| --- | ---: | ---: | ---: | ---: | ---: |
| Under 5 days | 301 | 15.65% | 68 (22.59%) | 18 | 17 |
| 5 days or more | 1,336 | 14.14% | 11 (0.82%) | 61 | 2 |

The second group accounts for about 189 expected late orders but only 11
observed. In the first group the model underpredicted risk. A uniform downward
adjustment would worsen that error. A strictly increasing recalibration also
preserves ranking, although it can change who clears the 10% contact threshold.
See the [earlier August analysis](23-training-results.md#august-check-post-hoc)
for the origin of the five-day split.

## What was already known at handoff

Across the two weeks, 57 orders were already past their promised **calendar
day**. The model selected 18 of them and the rule selected 33. Another 29
were due on the handoff day. A negative fractional `remaining_days` alone
cannot distinguish the two cases because estimated timestamps use midnight.

As a sensitivity check, exclude only already-overdue orders from selection
and refill slots using each policy's original ranking and daily budget. Keep
same-day orders eligible. Of 174 known late outcomes in this population, the
model caught 33 and the rule caught 41 with 175 selections each. One rule
selection was unresolved. This hypothetical policy leaves the saved selections
intact. A future evaluation should distinguish proactive warnings from messages
about delays that have already occurred.

## Why the drift checks differ

Feature PSI compares each week with June–August 2017 (11,286 orders).
Prediction PSI compares the two adjacent weeks and was 0.032. Both weeks
already had shorter delivery promises than the historical reference.

| Feature | Aug 13–19 vs 2017 PSI | Aug 20–26 vs 2017 PSI | Week-to-week PSI |
| --- | ---: | ---: | ---: |
| Promised days | 1.204 | 1.157 | 0.020 |
| Remaining days | 1.136 | 1.103 | 0.013 |
| Seller prior late rate | 0.648 | 0.537 | 0.031 |
| Total freight | 0.389 | 0.375 | 0.024 |

Mean promised time fell from 23.64 days in the reference to 16.30 and 15.99
days. The share with under five days left rose from 0.58% to 16.98% and
18.36%. These observations do not establish why promises changed.

## Seller history defect

[`_seller_history`](../../src/late_delivery/features.py) includes outcomes
known strictly before handoff. An order becomes known late at the start of
the day after its promise. Before the fix, a later handoff let the current
order enter its own seller totals, violating the [earlier-order rule](05-feature-rules.md).
With a single order promised August 2 and handed off at noon August 3, the
function returned one prior order and a 100% late rate. Expected values are
zero and null. No future event is needed to trigger this defect.

Removing the current order from each seller's counts before aggregation
changed the prior count and rate on 15 reference orders and all 57 overdue
August handoffs. Recomputing seller late-rate PSI this way reduced the second
week's value from 0.537 to 0.532, still above 0.25. This check did not rescore
the model. The effect on probabilities remains unknown.

## Verification and next decision

- Matched all 14 daily batch digests to successful scoring manifests and the
  saved monitor report. Verified unique IDs, common model lineage, gold handoffs
  and saved decisions using the [daily policy](03-business-assumptions.md).
- Checked the evaluation Parquet digest against its metadata. All 3,585 mature
  feature rows matched the snapshot. Raw Olist timestamps reproduced the
  promise lengths, maturity exclusions and labels. Raw item sums reproduced
  freight. The saved feature and prediction PSI values were reproducible.
- Applied the [rule](19-models.md) to the same handoffs before excluding
  immature outcomes. The comparison uses the original daily budget, with the
  minimum probability threshold applied only to the model.

The corrected calculation removes the current order once per seller before
aggregation. A separate count using the same outcome timestamps matched the
corrected counts and rates on all 14,874 orders across the three windows.
[Regression tests](../../tests/test_features.py) cover the midnight boundary,
duplicate items, multiple sellers and other overdue orders in the same batch.

Rebuild features and snapshots separately from the current artifacts before
comparing models. The saved predictions still use the original features.
Keep the [evaluation gate](21-evaluation-gate.md) unchanged. These August
windows have already informed the diagnosis and cannot serve as a fresh test.
