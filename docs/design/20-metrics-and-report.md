# Metrics and report (M3)

## The daily contact decision

Each handoff day: K = 5% of that day's handoffs, rounded down, at least 1.
Contact the top K orders by score, but only those with score > 0.10 (break-even
from the R$2 / R$20 cost ratio). A day may use fewer than K contacts.

In June–July 2018 the late rate (2–3%) is below the 5% budget, so even a perfect
ranking must spend part of the budget on on-time orders. The 0.10 minimum score
holds contacts back only where predicted risk is low; on real data the models
still used nearly the whole budget (e.g. 282–297 of 299 in June). The report
shows contacts used vs budget per month.

## Metrics (written from scratch, checked against scikit-learn in tests)

| Metric | Definition | Role |
| --- | --- | --- |
| Recall@K | late orders contacted ÷ all late orders, summed over the days of the period | primary, used by the gate |
| PR-AUC | average precision over all orders of the period | primary |
| Precision@K | late orders contacted ÷ contacts sent | guardrail |
| ROC-AUC | rank-based (Mann–Whitney) | guardrail |
| Brier score, reliability curve | 10 equal-count bins | calibration guardrail |
| Net savings (simulated) | R$20 × late orders contacted − R$2 × contacts | business, shown against the rule |

**Confidence intervals:** bootstrap over handoff **days** (whole days resampled,
since the budget is per day), 1,000 resamples, 95% percentile intervals. Model
comparisons use the paired difference on the same resampled days.

## How results are shown

- **Per month** of validation and test, each with its own late rate, so a low
  precision@K in June (2% late) is not read as a failure.
- **Lift over the month's base rate** for precision@K (precision@K ÷ late rate),
  comparable across months.
- **Fixed split vs walk-forward** side by side per test month.
- **Training windows** (full / 9 / 6 months) compared on validation.
- **With and without** orders labeled late only because they never arrived.
- **Slices:** region and seller size (see [Data and splits](18-training-data-and-splits.md)).
- **Leakage demonstration:** the chosen model type retrained on a random 80/20
  split of the same rows (train + validation period), PR-AUC and recall@K
  compared with the time split, and the gap explained in the report.

## The report

Every completed run writes these files to `data/models/runs/<run_id>/`:

- `report.md`: what was trained, on which snapshots, the gate decision and its
  reasons, the month-by-month tables, the leakage check and notes.
- `metrics.json`: every number, including the full candidate list, slices and
  never-delivered results that the report only points to.
- `reliability.png`, `pr_curve.png`: calibration and PR curves on validation and test.
- `gate_model.pkl` is the train-only fit used in the gate. `model.pkl` is the
  refit on train and validation used for testing and later serving. The run
  saves both files even when the gate keeps the existing champion.
- `run.json` records snapshot hashes, config, git commit, seed, timings, and the
  candidate metadata. `candidate.model_path` and `candidate.gate_model_path`
  resolve relative to `training.models_dir` or the `--models-dir` override.
  `gate_passed` records the validation decision, and `expected_champion_revision`
  identifies the champion state the gate evaluated against. The manifest is
  published after the report and plots. `champion.json` records actual promotions.

Training reserves the run ID when it starts. Use a new ID for each attempt,
including retries. Runs created before candidate persistence retain their
original artifacts and may only have reports and metrics.

## MLflow

`make train` registers each completed candidate, including runs blocked by the
gate. The `late-delivery` experiment records the project run ID, commit, snapshot
hashes, gate outcome, model parameters, and validation metrics. The report,
full metrics JSON, run manifest, plots, and complete training log are run
artifacts. Each version of the `late-delivery` registered model points to the
`candidate/` artifact directory with both pickle files. Load trusted artifacts
with the project's `load_model` using the matching checkout and dependencies.
A passing run updates `champion.json` after the report and MLflow registration
are complete.

The SQLite database (`mlflow.db`) and artifact store (`mlflow-artifacts/`) live
under `training.models_dir` or the `--models-dir` override. If registration
fails, `uv run late-delivery register --run-id <run_id>` resumes registration
and any pending automatic promotion using the same models directory. It reuses
any MLflow version already created for that run. If the champion changed
since evaluation, the candidate stays registered and needs a new gated run
before it can be automatically promoted.

Inspect the default store locally using the
[MLflow server CLI](https://mlflow.org/docs/latest/self-hosting/index.html).

```bash
uv run mlflow server --backend-store-uri sqlite:///data/models/mlflow.db --host 127.0.0.1 --port 5000
```

## Promotion and rollback

```bash
uv run late-delivery promote <run_id> --reason "<why the override is justified>"
uv run late-delivery rollback --reason "<why the previous champion is needed>"
```

Manual promotion requires a completed registered version, two loadable model
files matching its registry artifacts, and matching decision and evaluation
snapshots. Only the `beats champion` check can be overridden. Snapshot IDs
identify the training data. New runs also record SHA-256 of the Parquet files,
so promotion can detect file damage. Older registered runs are checked against
the snapshot IDs in their metadata.

Automatic promotion, manual promotion, and rollback append an entry to
`champion.json` under `promotions`. Each entry records the acting mode, reason,
timestamp, new run, and previous champion. New automatic and manual promotions
record the MLflow version. Rollback restores the immediate predecessor after
checking it can be loaded. The pointer and audit entry are written together. If
the champion changes during validation, the command stops for operator review.
