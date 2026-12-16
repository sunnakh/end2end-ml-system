"""Evaluate published contact decisions against outcomes known before a cutoff."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from late_delivery.config import Settings
from late_delivery.features import CLOSED_STATUSES, DELIVERED, ESTIMATED, HANDOFF, label_at_cutoff
from late_delivery.modeling.metrics import average_precision, brier, roc_auc
from late_delivery.platform.storage import PARQUET_FILE, content_hash, write_local_json
from late_delivery.steps.prediction_batches import LINEAGE, Batch, load_batches, local_root
from late_delivery.steps.silver import latest_state


def _history(table: Path, start: date, cutoff: date, ids: pl.Series) -> pl.LazyFrame:
    # Even empty days have a file. A missing day could hide a delivery or a rejection.
    paths = []
    for offset in range((cutoff - start).days):
        day = start + timedelta(days=offset)
        path = table / f"ds={day}" / PARQUET_FILE
        if not path.is_file():
            raise FileNotFoundError(f"Incomplete outcome history: missing {path}")
        paths.append(path)
    return pl.scan_parquet(paths, hive_partitioning=False).filter(
        pl.col("order_id").is_in(ids.implode())
    )


def _outcomes(root: Path, start: date, cutoff: date, scores: pl.DataFrame) -> pl.DataFrame:
    ids = scores["order_id"]
    rejected = _history(root / "quarantine/orders", start, cutoff, ids).select("order_id").unique()
    events = _history(root / "silver/orders_changelog", start, cutoff, ids).select(
        "order_id", "_event_rank", "_change_ts", "order_status", HANDOFF, ESTIMATED, DELIVERED
    )
    state = latest_state(events.filter(pl.col("_change_ts").dt.date() < cutoff)).collect()
    joined = scores.join(state, on="order_id", how="left").with_columns(
        pl.col("order_id").is_in(rejected.collect()["order_id"].implode()).alias("quarantined")
    )
    # An unmatched prediction must never silently disappear from the denominator.
    valid = (
        (pl.col(HANDOFF).dt.date() == pl.col("ds"))
        & pl.col(ESTIMATED).is_not_null()
        & pl.col("order_status").is_not_null()
        & (pl.col(DELIVERED).is_null() | (pl.col(DELIVERED).dt.date() < cutoff))
    )
    if joined.filter(~pl.col("quarantined") & ~valid.fill_null(False)).height:
        raise ValueError("Missing or inconsistent lifecycle for a batch handoff")

    # Exclude early arrivals too until the promised day is over.
    reason = (
        pl.when(pl.col("quarantined"))
        .then(pl.lit("quarantined"))
        .when(pl.col("order_status").is_in(CLOSED_STATUSES))
        .then(pl.lit("closed"))
        .when(pl.col(ESTIMATED).dt.date() >= cutoff)
        .then(pl.lit("not_yet_due"))
        .otherwise(None)
    )
    labeled = joined.with_columns(reason.alias("excluded"), label_at_cutoff(joined, cutoff)["late"])
    return labeled.select(
        "order_id",
        "score",
        "contacted",
        "excluded",
        pl.when(pl.col("excluded").is_null()).then(pl.col("late")).alias("late"),
        pl.col(DELIVERED).is_null().alias("undelivered"),
    )


def _metrics(rows: pl.DataFrame) -> dict[str, float | None]:
    # Keep the original daily selections. Re-ranking only resolved orders would change K.
    y, scores = rows["late"].to_numpy(), rows["score"].to_numpy()
    orders = rows.height
    late = int(y.sum())
    contacts = int(rows["contacted"].sum())
    caught = int(rows.filter(pl.col("contacted"))["late"].sum())
    return {
        "orders": orders,
        "late": late,
        "contacts": contacts,
        "caught": caught,
        "late_rate": late / orders if orders else None,
        "recall_at_k": caught / late if late else None,
        "precision_at_k": caught / contacts if contacts else None,
        "pr_auc": average_precision(y, scores) if late else None,
        "roc_auc": roc_auc(y, scores) if 0 < late < orders else None,
        "brier": brier(y, scores) if orders else None,
    }


def performance_summary(
    settings: Settings, batches: list[Batch], scores: pl.DataFrame, cutoff: date
) -> dict[str, Any]:
    """Evaluate only verified handoffs and compute risk on the same rows as the labels."""
    ds = date.fromisoformat(batches[-1].ds)
    if cutoff <= ds:
        raise ValueError("The exclusive cutoff must be after the last handoff day")
    if (
        date.fromisoformat(batches[0].ds) < settings.replay.start
        or cutoff - timedelta(days=1) > settings.replay.end
    ):
        raise ValueError("The handoff window and outcome history must fall within the replay")
    outcomes = _outcomes(local_root(settings), settings.replay.start, cutoff, scores)
    mature = outcomes.filter(pl.col("excluded").is_null())
    if mature["late"].null_count():
        raise ValueError("A mature prediction has no label")
    excluded = {
        key: outcomes.filter(pl.col("excluded") == key).height
        for key in ("quarantined", "closed", "not_yet_due")
    }
    status = "complete" if mature.height == scores.height else "partial"
    if not mature.height:
        status = "no_mature_labels" if scores.height else "empty_window"
    return {
        "start": batches[0].ds,
        "ds": ds.isoformat(),
        "cutoff_exclusive": cutoff.isoformat(),
        "status": status,
        "lineage": scores.select(LINEAGE).row(0, named=True) if scores.height else None,
        "batches": [asdict(batch) for batch in batches],
        "outcomes_sha256": content_hash(outcomes, ["order_id"]),
        "predictions": scores.height,
        "contacts_selected": int(scores["contacted"].sum()),
        "coverage": mature.height / scores.height if scores.height else None,
        "mean_evaluated_score": float(mature["score"].to_numpy().mean()) if mature.height else None,
        "excluded": excluded,
        "late_without_delivery": int(mature["undelivered"].sum()),
        "metrics": _metrics(mature),
        "delivered_only": _metrics(mature.filter(~pl.col("undelivered"))),
    }


def prediction_performance(settings: Settings, ds: date, cutoff: date) -> Path:
    """Publish one as-of evaluation of the saved trailing handoff window."""
    root = local_root(settings)
    days = [ds - timedelta(days=i) for i in reversed(range(settings.drift.window_days))]
    batches, scores = load_batches(root, days, include_contacts=True)
    report = performance_summary(settings, batches, scores, cutoff)
    path = root / "reports/prediction-performance" / f"ds={ds}" / f"cutoff={cutoff}" / "report.json"
    write_local_json(path, report)
    return path
