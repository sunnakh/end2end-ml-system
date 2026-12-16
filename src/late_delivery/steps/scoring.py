"""Score one existing gold partition with the active champion's refit model."""

from __future__ import annotations

import os
import time
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import fsspec
import polars as pl
from fsspec.implementations.local import LocalFileSystem

from late_delivery.config import Settings
from late_delivery.modeling.contact import select_contacts
from late_delivery.modeling.gate import Champion, read_champion
from late_delivery.modeling.inference import load_scorer
from late_delivery.platform.logs import log_event, run_log
from late_delivery.platform.storage import (
    PARQUET_FILE,
    LocalPartitionInfo,
    partition_path,
    read_partition,
    write_local_json,
    write_local_partition,
)


def _finish_manifest(path: Path, record: dict[str, object], started: float) -> float:
    duration = round(time.perf_counter() - started, 6)
    record.update(ended_at=datetime.now(UTC).isoformat(), duration_seconds=duration)
    write_local_json(path, record)
    return duration


def _attempt_paths(root: str, run_id: str) -> tuple[Path, str]:
    fs, local_root = fsspec.core.url_to_fs(root)
    if not isinstance(fs, LocalFileSystem):
        raise ValueError("batch scoring requires a local data root")
    base = Path(local_root) / "manifests" / "scoring" / run_id
    return base.with_suffix(".json"), str(base.with_suffix(".log.jsonl"))


def score_day(settings: Settings, ds: date, models_dir: Path) -> LocalPartitionInfo:
    """Keep a durable record of each attempt to publish a day of predictions."""
    run_id = f"{ds:%Y%m%d}-{uuid4().hex}"
    manifest_path, log_path = _attempt_paths(settings.paths.data_root, run_id)
    input_path = f"{partition_path(settings.paths.data_root, 'gold', 'scoring', ds)}/{PARQUET_FILE}"
    started = time.perf_counter()
    record: dict[str, object] = {
        "run_id": run_id,
        "ds": ds.isoformat(),
        "input_path": input_path,
        "log_path": log_path,
        "model_run_id": None,
        "status": "running",
        "started_at": datetime.now(UTC).isoformat(),
        "ended_at": None,
        "duration_seconds": None,
        "output": None,
        "error_type": None,
    }
    with run_log(
        log_path,
        component="scoring",
        run_id=run_id,
        ds=ds.isoformat(),
        secret=os.environ.get(settings.pii.salt_env, ""),
    ):
        log_event("run_started", input_path=input_path, manifest_path=str(manifest_path))
        write_local_json(manifest_path, record)
        try:
            champion = read_champion(models_dir)
            if champion is None:
                raise FileNotFoundError(f"no champion found at {models_dir / 'champion.json'}")
            record["model_run_id"] = champion.run_id
            log_event("model_selected", model_run_id=champion.run_id)
            partition = _score_partition(settings, ds, models_dir, champion)
        except Exception as exc:
            record.update(status="failed", error_type=type(exc).__name__)
            _finish_manifest(manifest_path, record, started)
            raise

        output = {
            "path": f"{partition.path}/{PARQUET_FILE}",
            "rows": partition.rows,
            "parquet_sha256": partition.parquet_sha256,
        }
        log_event("predictions_published", output=output)
        record.update(status="succeeded", output=output)
        try:
            duration = _finish_manifest(manifest_path, record, started)
        except OSError as exc:
            raise OSError(
                f"predictions were published. Could not finalize {manifest_path}. See {log_path}"
            ) from exc
        log_event("run_finished", seconds=duration)
    return partition


def _score_partition(
    settings: Settings, ds: date, models_dir: Path, champion: Champion
) -> LocalPartitionInfo:
    """Publish one traceable prediction row per handoff in the day."""
    scorer = load_scorer(models_dir, champion)
    scorer.check_date(ds)
    root = settings.paths.data_root
    features = read_partition(root, "gold", "scoring", ds)
    if "order_id" not in features.columns:
        raise ValueError(f"gold/scoring for {ds} is missing order_id")
    order_ids = features["order_id"]
    if (
        order_ids.dtype != pl.String
        or order_ids.null_count()
        or order_ids.n_unique() != len(order_ids)
    ):
        raise ValueError(f"gold/scoring for {ds} requires unique, non-null string order IDs")

    scores = scorer.score(features)
    scored = features.select("order_id").with_columns(
        pl.Series("score", scores, dtype=pl.Float64),
        pl.lit(ds).alias("handoff_date"),
    )
    predictions = (
        select_contacts(
            scored,
            budget_share=settings.training.budget_share,
            min_score=settings.training.min_score,
        )
        .sort(["score", "order_id"], descending=[True, False])
        .with_row_index("rank", offset=1)
        .select(
            "order_id",
            pl.col("handoff_date").alias("ds"),
            pl.lit(champion.run_id).alias("model_run_id"),
            pl.lit(scorer.commit).alias("model_commit"),
            pl.lit(scorer.snapshot).alias("snapshot_hash"),
            "score",
            "rank",
            "contacted",
            pl.lit(False).alias("fallback_used"),
            pl.lit("batch").alias("source"),
            pl.lit(None, dtype=pl.String).alias("request_id"),
            pl.lit(datetime.now(UTC)).alias("served_at"),
            pl.lit(None, dtype=pl.Boolean).alias("rule_flagged"),
        )
    )
    return write_local_partition(predictions, f"{root}/predictions/ds={ds}", ["rank"])
