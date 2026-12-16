"""Manifest-verified batch predictions shared by local monitoring reports."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import fsspec
import polars as pl
from fsspec.implementations.local import LocalFileSystem

from late_delivery.config import Settings
from late_delivery.modeling.gate import read_champion
from late_delivery.platform.storage import PARQUET_FILE
from late_delivery.steps.scoring import score_day

LINEAGE = ["model_run_id", "model_commit", "snapshot_hash"]
_COLUMNS = ["order_id", "ds", "score", "source", "fallback_used", *LINEAGE]


@dataclass(frozen=True)
class Batch:
    """One verified scoring output, including days with no handoffs."""

    ds: str
    rows: int
    parquet_sha256: str
    model_run_id: str


def local_root(settings: Settings) -> Path:
    """Reports and their input manifests currently require a local filesystem."""
    fs, path = fsspec.core.url_to_fs(settings.paths.data_root)
    if not isinstance(fs, LocalFileSystem):
        raise ValueError("Prediction monitoring requires a local data root")
    return Path(path)


def _batch_path(root: Path, ds: date) -> Path:
    return root / "predictions" / f"ds={ds}" / PARQUET_FILE


def _verified_batch(root: Path, ds: date, include_contacts: bool) -> tuple[Batch, pl.DataFrame]:
    # Read once so the digest and the rows always refer to the same publication.
    raw = _batch_path(root, ds).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    frame = pl.read_parquet(raw, columns=[*_COLUMNS, "contacted"] if include_contacts else _COLUMNS)
    if include_contacts and (
        frame.schema["contacted"] != pl.Boolean or frame["contacted"].null_count()
    ):
        raise ValueError(f"Invalid contact decisions for {ds}")
    manifests = root / "manifests" / "scoring"
    for path in sorted(manifests.glob(f"{ds:%Y%m%d}-*.json")):
        attempt = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(attempt, dict) or attempt.get("status") != "succeeded":
            continue
        output = attempt.get("output")
        model = attempt.get("model_run_id")
        if not isinstance(output, dict) or not isinstance(model, str) or not model.strip():
            continue
        if (
            attempt.get("ds") == ds.isoformat()
            and output.get("parquet_sha256") == digest
            and output.get("rows") == frame.height
            and (frame["model_run_id"] == model).fill_null(False).all()
        ):
            _validate_rows(frame, ds)
            return Batch(ds.isoformat(), frame.height, digest, model), frame
    raise ValueError(f"No successful scoring manifest matches the batch for {ds}")


def _validate_rows(frame: pl.DataFrame, ds: date) -> None:
    if (
        frame.schema["ds"] != pl.Date
        or frame.schema["fallback_used"] != pl.Boolean
        or not frame.schema["score"].is_float()
        or any(frame.schema[key] != pl.String for key in ["order_id", "source", *LINEAGE])
    ):
        raise ValueError(f"Invalid prediction schema for {ds}")
    valid = (
        (pl.col("ds") == ds)
        & (pl.col("source") == "batch")
        & ~pl.col("fallback_used")
        & pl.col("score").is_finite()
        & pl.col("score").is_between(0, 1)
        & pl.all_horizontal(pl.col(key).str.strip_chars() != "" for key in ["order_id", *LINEAGE])
    )
    if not frame.select(valid.fill_null(False).all()).item():
        raise ValueError(f"Invalid batch probabilities, handoff date or provenance for {ds}")


def load_batches(
    root: Path,
    days: list[date],
    *,
    fill_from: Settings | None = None,
    include_contacts: bool = False,
) -> tuple[list[Batch], pl.DataFrame]:
    """Read a complete window, optionally filling gaps for a drift comparison."""
    missing = [day for day in days if not _batch_path(root, day).exists()]
    if missing and fill_from is None:
        raise ValueError(
            f"Missing {len(missing)} batch day(s) starting {missing[0]}. "
            "Run score-day for each missing date or use prediction-drift --score-missing."
        )
    loaded = {
        day: _verified_batch(root, day, include_contacts) for day in days if day not in missing
    }
    if missing and fill_from is not None:
        models = Path(fill_from.training.models_dir)
        champion = read_champion(models)
        if champion is None or any(
            batch.model_run_id != champion.run_id for batch, _ in loaded.values() if batch.rows
        ):
            raise ValueError("Filling missing days requires the same champion as existing scores")
        for day in missing:
            if not _batch_path(root, day).exists():
                score_day(fill_from, day, models)
            loaded[day] = _verified_batch(root, day, include_contacts)

    batches = [loaded[day][0] for day in days]
    combined = pl.concat([loaded[day][1] for day in days])
    if combined["order_id"].n_unique() != combined.height:
        raise ValueError("Duplicate order IDs across batch predictions")
    if combined.select(LINEAGE).n_unique() > 1:
        raise ValueError("Cannot compare predictions from different model runs or snapshots")
    return batches, combined
