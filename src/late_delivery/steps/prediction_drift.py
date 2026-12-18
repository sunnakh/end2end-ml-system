"""Compare adjacent handoff windows using published batch probabilities only."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from late_delivery.config import Settings
from late_delivery.platform.drift import psi, psi_band
from late_delivery.platform.storage import write_local_json
from late_delivery.steps.prediction_batches import LINEAGE, Batch, load_batches, local_root


@dataclass(frozen=True)
class Window:
    """Aggregate probabilities and the exact daily files used."""

    start: str
    end: str
    rows: int
    mean_score: float | None
    p95_score: float | None
    batches: list[Batch]


def _window(batches: list[Batch], scores: pl.Series) -> Window:
    return Window(
        start=batches[0].ds,
        end=batches[-1].ds,
        rows=len(scores),
        mean_score=float(scores.to_numpy().mean()) if len(scores) else None,
        p95_score=scores.quantile(0.95, interpolation="linear"),
        batches=batches,
    )


def _compare(reference: pl.Series, current: pl.Series, minimum: int) -> tuple[str, float | None]:
    if min(len(reference), len(current)) < max(1, minimum):
        return "too_few_orders", None
    if reference.n_unique() == 1:
        # Quantile bins cannot distinguish a downward shift from a constant reference.
        return "constant_reference", None
    value = psi(reference, current)
    if value is None:
        raise ValueError("Unable to compute prediction PSI")
    return psi_band(value), value


def drift_summary(batches: list[Batch], frame: pl.DataFrame, min_rows: int) -> dict[str, Any]:
    """Compare two adjacent windows from the same verified set of batches."""
    width = len(batches) // 2
    split = sum(batch.rows for batch in batches[:width])
    reference, current = frame["score"][:split], frame["score"][split:]
    status, value = _compare(reference, current, min_rows)
    return {
        "ds": batches[-1].ds,
        "status": status,
        "psi": value,
        "min_rows": min_rows,
        "lineage": frame.select(LINEAGE).row(0, named=True) if frame.height else None,
        "reference": asdict(_window(batches[:width], reference)),
        "window": asdict(_window(batches[width:], current)),
    }


def prediction_drift(settings: Settings, ds: date, *, score_missing: bool = False) -> Path:
    """Publish a report for two complete, non-overlapping windows ending on ds."""
    root = local_root(settings)
    days = [ds - timedelta(days=i) for i in reversed(range(2 * settings.drift.window_days))]
    batches, frame = load_batches(root, days, fill_from=settings if score_missing else None)
    path = root / "reports" / "prediction-drift" / f"ds={ds}" / "report.json"
    write_local_json(path, drift_summary(batches, frame, settings.drift.min_rows))
    return path
