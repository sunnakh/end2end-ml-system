"""Local replay checks for drift, delayed outcomes and the latest matching API benchmark."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AwareDatetime, BaseModel, Field, ValidationError

from late_delivery.config import MonitorConfig, Settings
from late_delivery.platform.drift import psi_band
from late_delivery.platform.storage import write_local_json
from late_delivery.steps.monitoring import DRIFT_FEATURES
from late_delivery.steps.prediction_batches import LINEAGE, Batch, load_batches, local_root
from late_delivery.steps.prediction_drift import drift_summary
from late_delivery.steps.prediction_performance import performance_summary

Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
Rate = Annotated[float, Field(ge=0, le=1)]
Summary = dict[str, Any]


class _Window(BaseModel):
    start: date
    end: date
    rows: int = Field(ge=0)


class _FeatureReport(BaseModel):
    ds: date
    window: _Window
    reference: _Window | None
    status: Literal["ok", "too_few_orders", "no_reference"]
    psi: dict[str, Nonnegative | None]


class _Measurements(BaseModel):
    requests: int = Field(gt=0)
    p95_ms: Nonnegative | None
    error_rate: Rate
    fallback_rate: Rate


class _Level(BaseModel):
    concurrency: int = Field(gt=0)
    passed: bool
    measured: _Measurements


class _Benchmark(BaseModel):
    # Only project aggregate fields. Never copy request samples or URLs into the report.
    started_at: AwareDatetime
    ds: date
    batch_sha256: str
    batch_orders: int
    model_run_id: str
    model_commit: str
    snapshot_hash: str
    target_p95_ms: float = Field(gt=0, allow_inf_nan=False)
    passed: bool
    levels: list[_Level] = Field(min_length=1)


def _features(root: Path, settings: Settings, performance: Summary) -> Summary:
    path = root / "reports/drift" / f"ds={performance['ds']}" / "report.json"
    if not path.is_file():
        return {"status": "missing"}
    try:
        report = _FeatureReport.model_validate_json(path.read_bytes(), strict=True)
    except ValidationError:
        raise ValueError(f"Invalid feature drift report at {path}") from None
    cfg = settings.drift
    ref = report.reference
    if ref and (ref.start != cfg.reference_start or ref.end != cfg.reference_end):
        raise ValueError("Feature drift report has a different reference period")
    if (
        report.ds.isoformat() != performance["ds"]
        or report.window.start.isoformat() != performance["start"]
        or report.window.end != report.ds
        or report.window.rows != performance["predictions"]
    ):
        raise ValueError("Feature drift report does not match the handoff window")
    if report.status != "ok":
        return {"status": report.status}
    if not ref or not ref.rows or ref.end >= report.window.start:
        return {"status": "invalid_reference"}
    if report.window.rows < max(1, cfg.min_rows):
        return {"status": "too_few_orders"}
    scores = {name: report.psi.get(name) for name in DRIFT_FEATURES}
    significant = {
        k: v for k, v in scores.items() if v is not None and psi_band(v) == "significant"
    }
    missing = [name for name, value in scores.items() if value is None]
    return {
        "status": "incomplete"
        if missing
        else psi_band(max(v for v in scores.values() if v is not None)),
        "reference": ref.model_dump(mode="json"),
        "psi": scores,
        "significant": significant,
        "unavailable": missing,
    }


def _benchmark(root: Path, batches: list[Batch], lineage: dict[str, str] | None) -> Summary:
    if not lineage:
        return {"status": "no_predictions"}
    days = {batch.ds: batch for batch in batches if batch.rows}
    latest: _Benchmark | None = None
    filename = ""
    for path in sorted((root / "reports/load-test").glob("*.json")):
        try:
            run = _Benchmark.model_validate_json(path.read_bytes(), strict=True)
        except ValidationError:
            raise ValueError(f"Invalid local load-test report at {path}") from None
        batch = days.get(run.ds.isoformat())
        if not batch or batch.parquet_sha256 != run.batch_sha256 or batch.rows != run.batch_orders:
            continue
        if run.model_dump(include=set(LINEAGE)) != lineage:
            continue
        if latest is None or run.started_at > latest.started_at:
            latest, filename = run, path.name
    if latest is None:
        return {"status": "no_matching_run"}
    failures = [
        level.concurrency
        for level in latest.levels
        if not level.passed
        or level.measured.p95_ms is None
        or level.measured.p95_ms >= latest.target_p95_ms
        or level.measured.error_rate
        or level.measured.fallback_rate
    ]
    return {
        **latest.model_dump(mode="json"),
        "file": filename,
        "status": "failed" if failures or not latest.passed else "passed",
        "failed_concurrency": failures,
    }


def _quality(performance: Summary, policy: MonitorConfig) -> Summary:
    metrics = performance["metrics"]
    predicted, actual = performance["mean_evaluated_score"], metrics["late_rate"]
    gap = predicted - actual if metrics["orders"] else None
    precision = metrics["precision_at_k"]
    lift = precision / actual if actual and precision is not None else None
    if metrics["orders"] < policy.min_evaluated:
        status = "too_few_orders"
    elif performance["coverage"] < policy.min_coverage:
        status = "low_coverage"
    else:
        status = "evaluated"
    return {"status": status, "calibration_gap": gap, "lift_at_k": lift}


def _checks(
    features: Summary, drift: Summary, quality: Summary, api: Summary, policy: MonitorConfig
) -> tuple[list[str], list[str]]:
    alerts, unavailable = [], []
    if features.get("significant"):
        alerts.append("feature_drift")
    if features["status"] not in ("stable", "moderate", "significant"):
        unavailable.append("feature_drift")
    if drift["status"] == "significant":
        alerts.append("prediction_drift")
    if drift["psi"] is None:
        unavailable.append("prediction_drift")
    if quality["status"] != "evaluated":
        unavailable.extend(["calibration", "contact_lift"])
    else:
        if abs(quality["calibration_gap"]) > policy.max_calibration_gap:
            alerts.append("calibration")
        if quality["lift_at_k"] is None:
            unavailable.append("contact_lift")
        elif quality["lift_at_k"] <= 1:
            alerts.append("contact_lift")
    if api["status"] == "failed":
        alerts.append("api_benchmark")
    elif api["status"] != "passed":
        unavailable.append("api_benchmark")
    return alerts, unavailable


def _predictions(
    settings: Settings, ds: date, cutoff: date
) -> tuple[Summary, Summary, list[Batch]]:
    # Load once so drift and quality always use the same publication, even across a rerun.
    width = settings.drift.window_days
    days = [ds - timedelta(days=i) for i in reversed(range(2 * width))]
    batches, scores = load_batches(local_root(settings), days, include_contacts=True)
    drift = drift_summary(batches, scores, settings.drift.min_rows)
    current = scores.filter(scores["ds"] >= days[width])
    performance = performance_summary(settings, batches[width:], current, cutoff)
    return drift, performance, batches[width:]


def monitor(settings: Settings, ds: date, cutoff: date) -> Path:
    """Refresh aggregate checks without scoring, serving, training or replacing input reports."""
    root = local_root(settings)
    drift, performance, batches = _predictions(settings, ds, cutoff)
    features = _features(root, settings, performance)
    api = _benchmark(root, batches, performance["lineage"])
    quality = _quality(performance, settings.monitor)
    alerts, unavailable = _checks(features, drift, quality, api, settings.monitor)
    report: dict[str, object] = {
        "ds": ds.isoformat(),
        "cutoff_exclusive": cutoff.isoformat(),
        "status": "warning" if alerts else "incomplete" if unavailable else "ok",
        "alerts": alerts,
        "unavailable": unavailable,
        "runbook": "docs/runbooks/monitor.md",
        "policy": settings.monitor.model_dump(),
        "feature_drift": features,
        "prediction_drift": drift,
        "performance": performance,
        "quality": quality,
        "api_benchmark": api,
    }
    path = root / "reports/monitor" / f"ds={ds}" / f"cutoff={cutoff}" / "report.json"
    write_local_json(path, report)
    return path
