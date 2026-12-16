import json
from pathlib import Path

import polars as pl
import pytest

from late_delivery.config import Settings
from late_delivery.steps.prediction_drift import prediction_drift
from tests.conftest import make_settings
from tests.steps.batches import DAY, publish

SCORES = [i / 100 for i in range(100)]


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(
        tmp_path,
        tmp_path,
        drift={
            "reference_start": "2017-06-01",
            "reference_end": "2017-08-31",
            "window_days": 2,
            "min_rows": 100,
        },
    )


def test_adjacent_complete_windows_ignore_api_retries_and_future_days(
    tmp_path: Path, settings: Settings
) -> None:
    for offset in range(4):
        path = publish(tmp_path, offset, SCORES if offset % 2 else [])
        (path.parent / "api-retry.parquet").write_bytes(b"ignore this")
    publish(tmp_path, -1, [1.0], model_run_id="new")
    publish(tmp_path, 4, [1.0], model_run_id="old")

    path = prediction_drift(settings, DAY)
    before = path.read_bytes()
    assert b"private" not in before
    report = json.loads(before)
    assert report["status"] == "stable" and report["psi"] == 0
    assert report["lineage"]["model_run_id"] == "champ"
    ref, current = report["reference"], report["window"]
    assert (ref["start"], ref["end"]) == ("2018-08-23", "2018-08-24")
    assert (current["start"], current["end"]) == ("2018-08-25", "2018-08-26")
    assert ref["rows"] == current["rows"] == 100
    assert ref["mean_score"] == pytest.approx(0.495)
    assert current["p95_score"] == pytest.approx(0.9405)
    assert [d["rows"] for d in current["batches"]] == [100, 0]
    assert prediction_drift(settings, DAY).read_bytes() == before

    publish(tmp_path, 1, [0.99] * 100)
    changed = json.loads(prediction_drift(settings, DAY).read_text())
    assert changed["status"] == "significant" and changed["psi"] > 0.25


@pytest.mark.parametrize(
    ("ref", "current", "status"),
    [
        ([], SCORES, "too_few_orders"),
        (SCORES, [], "too_few_orders"),
        (SCORES[:99], SCORES, "too_few_orders"),
        (SCORES, SCORES[:99], "too_few_orders"),
        ([0.8] * 100, SCORES, "constant_reference"),
        ([], [], "too_few_orders"),
    ],
)
def test_unusable_windows_cannot_look_stable(
    tmp_path: Path, settings: Settings, ref: list[float], current: list[float], status: str
) -> None:
    for offset, scores in enumerate([[], current, [], ref]):
        publish(tmp_path, offset, scores)
    report = json.loads(prediction_drift(settings, DAY).read_text())
    assert report["status"] == status and report["psi"] is None
    if not current:
        assert report["window"]["mean_score"] is report["window"]["p95_score"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"model_run_id": "other"},
        {"snapshot_hash": "other"},
        {"model_commit": "other"},
        {"ds": DAY},
        {"source": "api"},
        {"fallback_used": True},
        {"score": float("nan")},
        {"score": 1.01},
        {"score": -0.1},
        {"score": pl.lit(None, dtype=pl.Float64)},
        {"order_id": "duplicate"},
    ],
)
def test_invalid_predictions_preserve_last_report(
    tmp_path: Path, settings: Settings, change: dict
) -> None:
    for offset in range(4):
        publish(tmp_path, offset, SCORES)
    report = prediction_drift(settings, DAY)
    previous = report.read_bytes()
    publish(tmp_path, 2, SCORES, **change)
    with pytest.raises(ValueError):
        prediction_drift(settings, DAY)
    assert report.read_bytes() == previous


def test_missing_batch_and_mismatched_checksum_fail_closed(
    tmp_path: Path, settings: Settings
) -> None:
    for offset in range(3):
        publish(tmp_path, offset, SCORES)
    with pytest.raises(ValueError, match="Missing 1 batch"):
        prediction_drift(settings, DAY)
    path = publish(tmp_path, 3, SCORES)
    pl.read_parquet(path).with_columns(score=pl.lit(0.3)).write_parquet(path)
    with pytest.raises(ValueError, match="manifest"):
        prediction_drift(settings, DAY)
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize(
    ("psi_value", "status"),
    [
        (0.0999, "stable"),
        (0.1, "moderate"),
        (0.25, "moderate"),
        (0.2501, "significant"),
    ],
)
def test_psi_bands_use_unrounded_values(
    tmp_path: Path,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    psi_value: float,
    status: str,
) -> None:
    for offset in range(4):
        publish(tmp_path, offset, SCORES)
    monkeypatch.setattr("late_delivery.steps.prediction_drift.psi", lambda *_: psi_value)
    report = json.loads(prediction_drift(settings, DAY).read_text())
    assert report["status"] == status and report["psi"] == psi_value


def test_failed_attempt_cannot_authorize_an_output(tmp_path: Path, settings: Settings) -> None:
    for offset in range(4):
        publish(tmp_path, offset, SCORES)
    path = tmp_path / "manifests/scoring/20180826-attempt.json"
    attempt = json.loads(path.read_text())
    attempt["status"] = "failed"
    path.write_text(json.dumps(attempt))
    with pytest.raises(ValueError, match="manifest"):
        prediction_drift(settings, DAY)
