import hashlib
import json
from pathlib import Path

import polars as pl
import pytest

from late_delivery import cli
from late_delivery.config import MonitorConfig, Settings
from late_delivery.steps.monitor import monitor
from late_delivery.steps.monitoring import DRIFT_FEATURES
from tests.conftest import make_settings
from tests.steps.batches import CUTOFF, DAY, ONE, history, publish


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    history(tmp_path)
    for offset in (0, 1):
        publish(tmp_path, offset, [0.9, 0.1], contacted=pl.Series([True, False]))
    return make_settings(
        tmp_path,
        tmp_path,
        replay={"start": DAY - ONE, "end": CUTOFF},
        drift={
            "reference_start": DAY - ONE,
            "reference_end": DAY - ONE,
            "window_days": 1,
            "min_rows": 2,
        },
        training={"evaluation_cutoff": CUTOFF},
        monitor={"min_evaluated": 2},
    )


def feature_report(root: Path, *, rows: int = 2, value: float | None = 0.03) -> None:
    folder = root / "reports/drift" / f"ds={DAY}"
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "ds": str(DAY),
        "status": "ok",
        "reference": {"start": str(DAY - ONE), "end": str(DAY - ONE), "rows": 8},
        "window": {"start": str(DAY), "end": str(DAY), "rows": rows},
        "psi": {**dict.fromkeys(DRIFT_FEATURES, 0.1), "promised_days": value},
    }
    (folder / "report.json").write_text(json.dumps(report))


def benchmark(
    root: Path,
    hour: int = 1,
    *,
    p95: float | None = 30,
    errors: float = 0,
    fallback: float = 0,
    passed: bool = True,
    **changes: object,
) -> None:
    batch = root / "predictions" / f"ds={DAY}" / "part-0.parquet"
    folder = root / "reports/load-test"
    folder.mkdir(parents=True, exist_ok=True)
    report = {
        "ds": str(DAY),
        "started_at": f"2026-12-14T{hour:02}:00:00+00:00",
        "batch_orders": 2,
        "batch_sha256": hashlib.sha256(batch.read_bytes()).hexdigest(),
        "model_run_id": "champ",
        "model_commit": "abc",
        "snapshot_hash": "snapshot",
        "target_p95_ms": 100,
        "passed": passed,
        "levels": [
            {
                "concurrency": 8,
                "passed": passed,
                "measured": {
                    "requests": 100,
                    "p95_ms": p95,
                    "error_rate": errors,
                    "fallback_rate": fallback,
                },
                "samples": [{"request_id": "private-request"}],
            }
        ],
        **changes,
    }
    (folder / f"run-{10 - hour}.json").write_text(json.dumps(report))


def test_latest_matching_benchmark_and_atomic_report(tmp_path: Path, settings: Settings) -> None:
    feature_report(tmp_path, value=0.25001)
    benchmark(tmp_path)
    benchmark(tmp_path, 2, p95=140, passed=False)
    benchmark(tmp_path, 3, batch_sha256="stale")
    benchmark(tmp_path, 4, model_run_id="other")
    benchmark(tmp_path, 5, snapshot_hash="different")
    path = monitor(settings, DAY, CUTOFF)
    before = path.read_bytes()
    report = json.loads(before)
    assert report["status"] == "warning"
    assert report["alerts"] == ["feature_drift", "api_benchmark"]
    assert report["unavailable"] == []
    assert report["feature_drift"]["significant"] == {"promised_days": 0.25001}
    assert report["prediction_drift"]["status"] == "stable"
    assert report["api_benchmark"]["file"] == "run-8.json"
    assert report["api_benchmark"]["failed_concurrency"] == [8]
    assert b"private-" not in before
    assert monitor(settings, DAY, CUTOFF).read_bytes() == before
    feature_report(tmp_path, rows=3)
    with pytest.raises(ValueError, match="handoff window"):
        monitor(settings, DAY, CUTOFF)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "changes",
    [
        {"p95": 100},
        {"p95": None, "errors": 1},
        {"errors": 0.01},
        {"fallback": 0.03},
        {"passed": False},
    ],
)
def test_benchmark_guardrails(tmp_path: Path, settings: Settings, changes: dict) -> None:
    benchmark(tmp_path, **changes)
    report = json.loads(monitor(settings, DAY, CUTOFF).read_text())
    assert report["alerts"] == ["api_benchmark"]
    assert report["unavailable"] == ["feature_drift"]


def test_coverage_and_calibration_use_same_rows(tmp_path: Path, settings: Settings) -> None:
    publish(tmp_path, 0, [0.5, 0.4, 0.3, 0.99], contacted=pl.Series([False, True, False, False]))
    feature_report(tmp_path, rows=4, value=0.6)
    path = monitor(settings, DAY, CUTOFF)
    report = json.loads(path.read_text())
    assert report["quality"]["status"] == "low_coverage"
    assert report["performance"]["coverage"] == 0.75
    assert report["performance"]["mean_evaluated_score"] == pytest.approx(0.4)
    assert report["quality"]["calibration_gap"] == pytest.approx(0.4 - 2 / 3)
    assert "feature_drift" in report["alerts"]
    assert "prediction_drift" in report["alerts"]
    assert "calibration" not in report["alerts"]
    assert "contact_lift" not in report["alerts"]
    assert report["unavailable"] == ["calibration", "contact_lift", "api_benchmark"]
    policy = MonitorConfig(min_evaluated=3, min_coverage=0.75)
    configured = settings.model_copy(update={"monitor": policy})
    evaluated = json.loads(monitor(configured, DAY, CUTOFF).read_text())
    assert evaluated["quality"]["status"] == "evaluated"
    assert "calibration" in evaluated["alerts"]
    assert "contact_lift" in evaluated["alerts"]


def test_no_mature_labels_or_matching_benchmark(tmp_path: Path, settings: Settings) -> None:
    benchmark(tmp_path, ds=str(DAY - ONE))
    feature_report(tmp_path, value=None)
    report = json.loads(monitor(settings, DAY, DAY + ONE).read_text())
    assert report["status"] == "incomplete"
    assert report["quality"]["status"] == "too_few_orders"
    assert report["quality"]["calibration_gap"] is None
    assert report["api_benchmark"]["status"] == "no_matching_run"
    assert report["feature_drift"]["unavailable"] == ["promised_days"]
    assert report["alerts"] == []


def test_constant_scores_undefined_lift_and_positive_gap(
    tmp_path: Path, settings: Settings
) -> None:
    publish(tmp_path, 1, [0.8, 0.8], contacted=False)
    publish(tmp_path, 0, [0.9, 0.8], contacted=False)
    report = json.loads(monitor(settings, DAY, CUTOFF).read_text())
    assert report["quality"]["calibration_gap"] == pytest.approx(0.35)
    assert report["alerts"] == ["calibration"]
    assert "prediction_drift" in report["unavailable"]
    assert "contact_lift" in report["unavailable"]


def test_monitor_cli(
    tmp_path: Path,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_settings", lambda *_: settings)
    args = ["monitor", "--ds", str(DAY)]
    assert cli.main([*args, "--strict"]) == 1
    assert "status=incomplete" in capsys.readouterr().out
    feature_report(tmp_path, value=0.25)
    benchmark(tmp_path)
    assert cli.main([*args, "--strict"]) == 0
    assert "status=ok" in capsys.readouterr().out
    benchmark(tmp_path, 2, passed=False)
    assert cli.main(args) == 0
    assert "alerts=api_benchmark" in capsys.readouterr().out
    assert cli.main([*args, "--strict"]) == 1
    assert cli.main([*args, "--cutoff", str(DAY + ONE)]) == 0
    assert "quality=too_few_orders" in capsys.readouterr().out
    assert len(list((tmp_path / "reports/monitor").rglob("report.json"))) == 2
    (tmp_path / "reports/load-test/broken.json").write_text("{")
    assert cli.main(args) == 1
    assert "Invalid local load-test" in capsys.readouterr().err
