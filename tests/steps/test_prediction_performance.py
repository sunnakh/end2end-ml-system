import json
from pathlib import Path

import polars as pl
import pytest

from late_delivery import cli
from late_delivery.config import Settings
from late_delivery.steps.prediction_performance import prediction_performance
from tests.conftest import make_settings
from tests.steps.batches import CUTOFF, DAY, ONE, history, publish


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(
        tmp_path,
        tmp_path,
        replay={"start": DAY - ONE, "end": CUTOFF},
        drift={"reference_start": DAY - ONE, "reference_end": DAY, "window_days": 2},
        training={"evaluation_cutoff": CUTOFF},
    )


def test_original_decisions_and_exclusive_cutoff(tmp_path: Path, settings: Settings) -> None:
    history(tmp_path)
    publish(tmp_path, 1, [], contacted=False)
    path = publish(
        tmp_path,
        0,
        [0.9, 0.1, 0.5, 0.4, 0.3, 0.2],
        contacted=pl.Series([True, False, False, False, False, False]),
    )
    (path.parent / "api-retry.parquet").write_bytes(b"ignore me")
    first = prediction_performance(settings, DAY, CUTOFF)
    before = first.read_bytes()
    assert b"private-" not in before
    report = json.loads(before)
    assert report["status"] == "partial"
    assert report["coverage"] == 0.5
    assert report["contacts_selected"] == 1
    assert report["excluded"] == {"quarantined": 1, "closed": 1, "not_yet_due": 1}
    assert report["late_without_delivery"] == 1
    assert report["lineage"]["model_run_id"] == "champ"
    assert [b["rows"] for b in report["batches"]] == [0, 6]
    assert report["metrics"] == pytest.approx(
        {
            "orders": 3,
            "late": 2,
            "contacts": 1,
            "caught": 1,
            "late_rate": 2 / 3,
            "recall_at_k": 0.5,
            "precision_at_k": 1,
            "pr_auc": 1,
            "roc_auc": 1,
            "brier": 0.09,
        }
    )
    assert report["delivered_only"]["orders"] == 2
    assert report["delivered_only"]["recall_at_k"] == 1
    second = prediction_performance(settings, DAY, CUTOFF + ONE)
    assert first != second
    later = json.loads(second.read_text())
    assert later["excluded"] == {"quarantined": 2, "closed": 1, "not_yet_due": 0}
    assert later["late_without_delivery"] == 0
    assert later["outcomes_sha256"] != report["outcomes_sha256"]
    assert first.read_bytes() == before
    assert prediction_performance(settings, DAY, CUTOFF).read_bytes() == before


def test_no_late_orders_distinguishes_zero_from_undefined(
    tmp_path: Path, settings: Settings
) -> None:
    history(tmp_path)
    publish(tmp_path, 1, [], contacted=False)
    publish(tmp_path, 0, [0.8], order_id=f"private-{DAY}-1", contacted=True)
    report = json.loads(prediction_performance(settings, DAY, CUTOFF).read_text())
    metrics = report["metrics"]
    assert metrics["precision_at_k"] == metrics["late_rate"] == 0
    assert metrics["recall_at_k"] is metrics["pr_auc"] is metrics["roc_auc"] is None
    assert metrics["brier"] == pytest.approx(0.64)


def test_exclusions_never_reallocate_contact_budget(tmp_path: Path, settings: Settings) -> None:
    history(tmp_path)
    publish(tmp_path, 1, [], contacted=False)
    publish(tmp_path, 0, [0.7, 0.2, 0.3, 0.9], contacted=pl.Series([False, False, False, True]))
    report = json.loads(prediction_performance(settings, DAY, CUTOFF).read_text())
    assert report["contacts_selected"] == 1
    assert report["metrics"]["contacts"] == 0
    assert report["metrics"]["recall_at_k"] == 0
    assert report["metrics"]["precision_at_k"] is None


@pytest.mark.parametrize("scores,status", [([], "empty_window"), ([0.8], "no_mature_labels")])
def test_undefined_metrics(
    tmp_path: Path, settings: Settings, scores: list[float], status: str
) -> None:
    history(tmp_path)
    publish(tmp_path, 1, [], contacted=False)
    publish(tmp_path, 0, scores, contacted=False)
    report = json.loads(prediction_performance(settings, DAY, DAY + ONE).read_text())
    assert report["status"] == status
    assert report["metrics"]["orders"] == 0
    assert report["metrics"]["pr_auc"] is None
    assert report["metrics"]["brier"] is None
    assert report["metrics"]["recall_at_k"] is None


@pytest.mark.parametrize("table", ["silver/orders_changelog", "quarantine/orders"])
def test_reject_gaps_without_replacing_report(
    tmp_path: Path, settings: Settings, table: str
) -> None:
    history(tmp_path)
    publish(tmp_path, 1, [], contacted=False)
    publish(tmp_path, 0, [0.8], contacted=True)
    path = prediction_performance(settings, DAY, CUTOFF)
    before = path.read_bytes()
    report = json.loads(before)
    assert report["status"] == "complete"
    assert report["metrics"]["roc_auc"] is None
    (tmp_path / table / f"ds={DAY + ONE}").rename(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="Incomplete outcome history"):
        prediction_performance(settings, DAY, CUTOFF)
    assert path.read_bytes() == before


def test_reject_unknown_handoff_and_null_contact(tmp_path: Path, settings: Settings) -> None:
    history(tmp_path)
    publish(tmp_path, 1, [0.7], contacted=True)
    publish(tmp_path, 0, [], contacted=False)
    with pytest.raises(ValueError, match="lifecycle"):
        prediction_performance(settings, DAY, CUTOFF)
    publish(tmp_path, 1, [0.7], contacted=pl.lit(None, dtype=pl.Boolean))
    with pytest.raises(ValueError, match="contact decisions"):
        prediction_performance(settings, DAY, CUTOFF)


def test_cli_as_of(
    tmp_path: Path,
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "load_settings", lambda *_: settings)
    args = ["prediction-performance", "--ds", str(DAY)]
    assert cli.main(args) == 1
    assert "Missing 2 batch" in capsys.readouterr().err
    history(tmp_path)
    publish(tmp_path, 1, [], contacted=False)
    publish(tmp_path, 0, [0.9, 0.1], contacted=pl.Series([True, False]))
    assert cli.main(args) == 0
    assert f"status=complete cutoff_exclusive={CUTOFF} evaluated=2/2" in capsys.readouterr().out
    assert cli.main([*args, "--cutoff", str(DAY + ONE)]) == 0
    assert "evaluated=0/2 not_yet_due=2" in capsys.readouterr().out
    for cutoff in (DAY, CUTOFF + 2 * ONE):
        assert cli.main([*args, "--cutoff", str(cutoff)]) == 1
