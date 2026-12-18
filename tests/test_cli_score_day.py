import hashlib
import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from late_delivery import cli
from late_delivery.config import load_settings
from late_delivery.modeling.gate import Champion, write_champion
from late_delivery.modeling.models import LogRegModel, save_model
from late_delivery.platform.storage import write_partition
from late_delivery.steps import scoring

DAY = date(2018, 8, 20)


def _scoring_manifests(root: Path) -> list[dict]:
    return [
        json.loads(path.read_text()) for path in (root / "manifests" / "scoring").glob("*.json")
    ]


@pytest.fixture
def batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, list[str]]:
    root, models_dir = tmp_path / "lake", tmp_path / "models"
    settings = load_settings("local")
    settings = settings.model_copy(
        update={"paths": settings.paths.model_copy(update={"data_root": str(root)})}
    )
    monkeypatch.setattr(cli, "load_settings", lambda *_: settings)

    model = LogRegModel(l2=0.01, features=["remaining_days"])
    model.fit(pl.DataFrame({"remaining_days": [1, 2, 10, 11], "late": [1, 1, 0, 0]}))
    run = models_dir / "runs" / "model-a"
    save_model(model, run / "model.pkl")
    snapshot_hashes = {"decision": "a" * 64, "evaluation": "b" * 64}
    (run / "run.json").write_text(json.dumps({
        "run_id": "model-a", "git_commit": "abc1234", "snapshot_hashes": snapshot_hashes,
        "fits": [{"purpose": "refit", "snapshot_cutoff": "2018-06-01"}],
    }))  # fmt: skip
    write_champion(models_dir, Champion(
        "model-a", "runs/model-a/model.pkl", "runs/model-a/gate_model.pkl",
        snapshot_hashes, {}, "2018-03-31", ["remaining_days"],
    ))  # fmt: skip
    args = ["score-day", "--ds", DAY.isoformat(), "--models-dir", str(models_dir)]
    return root, run, args


def test_score_day_writes_ranked_traceable_orders_and_replaces_on_retry(
    batch: tuple[Path, Path, list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    root, _, args = batch
    features = pl.DataFrame({"order_id": ["b", "c", "a"], "remaining_days": [1, 11, 1]})
    write_partition(features, str(root), "gold", "scoring", DAY, ["order_id"])
    output = root / "predictions" / f"ds={DAY}" / "part-0.parquet"

    assert cli.main(args) == 0
    checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    assert capsys.readouterr().out == f"{output.parent} rows=3 parquet_sha256={checksum}\n"
    (first,) = _scoring_manifests(root)
    assert first["ds"] == DAY.isoformat()
    assert first["status"] == "succeeded"
    assert first["model_run_id"] == "model-a"
    assert first["duration_seconds"] >= 0
    assert first["output"] == {
        "path": str(output),
        "rows": 3,
        "parquet_sha256": checksum,
    }
    events = [json.loads(line) for line in Path(first["log_path"]).read_text().splitlines()]
    assert events[0]["event"] == "run_started"
    assert events[-1]["event"] == "run_finished"
    assert all(event["run_id"] == first["run_id"] for event in events)
    rows = pl.read_parquet(output).sort("rank")
    assert rows["order_id"].to_list() == ["a", "b", "c"]
    assert rows["rank"].to_list() == [1, 2, 3]
    assert rows["contacted"].to_list() == [True, False, False]
    assert rows["score"][0] == rows["score"][1] > rows["score"][2]
    assert rows["model_run_id"].to_list() == ["model-a"] * 3
    assert rows["model_commit"].to_list() == ["abc1234"] * 3
    assert rows["snapshot_hash"].to_list() == ["a" * 64] * 3
    assert rows["ds"].to_list() == [DAY] * 3
    assert rows["source"].to_list() == ["batch"] * 3
    assert rows["fallback_used"].to_list() == [False] * 3
    assert rows["request_id"].null_count() == 3
    assert rows["served_at"].dtype == pl.Datetime(time_zone="UTC")

    write_partition(features.head(1), str(root), "gold", "scoring", DAY, ["order_id"])
    assert cli.main(args) == 0
    replacement_checksum = hashlib.sha256(output.read_bytes()).hexdigest()
    assert replacement_checksum != checksum
    assert capsys.readouterr().out == (
        f"{output.parent} rows=1 parquet_sha256={replacement_checksum}\n"
    )
    assert pl.read_parquet(output)["order_id"].to_list() == ["b"]
    attempts = _scoring_manifests(root)
    assert len(attempts) == 2 and first in attempts
    (replacement,) = (attempt for attempt in attempts if attempt["run_id"] != first["run_id"])
    assert replacement["status"] == "succeeded"
    assert replacement["output"] == {
        "path": str(output),
        "rows": 1,
        "parquet_sha256": replacement_checksum,
    }


def test_score_day_writes_typed_output_for_empty_day(
    batch: tuple[Path, Path, list[str]],
) -> None:
    root, _, args = batch
    empty = pl.DataFrame(schema={"order_id": pl.String, "remaining_days": pl.Int64})
    write_partition(empty, str(root), "gold", "scoring", DAY, ["order_id"])

    assert cli.main(args) == 0
    rows = pl.read_parquet(root / "predictions" / f"ds={DAY}" / "part-0.parquet")
    assert rows.is_empty()
    assert rows.schema["score"] == pl.Float64
    assert rows.schema["contacted"] == pl.Boolean
    assert rows.schema["model_run_id"] == pl.String


def test_score_day_refuses_dates_before_refit_cutoff(
    batch: tuple[Path, Path, list[str]], capsys: pytest.CaptureFixture[str]
) -> None:
    root, _, args = batch
    early = date(2018, 5, 31)
    features = pl.DataFrame({"order_id": ["a"], "remaining_days": [1]})
    write_partition(features, str(root), "gold", "scoring", early, ["order_id"])
    args[2] = early.isoformat()

    assert cli.main(args) == 1
    assert "refit snapshot cutoff 2018-06-01" in capsys.readouterr().err
    assert not (root / "predictions").exists()


@pytest.mark.parametrize("failure", ["lineage", "features", "artifact"])
def test_failed_score_day_keeps_previous_predictions(
    batch: tuple[Path, Path, list[str]],
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    root, run, args = batch
    features = pl.DataFrame({"order_id": ["a"], "remaining_days": [1]})
    write_partition(features, str(root), "gold", "scoring", DAY, ["order_id"])
    assert cli.main(args) == 0
    output = root / "predictions" / f"ds={DAY}" / "part-0.parquet"
    previous = output.read_bytes()

    if failure == "lineage":
        manifest = json.loads((run / "run.json").read_text())
        manifest["run_id"] = "different-run"
        (run / "run.json").write_text(json.dumps(manifest))
    elif failure == "features":
        write_partition(
            features.drop("remaining_days"),
            str(root),
            "gold",
            "scoring",
            DAY,
            ["order_id"],
        )
    else:
        (run / "model.pkl").unlink()

    assert cli.main(args) == 1
    assert "error:" in capsys.readouterr().err
    assert output.read_bytes() == previous
    prior, failed = sorted(_scoring_manifests(root), key=lambda record: record["started_at"])
    assert prior["status"] == "succeeded"
    assert failed["status"] == "failed"
    assert failed["output"] is None
    assert failed["model_run_id"] == "model-a"
    assert failed["run_id"] != prior["run_id"]
    events = [json.loads(line) for line in Path(failed["log_path"]).read_text().splitlines()]
    assert events[-1]["event"] == "run_failed"
    assert events[-1]["error_type"] == failed["error_type"]

    if failure == "features":
        write_partition(features, str(root), "gold", "scoring", DAY, ["order_id"])
        assert cli.main(args) == 0
        attempts = _scoring_manifests(root)
        assert len(attempts) == 3 and prior in attempts and failed in attempts
        (retry,) = (attempt for attempt in attempts if attempt not in (prior, failed))
        assert retry["status"] == "succeeded"
        assert retry["output"]["parquet_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()


def test_score_day_reports_manifest_failure_after_publication(
    batch: tuple[Path, Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, _, args = batch
    features = pl.DataFrame({"order_id": ["a"], "remaining_days": [1]})
    write_partition(features, str(root), "gold", "scoring", DAY, ["order_id"])
    write_manifest = scoring.write_local_json

    def unavailable(path: Path, record: dict[str, object]) -> None:
        if record["status"] == "succeeded":
            raise OSError("manifest storage unavailable")
        write_manifest(path, record)

    monkeypatch.setattr(scoring, "write_local_json", unavailable)

    assert cli.main(args) == 1
    assert "predictions were published. Could not finalize" in capsys.readouterr().err
    (manifest,) = _scoring_manifests(root)
    assert manifest["status"] == "running"
    events = [json.loads(line) for line in Path(manifest["log_path"]).read_text().splitlines()]
    assert [event["event"] for event in events[-2:]] == [
        "predictions_published",
        "run_failed",
    ]
    output = events[-2]["output"]
    assert output["parquet_sha256"] == hashlib.sha256(Path(output["path"]).read_bytes()).hexdigest()


def test_prediction_drift_fills_only_missing_days(
    batch: tuple[Path, Path, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, run, args = batch
    settings = cli.load_settings("local")
    configured = settings.model_copy(
        update={
            "drift": settings.drift.model_copy(update={"window_days": 1, "min_rows": 2}),
            "training": settings.training.model_copy(update={"models_dir": str(run.parents[1])}),
        }
    )
    monkeypatch.setattr(cli, "load_settings", lambda *_: configured)
    for ds in (date(2018, 8, 19), DAY):
        frame = pl.DataFrame({"order_id": [f"{ds}-1", f"{ds}-2"], "remaining_days": [1, 10]})
        write_partition(frame, str(root), "gold", "scoring", ds, ["order_id"])
    assert cli.main(args) == 0
    current = root / "predictions" / f"ds={DAY}" / "part-0.parquet"
    before = current.read_bytes()
    command = ["prediction-drift", "--ds", DAY.isoformat()]
    assert cli.main(command) == 1
    assert "--score-missing" in capsys.readouterr().err
    assert len(_scoring_manifests(root)) == 1
    assert cli.main([*command, "--score-missing"]) == 0
    assert "status=stable psi=0.0 reference_rows=2 window_rows=2" in capsys.readouterr().out
    assert cli.main([*command, "--score-missing"]) == 0
    assert current.read_bytes() == before
    assert len(_scoring_manifests(root)) == 2
    assert (root / "reports" / "prediction-drift" / f"ds={DAY}" / "report.json").exists()
