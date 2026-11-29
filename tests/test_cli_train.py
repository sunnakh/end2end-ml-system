import hashlib
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from late_delivery import cli
from late_delivery.config import Settings, load_settings
from late_delivery.modeling.gate import Champion, write_champion
from late_delivery.modeling.models import load_model
from late_delivery.platform.storage import PartitionInfo
from tests.modeling.conftest import synthetic_snapshot


def test_train_wires_snapshots_experiment_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    built: list[date] = []

    def fake_build(settings: Any, cutoff: date) -> PartitionInfo:
        built.append(cutoff)
        path = tmp_path / f"snap-{cutoff}"
        path.mkdir(exist_ok=True)
        pl.DataFrame({"order_id": ["a"]}).write_parquet(path / "part-0.parquet")
        (path / "_meta.json").write_text('{"excluded_not_yet_due": 7}')
        return PartitionInfo(path=str(path), rows=1, content_hash=f"h{cutoff}")

    seen: dict[str, Any] = {}

    def fake_run(cfg: Any, load: Any, models_dir: Path, *, run_id: str, git_commit: str,
                 grid: Any = None) -> Any:  # fmt: skip
        snap = load(date(2018, 6, 1))
        seen.update(models_dir=models_dir, run_id=run_id, commit=git_commit, snap=snap)
        return SimpleNamespace(gate=SimpleNamespace(passed=False), chosen={"model": "m"})

    def fake_report(result: Any, cfg: Any, out_dir: Path) -> None:
        seen["out_dir"] = out_dir

    monkeypatch.setattr(cli, "build_training_set", fake_build)
    monkeypatch.setattr(cli, "run_experiment", fake_run)
    monkeypatch.setattr(cli, "write_report", fake_report)
    version = SimpleNamespace(name="late-delivery", version="1", tags={"gate_passed": "false"})
    monkeypatch.setattr(cli, "register_candidate", lambda *_: version)
    code = cli.main(["train", "--run-id", "r9", "--models-dir", str(tmp_path / "models")])

    assert code == 0
    assert built == [date(2018, 6, 1)]
    assert seen["snap"].content_hash == "h2018-06-01"
    assert seen["snap"].frame["order_id"].to_list() == ["a"]
    assert seen["snap"].meta == {"excluded_not_yet_due": 7}
    assert seen["run_id"] == "r9"
    assert seen["models_dir"] == tmp_path / "models"
    assert seen["out_dir"] == tmp_path / "models" / "runs" / "r9"
    out = capsys.readouterr().out
    assert "BLOCKED" in out and str(tmp_path / "models" / "runs" / "r9" / "report.md") in out


def test_default_run_id_has_time_and_commit() -> None:
    run_id = cli.default_run_id("abc1234")
    assert run_id.endswith("-abc1234") and run_id[:8].isdigit()


def _refused(capsys: pytest.CaptureFixture[str], argv: list[str], message: str) -> None:
    capsys.readouterr()  # drop earlier training logs
    assert cli.main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: ") and message in err and "Traceback" not in err


@pytest.fixture
def training_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[pl.DataFrame, Settings]:
    monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
    frame = synthetic_snapshot(9000, seed=11)
    settings = load_settings("local")
    settings = settings.model_copy(
        update={
            "paths": settings.paths.model_copy(update={"data_root": str(tmp_path / "lake")}),
            "training": settings.training.model_copy(
                update={"window_months": [9], "bootstrap_resamples": 10}
            ),
        }
    )

    def build(_settings: Any, cutoff: date) -> PartitionInfo:
        part = frame.filter(pl.col("handoff_date") < cutoff).drop("handoff_date")
        digest = hashlib.sha256(str(cutoff).encode()).hexdigest()
        path = Path(settings.paths.data_root) / "gold/training" / f"snapshot={digest[:12]}"
        path.mkdir(parents=True, exist_ok=True)
        parquet = path / "part-0.parquet"
        part.write_parquet(parquet)
        meta = {
            "content_hash": digest,
            "parquet_sha256": hashlib.sha256(parquet.read_bytes()).hexdigest(),
        }
        (path / "_meta.json").write_text(json.dumps(meta))
        return PartitionInfo(path=str(path), rows=part.height, content_hash=digest)

    monkeypatch.setattr(cli, "build_training_set", build)
    monkeypatch.setattr(cli, "load_settings", lambda *_: settings)
    return frame, settings


@pytest.mark.parametrize("failure", ["report", "registry"])
def test_passing_run_keeps_champion_unchanged_on_release_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    training_data: tuple[pl.DataFrame, Settings],
    failure: str,
) -> None:
    from mlflow import MlflowClient

    _, settings = training_data

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError(f"{failure} unavailable")

    with monkeypatch.context() as patch:
        if failure == "report":
            patch.setattr(cli, "write_report", fail)
        else:
            patch.setattr(MlflowClient, "create_model_version", fail)
        with pytest.raises(OSError, match=f"{failure} unavailable"):
            cli.train(settings, "passing", tmp_path)

    champion = tmp_path / "champion.json"
    assert not champion.exists()
    folder = tmp_path / "runs" / "passing"
    if failure == "report":
        assert not (folder / "run.json").exists()
    else:
        assert json.loads((folder / "metrics.json").read_text())["gate"]["passed"] is True
        retry = ["register", "--run-id", "passing", "--models-dir", str(tmp_path)]
        assert cli.main(retry) == 0
        released = json.loads(champion.read_text())
        assert released["run_id"] == "passing"
        (entry,) = released["promotions"]
        assert entry["promoted_by"] == "automatic" and entry["registry_version"] == "1"
        assert cli.main(retry) == 0
        assert json.loads(champion.read_text()) == released


def test_registration_keeps_a_champion_changed_since_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training_data: tuple[pl.DataFrame, Settings]
) -> None:
    from mlflow import MlflowClient

    _, settings = training_data
    create_version = MlflowClient.create_model_version
    champion = tmp_path / "champion.json"
    concurrent_record = b""

    def register_after_champion_changes(*args: Any, **kwargs: Any) -> Any:
        nonlocal concurrent_record
        run = json.loads((tmp_path / "runs/passing/run.json").read_text())
        candidate = Champion(**run["candidate"])
        write_champion(tmp_path, replace(candidate, run_id="concurrent"))
        concurrent_record = champion.read_bytes()
        return create_version(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(MlflowClient, "create_model_version", register_after_champion_changes)
        with pytest.raises(ValueError, match="champion changed"):
            cli.train(settings, "passing", tmp_path)

    retry = ["register", "--run-id", "passing", "--models-dir", str(tmp_path)]
    with pytest.raises(ValueError, match="champion changed"):
        cli.main(retry)
    assert champion.read_bytes() == concurrent_record
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    (version,) = client.search_model_versions("name = 'late-delivery'")
    assert version.status == "READY" and version.tags["run_id"] == "passing"


def test_training_artifacts_and_registration_match_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    training_data: tuple[pl.DataFrame, Settings],
) -> None:
    from mlflow import MlflowClient

    frame, settings = training_data
    champion = tmp_path / "champion.json"
    champion_record = b""
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    register_args = ["register", "--run-id", "repeat", "--models-dir", str(tmp_path)]
    create_version = MlflowClient.create_model_version

    def fail_registry(*args: Any, **kwargs: Any) -> None:
        raise OSError("registry unavailable")

    def lose_registry_response(*args: Any, **kwargs: Any) -> None:
        create_version(*args, **kwargs)
        raise OSError("lost registry response")

    for run_id in ("first", "repeat"):
        if run_id == "repeat":
            with monkeypatch.context() as patch:
                patch.setattr(MlflowClient, "create_model_version", fail_registry)
                with pytest.raises(OSError, match="registry unavailable"):
                    cli.train(settings, run_id, tmp_path)
            experiment = client.get_experiment_by_name("late-delivery")
            (failed,) = client.search_runs([experiment.experiment_id], "tags.run_id = 'repeat'")
            assert failed.info.status == "FAILED"
            with monkeypatch.context() as patch:
                patch.setattr(MlflowClient, "create_model_version", lose_registry_response)
                with pytest.raises(OSError, match="lost registry response"):
                    cli.main(register_args)
            assert cli.main(register_args) == 0
            assert cli.main(register_args) == 0
            assert client.get_run(failed.info.run_id).info.status == "FINISHED"
        else:
            assert cli.train(settings, run_id, tmp_path)
        folder = tmp_path / "runs" / run_id
        metrics = json.loads((folder / "metrics.json").read_text())
        run = json.loads((folder / "run.json").read_text())
        candidate = run["candidate"]
        assert candidate["run_id"] == run_id
        assert candidate["snapshot_hashes"] == run["snapshot_hashes"]
        assert date.fromisoformat(candidate["gate_train_end"]) < settings.training.valid_start
        assert run["gate_passed"] is metrics["gate"]["passed"]
        refit_path = tmp_path / candidate["model_path"]
        gate_path = tmp_path / candidate["gate_model_path"]
        assert refit_path.parent == gate_path.parent == folder
        assert refit_path.read_bytes() != gate_path.read_bytes()
        for path in (refit_path, gate_path):
            assert len(load_model(path).score(frame.head(3))) == 3
        if run_id == "first":
            champion_record = champion.read_bytes()
            record = json.loads(champion_record)
            (change,) = record.pop("promotions")
            assert change["promoted_by"] == "automatic" and change["run_id"] == run_id
            assert change["registry_version"] == "1"
            assert candidate == record
        else:
            assert not metrics["gate"]["passed"]
            assert champion.read_bytes() == champion_record
        events = [
            json.loads(line) for line in (folder / "train.log.jsonl").read_text().splitlines()
        ]
        assert all(e["run_id"] == run_id and e["component"] == "training" for e in events)
        assert [e["event"] for e in events][-2:] == ["report_written", "run_finished"]
        snapshots = [e for e in events if e["event"] == "snapshot_loaded"]
        assert len(snapshots) == 4
        assert all(
            e["content_hash"] == hashlib.sha256(e["cutoff"].encode()).hexdigest() and e["rows"] > 0
            for e in snapshots
        )
        candidates = [e for e in events if e["event"] == "candidate_scored"]

        def scores(rows: list[dict]) -> list[tuple]:
            return sorted(
                (r["model"], r["window_months"], r["recall_at_k"], r["pr_auc"]) for r in rows
            )

        assert scores(candidates) == scores(metrics["candidates"])
        for event, field in [("gate_checked", "gate"), ("calendar_check", "calendar_gate")]:
            (check,) = [e for e in events if e["event"] == event]
            assert {k: check[k] for k in ("passed", "checks")} == metrics[field]

        (version,) = client.search_model_versions(
            f"name = 'late-delivery' and tags.run_id = '{run_id}'"
        )
        tracked = client.get_run(version.run_id)
        assert tracked.info.status == "FINISHED"
        assert tracked.data.tags["run_id"] == run_id
        assert tracked.data.tags["git_commit"] == run["git_commit"]
        assert tracked.data.tags["snapshot.decision"] == run["snapshot_hashes"]["decision"]
        assert version.tags["gate_passed"] == str(metrics["gate"]["passed"]).lower()
        assert tracked.data.params["seed"] == str(settings.training.seed)
        assert (
            tracked.data.metrics["validation.recall_at_k"]
            == candidate["valid_metrics"]["recall_at_k"]
        )
        assert client.get_model_version_download_uri(version.name, version.version).endswith(
            "/candidate"
        )
        for name in (
            "run.json",
            "metrics.json",
            "report.md",
            "train.log.jsonl",
            "pr_curve.png",
            "reliability.png",
        ):
            assert (
                Path(client.download_artifacts(version.run_id, name)).read_bytes()
                == (folder / name).read_bytes()
            )
        for name in ("model.pkl", "gate_model.pkl"):
            artifact = Path(client.download_artifacts(version.run_id, f"candidate/{name}"))
            assert artifact.read_bytes() == (folder / name).read_bytes()
            assert len(load_model(artifact).score(frame.head(3))) == 3

    with pytest.raises(FileExistsError, match="already exists"):
        cli.train(settings, "first", tmp_path)
    assert champion.read_bytes() == champion_record
    assert client.get_registered_model("late-delivery").aliases == {}

    promote = ["promote", "repeat", "--models-dir", str(tmp_path), "--reason"]
    _refused(capsys, [*promote, "  "], "reason")
    _refused(capsys, ["promote", "absent", "--reason", "test", "--models-dir", str(tmp_path)],
             "registered")  # fmt: skip

    invalid_metrics = json.loads((folder / "metrics.json").read_text())
    next(c for c in invalid_metrics["gate"]["checks"] if c["name"] == "calibration")["passed"] = (
        False
    )
    rejected_metrics = tmp_path / "metrics.json"
    rejected_metrics.write_text(json.dumps(invalid_metrics))
    client.log_artifact(version.run_id, str(rejected_metrics))
    _refused(capsys, [*promote, "test"], "beats champion")
    client.log_artifact(version.run_id, str(folder / "metrics.json"))

    model_bytes = refit_path.read_bytes()
    refit_path.unlink()
    _refused(capsys, [*promote, "test"], "model.pkl")
    refit_path.write_bytes(model_bytes)
    digest = run["snapshot_hashes"]["decision"]
    parquet = (
        Path(settings.paths.data_root) / "gold/training" / f"snapshot={digest[:12]}/part-0.parquet"
    )
    parquet_bytes = parquet.read_bytes()
    parquet.write_bytes(b"bad parquet")
    _refused(capsys, [*promote, "test"], "snapshot")
    parquet.write_bytes(parquet_bytes)
    hidden = parquet.parent.with_name("hidden")
    parquet.parent.rename(hidden)
    _refused(capsys, [*promote, "test"], f"decision snapshot {digest[:12]} is missing")
    hidden.rename(parquet.parent)
    assert champion.read_bytes() == champion_record

    assert cli.main([*promote, "Review the post-hoc August evidence"]) == 0
    promoted = json.loads(champion.read_text())
    assert promoted["run_id"] == "repeat"
    manual = promoted["promotions"][-1]
    assert manual["promoted_by"] == "manual" and manual["registry_version"] == str(version.version)
    assert manual["reason"] == "Review the post-hoc August evidence"
    assert manual["previous_champion"]["run_id"] == "first"
    assert manual["previous_registry_version"] == "1"
    assert manual["timestamp"]
    assert cli.main(["register", "--run-id", "first", "--models-dir", str(tmp_path)]) == 0
    assert json.loads(champion.read_text()) == promoted

    rollback = ["rollback", "--reason", "Restore previous", "--models-dir", str(tmp_path)]
    previous_model = tmp_path / record["model_path"]
    previous_bytes = previous_model.read_bytes()
    previous_model.unlink()
    _refused(capsys, rollback, "model.pkl")
    assert json.loads(champion.read_text()) == promoted
    previous_model.write_bytes(previous_bytes)
    assert cli.main(rollback) == 0
    restored = json.loads(champion.read_text())
    history = restored.pop("promotions")
    assert restored == record
    assert [entry["promoted_by"] for entry in history] == ["automatic", "manual", "rollback"]
    assert history[-1]["previous_champion"]["run_id"] == "repeat"
    assert history[-1]["registry_version"] == "1"


@pytest.mark.parametrize("run_id", ["", "..", "../other", "a/b"])
def test_training_run_id_must_be_a_directory_name(
    tmp_path: Path, run_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_snapshot(*args: Any) -> None:
        pytest.fail("Invalid run ID reached snapshot building")

    monkeypatch.setattr(cli, "build_training_set", unexpected_snapshot)
    with pytest.raises(ValueError, match="run ID"):
        cli.train(load_settings("local"), run_id, tmp_path)
    assert not list(tmp_path.iterdir())


def test_failed_training_leaves_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    token = "private-training-salt"
    settings = load_settings("local")
    monkeypatch.setenv(settings.pii.salt_env, token)

    def malformed(*args: Any) -> None:
        raise pl.exceptions.ComputeError(f"bad row: customer-123, {token}")

    monkeypatch.setattr(cli, "build_training_set", malformed)
    with pytest.raises(pl.exceptions.ComputeError):
        cli.train(settings, "broken", tmp_path)
    folder = tmp_path / "runs" / "broken"
    assert not (folder / "run.json").exists()
    contents = (folder / "train.log.jsonl").read_text()
    assert token not in contents and "customer-123" not in contents
    events = [json.loads(line) for line in contents.splitlines()]
    assert [e["event"] for e in events] == ["run_started", "run_failed"]
    assert events[-1]["error_type"] == "ComputeError" and "in malformed" in events[-1]["traceback"]
    with pytest.raises(FileExistsError, match="already exists"):
        cli.train(settings, "broken", tmp_path)
    assert (folder / "train.log.jsonl").read_text() == contents
    with pytest.raises(FileNotFoundError, match="run.json"):
        cli.main(["register", "--run-id", "broken", "--models-dir", str(tmp_path)])
    assert not (tmp_path / "mlflow.db").exists()
