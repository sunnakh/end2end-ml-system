"""Publish completed training runs to the local MLflow tracking store and registry."""

from __future__ import annotations

import hashlib
import json
import math
import os
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

from filelock import FileLock

if TYPE_CHECKING:
    from mlflow import MlflowClient
    from mlflow.entities import Run
    from mlflow.entities.model_registry import ModelVersion


MODEL_NAME = "late-delivery"
_REPORT_FILES = (
    "run.json",
    "metrics.json",
    "train.log.jsonl",
    "report.md",
    "pr_curve.png",
    "reliability.png",
)
_MODEL_FILES = {"model_path": "model.pkl", "gate_model_path": "gate_model.pkl"}


def training_run_dir(models_dir: Path, run_id: str) -> Path:
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError("training run ID must be a single directory name")
    return models_dir / "runs" / run_id


def _client(models_dir: Path) -> MlflowClient:
    # Pipeline and Airflow commands do not need to load MLflow.
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    from mlflow import MlflowClient

    uri = f"sqlite:///{models_dir.resolve() / 'mlflow.db'}"
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def _tracked_run(client: MlflowClient, experiment_id: str, run_key: str) -> Run | None:
    runs = client.search_runs([experiment_id], f"tags.run_key = '{run_key}'", max_results=2)
    if len(runs) > 1:
        raise ValueError("multiple MLflow runs match this project run")
    return runs[0] if runs else None


def _model_version(client: MlflowClient, tracked_id: str) -> ModelVersion | None:
    versions = client.search_model_versions(
        f"name = '{MODEL_NAME}' and run_id = '{tracked_id}'", max_results=2
    )
    if len(versions) > 1:
        raise ValueError("multiple MLflow model versions match this project run")
    return versions[0] if versions else None


def find_registered_run(
    models_dir: Path, run_id: str
) -> tuple[MlflowClient, Run, ModelVersion] | None:
    """Find a completed version by the project run ID without creating a registry."""
    if not (models_dir / "mlflow.db").is_file():
        return None
    client = _client(models_dir)
    experiment = client.get_experiment_by_name(MODEL_NAME)
    if experiment is None:
        return None
    tracked = _tracked_run(
        client, experiment.experiment_id, hashlib.sha256(run_id.encode()).hexdigest()
    )
    if tracked is None or tracked.info.status != "FINISHED":
        return None
    version = _model_version(client, tracked.info.run_id)
    if version is None or version.status != "READY":
        return None
    return client, tracked, version


def register_candidate(models_dir: Path, run_id: str) -> ModelVersion:
    """Register the selected fits and evaluation together; retry the same MLflow run on failure."""
    models_dir = models_dir.resolve()
    run_dir = training_run_dir(models_dir, run_id)
    manifest = json.loads((run_dir / "run.json").read_text())
    candidate = manifest.get("candidate")
    if candidate is None:
        raise ValueError(f"run {run_id!r} predates candidate packaging; train with a new run ID")
    if (
        manifest["run_id"] != run_id
        or candidate["run_id"] != run_id
        or candidate["snapshot_hashes"] != manifest["snapshot_hashes"]
    ):
        raise ValueError(f"run {run_id!r} has inconsistent candidate metadata")
    for key, name in _MODEL_FILES.items():
        if candidate[key] != str((run_dir / name).relative_to(models_dir)):
            raise ValueError(f"run {run_id!r} has an unexpected {key}")
    for name in (*_REPORT_FILES, *_MODEL_FILES.values()):
        if not (run_dir / name).is_file():
            raise FileNotFoundError(run_dir / name)
    log_lines = (run_dir / "train.log.jsonl").read_text().splitlines()
    if not log_lines or json.loads(log_lines[-1]).get("event") != "run_finished":
        raise ValueError(f"run {run_id!r} is incomplete")

    metrics = json.loads((run_dir / "metrics.json").read_text())
    chosen = metrics["chosen"]
    gate_passed = metrics["gate"]["passed"]
    if not isinstance(gate_passed, bool) or gate_passed is not manifest.get(
        "gate_passed", manifest.get("champion_written")
    ):
        raise ValueError(f"run {run_id!r} has inconsistent gate metadata")
    tags = {
        "run_id": run_id,
        "git_commit": manifest["git_commit"],
        "gate_passed": str(gate_passed).lower(),
        **{f"snapshot.{k}": v for k, v in manifest["snapshot_hashes"].items()},
    }
    params = {
        "model": chosen["kind"],
        "window_months": chosen["window_months"],
        "seed": manifest["config"]["seed"],
        **{f"model.{k}": v for k, v in chosen["params"].items()},
    }
    # MLflow search filters take expressions. Match a hex key for arbitrary local run IDs.
    run_key = hashlib.sha256(run_id.encode()).hexdigest()

    # One machine owns the SQLite store. A lock covers find-or-create for the run and version.
    # https://mlflow.org/docs/latest/ml/model-registry/workflow/#using-the-mlflow-client
    with FileLock(models_dir / ".mlflow-register.lock"):
        client = _client(models_dir)
        from mlflow.entities import Metric, Param
        from mlflow.exceptions import MlflowException

        experiment = client.get_experiment_by_name(MODEL_NAME)
        experiment_id = (
            experiment.experiment_id
            if experiment
            else client.create_experiment(
                MODEL_NAME, artifact_location=(models_dir / "mlflow-artifacts").as_uri()
            )
        )
        tracked = _tracked_run(client, experiment_id, run_key)
        if tracked is None:
            tracked = client.create_run(
                experiment_id, tags={**tags, "run_key": run_key}, run_name=run_id
            )
        tracked_id = tracked.info.run_id
        version = _model_version(client, tracked_id)
        if version and tracked.info.status == "FINISHED" and version.status == "READY":
            return version

        try:
            if version is None:
                client.log_batch(
                    tracked_id,
                    metrics=[
                        Metric(f"validation.{k}", value, tracked.info.start_time, 0)
                        for k, value in candidate["valid_metrics"].items()
                        if value is not None and math.isfinite(value)
                    ],
                    params=[Param(k, str(v)) for k, v in params.items()],
                    synchronous=True,
                )
                for name in _REPORT_FILES:
                    client.log_artifact(tracked_id, str(run_dir / name))
                for name in _MODEL_FILES.values():
                    client.log_artifact(tracked_id, str(run_dir / name), artifact_path="candidate")
                try:
                    client.create_registered_model(MODEL_NAME)
                except MlflowException as exc:
                    if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                        raise
                version = client.create_model_version(
                    MODEL_NAME,
                    f"{tracked.info.artifact_uri}/candidate",
                    run_id=tracked_id,
                    tags=tags,
                )
            if version.status != "READY":
                raise ValueError(f"MLflow model version {version.version} is {version.status}")
            client.set_terminated(tracked_id, status="FINISHED")
        except Exception:
            with suppress(Exception):
                client.set_terminated(tracked_id, status="FAILED")
            raise
        return version
