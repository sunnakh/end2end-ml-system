"""Validate a registered candidate and record operator decisions about the champion."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import fsspec

from late_delivery.modeling.gate import Champion, read_champion_state, write_champion
from late_delivery.modeling.models import load_model
from late_delivery.modeling.tracking import find_registered_run, training_run_dir


def _reason(reason: str) -> str:
    if not reason.strip():
        raise ValueError("a reason is required")
    return reason.strip()


def _model_paths(models_dir: Path, champion: Champion) -> tuple[Path, Path]:
    run_dir = training_run_dir(models_dir, champion.run_id)
    path, gate_path = (run_dir / name for name in ("model.pkl", "gate_model.pkl"))
    if (models_dir / champion.model_path, models_dir / champion.gate_model_path) != (
        path,
        gate_path,
    ):
        raise ValueError(f"run {champion.run_id!r} has unexpected model paths")
    return path, gate_path


def _load_model(path: Path) -> None:
    if not callable(getattr(load_model(path), "score", None)):
        raise ValueError(f"{path} does not contain a scoring model")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _registered_champion(
    models_dir: Path, run_id: str
) -> tuple[Champion, str, dict[str, Any], dict[str, Any]] | None:
    registered = find_registered_run(models_dir, run_id)
    if registered is None:
        return None
    client, tracked, version = registered
    tracked_id = tracked.info.run_id
    source = client.get_model_version_download_uri(version.name, version.version)
    if source != f"{tracked.info.artifact_uri}/candidate":
        raise ValueError(f"registered model version does not point to run {run_id!r}")
    with TemporaryDirectory(prefix="late-delivery-promote-") as temp:
        manifest = json.loads(
            Path(client.download_artifacts(tracked_id, "run.json", dst_path=temp)).read_text()
        )
        metrics = json.loads(
            Path(client.download_artifacts(tracked_id, "metrics.json", dst_path=temp)).read_text()
        )
        champion = Champion(**manifest["candidate"])
        gate = metrics["gate"]
        expected_tags = {
            "run_id": run_id,
            "git_commit": manifest["git_commit"],
            "gate_passed": str(gate["passed"]).lower(),
            **{f"snapshot.{role}": digest for role, digest in champion.snapshot_hashes.items()},
        }
        if (
            champion.run_id != run_id
            or manifest["run_id"] != run_id
            or manifest["snapshot_hashes"] != champion.snapshot_hashes
            or manifest.get("gate_passed", manifest.get("champion_written")) is not gate["passed"]
            or any(
                version.tags.get(key) != value or tracked.data.tags.get(key) != value
                for key, value in expected_tags.items()
            )
        ):
            raise ValueError(f"registered metadata does not match run {run_id!r}")
        artifacts = Path(client.download_artifacts(tracked_id, "candidate", dst_path=temp))
        for path in _model_paths(models_dir, champion):
            artifact = artifacts / path.name
            if _digest(path) != _digest(artifact):
                raise ValueError(f"{path} does not match the registered model artifact")
            _load_model(artifact)
    return champion, str(version.version), gate, manifest


def _check_snapshots(data_root: str, hashes: dict[str, str], recorded_meta: dict[str, Any]) -> None:
    if set(hashes) != {"decision", "evaluation"}:
        raise ValueError("decision and evaluation snapshots are required")
    for role, digest in hashes.items():
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError(f"invalid {role} snapshot ID")
        base = f"{data_root}/gold/training/snapshot={digest[:12]}"
        try:
            with fsspec.open(f"{base}/_meta.json", "rt", encoding="utf-8") as stream:
                meta = json.load(stream)
        except FileNotFoundError:
            missing = f"{role} snapshot {digest[:12]} is missing under {data_root}"
            raise ValueError(missing) from None
        if meta.get("content_hash") != digest:
            raise ValueError(f"{role} snapshot metadata does not match the registered run")
        checksum = recorded_meta.get(role, {}).get("parquet_sha256")
        with fsspec.open(f"{base}/part-0.parquet", "rb") as stream:
            if checksum and hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"{role} snapshot Parquet does not match the registered run")


def _check_manual_gate(gate: dict[str, Any]) -> None:
    checks = {check["name"]: check["passed"] for check in gate["checks"]}
    if (
        gate["passed"] is not False
        or len(checks) != len(gate["checks"])
        or {name for name, passed in checks.items() if passed is False} != {"beats champion"}
        or checks.get("beats rule") is not True
        or checks.get("calibration") is not True
        or any(
            passed is not True
            and name != "beats champion"
            and not (passed is None and name.startswith("slice "))
            for name, passed in checks.items()
        )
    ):
        raise ValueError("manual promotion requires 'beats champion' as the only failed gate check")


def promote_automatically(models_dir: Path, run_id: str) -> bool:
    registered = _registered_champion(models_dir, run_id)
    if registered is None:
        raise ValueError(f"run {run_id!r} has no completed registered model version")
    candidate, version, gate, manifest = registered
    if gate["passed"] is not True or "expected_champion_revision" not in manifest:
        # Older runs made their promotion decision before registration.
        return False
    return write_champion(
        models_dir,
        candidate,
        expected_revision=manifest["expected_champion_revision"],
        registry_version=version,
    )


def promote(models_dir: Path, data_root: str, run_id: str, reason: str) -> Champion:
    reason = _reason(reason)
    training_run_dir(models_dir, run_id)
    state = read_champion_state(models_dir)
    registered = _registered_champion(models_dir, run_id)
    if registered is None:
        raise ValueError(f"run {run_id!r} has no completed registered model version")
    candidate, version, gate, manifest = registered
    _check_manual_gate(gate)
    _check_snapshots(data_root, candidate.snapshot_hashes, manifest["snapshot_meta"])
    write_champion(
        models_dir, candidate, expected_revision=state.revision if state else None,
        promoted_by="manual", reason=reason, registry_version=version,
    )  # fmt: skip
    return candidate


def rollback(models_dir: Path, reason: str) -> Champion:
    reason = _reason(reason)
    state = read_champion_state(models_dir)
    if state is None or not state.promotions:
        raise ValueError("there is no previous champion in the promotion history")
    change = state.promotions[-1]
    previous = change.previous_champion
    if previous is None:
        raise ValueError("there is no previous champion in the promotion history")
    version = change.previous_registry_version
    registered = _registered_champion(models_dir, previous.run_id)
    if registered is not None:
        recorded, restored_version, _, _ = registered
        if (recorded.snapshot_hashes != previous.snapshot_hashes or
                (version is not None and version != restored_version)):  # fmt: skip
            raise ValueError("the previous champion does not match its registered version")
        version = restored_version
    elif version is not None:
        raise ValueError("the previous champion's registered version is unavailable")
    else:  # The previous champion can predate MLflow.
        for path in _model_paths(models_dir, previous):
            _load_model(path)
    write_champion(
        models_dir, previous, expected_revision=state.revision,
        promoted_by="rollback", reason=reason, registry_version=version,
    )  # fmt: skip
    return previous
