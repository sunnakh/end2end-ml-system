"""The refitted champion and its replay constraints, shared by batch and online scoring."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from late_delivery.modeling.gate import Champion
from late_delivery.modeling.models import Model, load_model
from late_delivery.modeling.tracking import training_run_dir


def _lineage(run_dir: Path, champion: Champion) -> tuple[str, str, date]:
    path = run_dir / "run.json"
    try:
        manifest = json.loads(path.read_text())
        commit = manifest["git_commit"]
        snapshot = manifest["snapshot_hashes"]["decision"]
        refit = next(fit for fit in manifest["fits"] if fit["purpose"] == "refit")
        cutoff = date.fromisoformat(refit["snapshot_cutoff"])
        if (
            manifest["run_id"] != champion.run_id
            or manifest["snapshot_hashes"] != champion.snapshot_hashes
            or not isinstance(commit, str)
            or not commit.strip()
            or not isinstance(snapshot, str)
            or not snapshot.strip()
        ):
            raise ValueError("metadata does not match the active champion")
    except (KeyError, StopIteration, TypeError, ValueError) as exc:
        raise ValueError(f"invalid model lineage in {path}") from exc
    return commit, snapshot, cutoff


@dataclass(frozen=True)
class Scorer:
    champion: Champion
    model: Model
    commit: str
    snapshot: str
    cutoff: date

    def check_date(self, ds: date) -> None:
        if ds < self.cutoff:
            raise ValueError(
                f"cannot score {ds} before the champion's refit snapshot cutoff {self.cutoff}"
            )

    def score(self, features: pl.DataFrame) -> np.ndarray:
        missing = set(self.champion.features) - set(features.columns)
        if missing:
            raise ValueError(f"gold/scoring is missing columns: {', '.join(sorted(missing))}")
        scores = self.model.score(features) if features.height else np.empty(0)
        if scores.shape != (features.height,) or not np.all((scores >= 0) & (scores <= 1)):
            raise ValueError(
                f"champion {self.champion.run_id!r} must return one probability per order"
            )
        return scores


def load_scorer(models_dir: Path, champion: Champion) -> Scorer:
    run_dir = training_run_dir(models_dir, champion.run_id)
    model_path = run_dir / "model.pkl"
    if models_dir / champion.model_path != model_path or not model_path.resolve().is_relative_to(
        models_dir.resolve()
    ):
        raise ValueError(f"unexpected model path for champion {champion.run_id!r}")
    commit, snapshot, cutoff = _lineage(run_dir, champion)
    model = load_model(model_path)
    if not callable(getattr(model, "score", None)):
        raise ValueError(f"{model_path} does not contain a scoring model")
    return Scorer(champion, model, commit, snapshot, cutoff)
