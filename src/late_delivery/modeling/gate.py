"""The evaluation gate: a challenger replaces the champion only if it is clearly better on
validation, no major slice gets much worse, and its probabilities are not worse than a
constant guess. Test months never enter here.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from filelock import FileLock

from late_delivery.config import TrainingConfig
from late_delivery.modeling.bootstrap import paired_day_bootstrap
from late_delivery.modeling.metrics import brier, constant_brier

SLICE_TYPES = ("region", "seller_size")


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool | None  # None: skipped, the data cannot judge it (e.g. no late orders)
    detail: str
    diff: float | None = None  # challenger minus reference recall@K, where one applies


@dataclass(frozen=True)
class GateResult:
    passed: bool
    checks: list[GateCheck] = field(default_factory=list)


def recall_at_k(df: pl.DataFrame) -> float:
    late = int(df["late"].sum())
    if late == 0:
        return float("nan")
    return df.filter(pl.col("contacted") & (pl.col("late") == 1)).height / late


def _beats(
    name: str, challenger: pl.DataFrame, ref: pl.DataFrame, cfg: TrainingConfig
) -> GateCheck:
    if int(challenger["late"].sum()) == 0:
        return GateCheck(
            f"beats {name}", False,
            "validation has no late orders: recall@K is undefined, so no improvement can be shown",
        )  # fmt: skip
    diff, lo, hi = paired_day_bootstrap(
        challenger, ref, recall_at_k, n=cfg.bootstrap_resamples, seed=cfg.seed
    )
    ok = diff >= cfg.gate.margin and lo > 0
    detail = (
        f"recall@K {recall_at_k(challenger):.3f} vs {recall_at_k(ref):.3f}: "
        f"diff {diff:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}), needs >= {cfg.gate.margin:+.3f} "
        "with CI above 0"
    )
    return GateCheck(f"beats {name}", ok, detail, diff)


def _slices(challenger: pl.DataFrame, ref: pl.DataFrame, ref_name: str,
            cfg: TrainingConfig) -> list[GateCheck]:  # fmt: skip
    checks = []
    for kind in SLICE_TYPES:
        for value in sorted(challenger[kind].unique().to_list()):
            c = challenger.filter(pl.col(kind) == value)
            if c.height < cfg.gate.min_slice_rows:  # too few orders to judge fairly
                checks.append(GateCheck(
                    f"slice {kind}={value}", None,
                    f"{c.height} orders < {cfg.gate.min_slice_rows}: not judged",
                ))  # fmt: skip
                continue
            r = ref.filter(pl.col(kind) == value)
            name = f"slice {kind}={value}"
            rc, rr = recall_at_k(c), recall_at_k(r)
            if np.isnan(rc) or np.isnan(rr):
                checks.append(GateCheck(name, None, f"{c.height} orders, no late orders: skipped"))
                continue
            # Fails only if the drop is beyond the tolerance AND clearly real: a slice with
            # a few dozen late orders swings by several points on a handful of orders.
            diff, lo, hi = paired_day_bootstrap(
                c, r, recall_at_k, n=cfg.bootstrap_resamples, seed=cfg.seed
            )
            ok = not (diff < -cfg.gate.slice_tolerance and hi < 0)
            detail = (
                f"recall@K {rc:.3f} vs {ref_name} {rr:.3f} ({diff:+.3f}, 95% CI {lo:+.3f} to "
                f"{hi:+.3f}); fails if below -{cfg.gate.slice_tolerance:.3f} with CI below 0; "
                f"{c.height} orders, {int(c['late'].sum())} late"
            )
            checks.append(GateCheck(name, ok, detail, diff))
    return checks


def run_gate(
    challenger: pl.DataFrame,
    references: dict[str, pl.DataFrame],
    *,
    cfg: TrainingConfig,
    train_late_rate: float,
) -> GateResult:
    """Frames are scored validation rows with late, score, contacted, handoff_date and the
    slice columns. `references` has "rule" and, after the first run, "champion" (scored by
    the champion's train-only gate model, which has never seen validation)."""
    checks = [_beats("rule", challenger, references["rule"], cfg)]
    if "champion" in references:
        checks.append(_beats("champion", challenger, references["champion"], cfg))
    slice_ref = "champion" if "champion" in references else "rule"
    checks += _slices(challenger, references[slice_ref], slice_ref, cfg)
    y = challenger["late"].to_numpy()
    b = brier(y, challenger["score"].to_numpy())
    b0 = constant_brier(y, train_late_rate)
    checks.append(
        GateCheck(
            "calibration",
            b <= b0,
            f"Brier {b:.4f} vs constant training late rate {train_late_rate:.3f}: {b0:.4f}",
        )  # fmt: skip
    )
    return GateResult(all(c.passed is not False for c in checks), checks)


@dataclass(frozen=True)
class Champion:
    run_id: str
    model_path: str  # refit on train + validation: what gets served
    gate_model_path: str  # train only: what future challengers are compared against
    snapshot_hashes: dict[str, str]
    valid_metrics: dict[str, float]
    gate_train_end: str  # last handoff date the gate model trained on (ISO)
    features: list[str]  # columns the gate model needs


@dataclass(frozen=True)
class Promotion:
    promoted_by: Literal["automatic", "manual", "rollback"]
    reason: str
    timestamp: str
    run_id: str
    registry_version: str | None
    previous_champion: Champion | None
    previous_registry_version: str | None


@dataclass(frozen=True)
class ChampionState:
    champion: Champion
    promotions: list[Promotion]
    revision: str


def read_champion_state(models_dir: Path) -> ChampionState | None:
    """None on the first run. A file that exists but cannot be read is an error, not a
    reason to treat the next challenger as the first one."""
    path = models_dir / "champion.json"
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return None
    try:
        data = json.loads(raw)
        history = []
        for entry in data.pop("promotions", []):  # Earlier champion records had no history.
            previous = entry["previous_champion"]
            entry["previous_champion"] = Champion(**previous) if previous is not None else None
            history.append(Promotion(**entry))
        champion = Champion(**data)
        if history and history[-1].run_id != champion.run_id:
            raise ValueError("promotion history does not match the active run")
        return ChampionState(champion, history, hashlib.sha256(raw).hexdigest())
    except (ValueError, TypeError, AttributeError, KeyError) as e:
        raise ValueError(f"{path} is unreadable: {e}") from e


def read_champion(models_dir: Path) -> Champion | None:
    state = read_champion_state(models_dir)
    return state.champion if state else None


def write_champion(
    models_dir: Path,
    champion: Champion,
    *,
    expected_revision: str | None = None,
    promoted_by: Literal["automatic", "manual", "rollback"] = "automatic",
    reason: str = "Passed the evaluation gate",
    registry_version: str | None = None,
) -> bool:
    """Publish the champion and audit entry together. Return false for an automatic retry."""
    models_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(models_dir / ".champion.lock"):
        previous = read_champion_state(models_dir)
        history = previous.promotions if previous else []
        if (
            promoted_by == "automatic"
            and registry_version is not None
            and any(
                entry.promoted_by == "automatic"
                and entry.run_id == champion.run_id
                and entry.registry_version == registry_version
                for entry in history
            )
        ):
            return False
        if (previous.revision if previous else None) != expected_revision:
            raise ValueError("champion changed during the operation; review it and retry")
        if previous and previous.champion.run_id == champion.run_id:
            raise ValueError(f"run {champion.run_id!r} is already the champion")
        change = Promotion(
            promoted_by=promoted_by,
            reason=reason,
            timestamp=datetime.now(UTC).isoformat(),
            run_id=champion.run_id,
            registry_version=registry_version,
            previous_champion=previous.champion if previous else None,
            previous_registry_version=history[-1].registry_version if history else None,
        )
        payload = {
            **asdict(champion),
            "promotions": [asdict(entry) for entry in [*history, change]],
        }
        tmp = models_dir / "champion.json.tmp"
        try:
            with tmp.open("w") as stream:
                json.dump(payload, stream, indent=2, sort_keys=True)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(tmp, models_dir / "champion.json")
        finally:
            tmp.unlink(missing_ok=True)
        return True
