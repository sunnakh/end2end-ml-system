"""Command line entry point for replay, training, model release, scoring and monitoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from pickle import UnpicklingError
from typing import Any

import polars as pl

from late_delivery.config import Settings, load_settings
from late_delivery.dag import DOWNSTREAM_OF_HISTORY, STEPS
from late_delivery.modeling.experiment import Snapshot, run_experiment
from late_delivery.modeling.promotion import promote, promote_automatically, rollback
from late_delivery.modeling.report import write_report
from late_delivery.modeling.tracking import register_candidate, training_run_dir
from late_delivery.platform.logs import log_event, run_log
from late_delivery.platform.pipeline.manifest import write_manifest
from late_delivery.platform.pipeline.runner import new_context, run_steps
from late_delivery.platform.storage import list_partitions
from late_delivery.source.simulator import RAW_FILES
from late_delivery.steps import build_training_set
from late_delivery.steps.monitor import monitor
from late_delivery.steps.prediction_drift import prediction_drift
from late_delivery.steps.prediction_performance import prediction_performance
from late_delivery.steps.scoring import score_day


@lru_cache(maxsize=4)
def _raw_hashes_cached(raw_dir: str) -> tuple[tuple[str, str], ...]:
    out = []
    for table, name in RAW_FILES.items():
        path = Path(raw_dir) / name
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "missing"
        out.append((table, digest))
    return tuple(out)


def raw_hashes(settings: Settings) -> dict[str, str]:
    return dict(_raw_hashes_cached(str(settings.paths.raw_dir)))


def _run_day(settings: Settings, ds: date, only: list[str] | None = None) -> bool:
    ctx = new_context(settings, ds)
    with run_log(
        f"{ctx.root}/manifests/{ctx.run_id}.log.jsonl",
        component="pipeline",
        run_id=ctx.run_id,
        ds=ds.isoformat(),
        secret=os.environ.get(settings.pii.salt_env, ""),
    ):
        started = time.perf_counter()
        log_event("day_started", steps=only if only is not None else [s.name for s in STEPS])
        result = run_steps(STEPS, ctx, only=only)
        write_manifest(ctx, result, raw_hashes(settings))
        if result.ok:
            log_event("day_finished", seconds=round(time.perf_counter() - started, 3))
        return result.ok


def backfill(settings: Settings, start: date, end: date) -> bool:
    """Run every step for each day in order; stop at the first failed day."""
    ds = start
    while ds <= end:
        if not _run_day(settings, ds):
            return False
        ds += timedelta(days=1)
    return True


def run_step(settings: Settings, step: str, ds: date) -> bool:
    if step not in {s.name for s in STEPS}:
        raise ValueError(f"unknown step {step!r}")
    return _run_day(settings, ds, only=[step])


def rerun(settings: Settings, ds: date) -> bool:
    """Rerun one day fully, then refresh history-dependent steps for every later processed day."""
    if not _run_day(settings, ds):
        return False
    later = [
        d for d in list_partitions(settings.paths.data_root, "silver", "orders_changelog") if d > ds
    ]
    return all(_run_day(settings, d, only=DOWNSTREAM_OF_HISTORY) for d in later)


def _date(value: str) -> date:
    return date.fromisoformat(value)


def git_commit() -> str:
    """Short commit of the checkout, marked "-dirty" if there are uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def default_run_id(commit: str) -> str:
    return f"{datetime.now(UTC):%Y%m%dT%H%M%S.%fZ}-{commit}"


def train(settings: Settings, run_id: str | None, models_dir: Path | None) -> bool:
    """Build snapshots, evaluate, report, register, and publish an eligible candidate."""

    def load_snapshot(cutoff: date) -> Snapshot:
        started = time.perf_counter()
        info = build_training_set(settings, cutoff)
        frame = pl.read_parquet(f"{info.path}/part-0.parquet")
        meta_path = Path(info.path) / "_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        log_event(
            "snapshot_loaded",
            cutoff=cutoff.isoformat(),
            rows=frame.height,
            content_hash=info.content_hash,
            seconds=round(time.perf_counter() - started, 3),
        )
        return Snapshot(frame=frame, content_hash=info.content_hash, meta=meta)

    commit = git_commit()
    if run_id is None:
        run_id = default_run_id(commit)
    root = models_dir or Path(settings.training.models_dir)
    out_dir = training_run_dir(root, run_id)
    try:
        out_dir.mkdir(parents=True)
    except FileExistsError as exc:
        raise FileExistsError(f"training run {run_id!r} already exists; use a new run ID") from exc
    with run_log(
        str(out_dir / "train.log.jsonl"),
        component="training",
        run_id=run_id,
        secret=os.environ.get(settings.pii.salt_env, ""),
    ):
        started = time.perf_counter()
        log_event(
            "run_started",
            git_commit=commit,
            decision_cutoff=settings.training.test_start.isoformat(),
            evaluation_cutoff=settings.training.evaluation_cutoff.isoformat(),
        )
        result = run_experiment(
            settings.training, load_snapshot, root, run_id=run_id, git_commit=commit
        )
        write_report(result, settings.training, out_dir)
        log_event("report_written", report="report.md")
        log_event("run_finished", seconds=round(time.perf_counter() - started, 3))
    status = "PASSED" if result.gate.passed else "BLOCKED (champion kept)"
    print(f"run {run_id}: {result.chosen['model']} — gate {status}")
    print(f"report: {out_dir / 'report.md'}")
    return register(root, run_id)


def register(models_dir: Path, run_id: str) -> bool:
    version = register_candidate(models_dir, run_id)
    print(f"MLflow model: {version.name} version {version.version}")
    if version.tags.get("gate_passed") == "true" and promote_automatically(models_dir, run_id):
        print(f"promoted champion: {run_id}")
    return True


def change_champion(settings: Settings, args: argparse.Namespace) -> bool:
    models_dir = args.models_dir or Path(settings.training.models_dir)
    try:
        if args.command == "promote":
            champion = promote(models_dir, settings.paths.data_root, args.run_id, args.reason)
            print(f"promoted champion: {champion.run_id}")
        else:
            champion = rollback(models_dir, args.reason)
            print(f"restored champion: {champion.run_id}")
    except (ValueError, FileNotFoundError) as exc:
        # A refusal is an expected outcome for the operator, not a crash.
        print(f"error: {exc}", file=sys.stderr)
        return False
    return True


def _show_benchmark(api: dict[str, Any]) -> None:
    print(f"api_benchmark={api['status']} failed_concurrency={api.get('failed_concurrency', [])}")
    for level in api.get("levels", []):
        if level["concurrency"] in api["failed_concurrency"]:
            measured = level["measured"]
            p95 = measured["p95_ms"]
            latency = f"{p95:.2f}ms" if p95 is not None else "n/a"
            print(
                f"concurrency={level['concurrency']} p95={latency} "
                f"target=<{api['target_p95_ms']:g}ms errors={measured['error_rate']:.1%} "
                f"fallback={measured['fallback_rate']:.1%}"
            )


def _monitor(settings: Settings, args: argparse.Namespace) -> bool:
    try:
        path = monitor(settings, args.ds, args.cutoff or settings.training.evaluation_cutoff)
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, OverflowError, pl.exceptions.PolarsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return False
    quality, performance = report["quality"], report["performance"]
    api, features = report["api_benchmark"], report["feature_drift"]
    print(
        f"status={report['status']} ds={args.ds} cutoff_exclusive={report['cutoff_exclusive']} "
        f"alerts={','.join(report['alerts']) or 'none'} "
        f"unavailable={','.join(report['unavailable']) or 'none'}"
    )
    print(
        f"feature_drift={features['status']} "
        f"significant_features={','.join(features.get('significant', {})) or 'none'} "
        f"prediction_drift={report['prediction_drift']['status']} "
        f"psi={report['prediction_drift']['psi']}"
    )
    gap = quality["calibration_gap"]
    lift = quality["lift_at_k"]
    gap_text = f"{gap * 100:+.2f}pp" if gap is not None else "n/a"
    lift_text = f"{lift:.2f}x" if lift is not None else "n/a"
    print(
        f"quality={quality['status']} evaluated={performance['metrics']['orders']}/"
        f"{performance['predictions']} calibration_gap={gap_text} lift_at_k={lift_text}"
    )
    _show_benchmark(api)
    print(f"report={path} runbook={report['runbook']}")
    return not args.strict or report["status"] == "ok"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="late-delivery")
    parser.add_argument("--env", default="local")
    parser.add_argument("--config-dir", type=Path, default=Path("configs"))
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("backfill", help="run the daily pipeline for a date range")
    p.add_argument("--start", type=_date)
    p.add_argument("--end", type=_date)
    p = sub.add_parser("rerun", help="rerun one day and refresh later days")
    p.add_argument("--ds", type=_date, required=True)
    p = sub.add_parser("run-step", help="run a single step for one day")
    p.add_argument("--step", required=True)
    p.add_argument("--ds", type=_date, required=True)
    p = sub.add_parser("training-set", help="build a labeled training snapshot")
    p.add_argument("--cutoff", type=_date, required=True)
    p = sub.add_parser("train", help="train, evaluate and register a candidate")
    p.add_argument("--run-id")
    p.add_argument("--models-dir", type=Path, help="defaults to training.models_dir")
    p = sub.add_parser("register", help="register a completed run and resume automatic promotion")
    p.add_argument("--run-id", required=True)
    p.add_argument("--models-dir", type=Path, help="defaults to training.models_dir")
    p = sub.add_parser("promote", help="audit and promote an eligible registered candidate")
    p.add_argument("run_id")
    p.add_argument("--reason", required=True)
    p.add_argument("--models-dir", type=Path, help="defaults to training.models_dir")
    p = sub.add_parser("rollback", help="restore the previous champion from the promotion history")
    p.add_argument("--reason", required=True)
    p.add_argument("--models-dir", type=Path, help="defaults to training.models_dir")
    p = sub.add_parser("score-day", help="score a day of gold features with the active champion")
    p.add_argument("--ds", type=_date, required=True)
    p.add_argument("--models-dir", type=Path, help="defaults to training.models_dir")
    p = sub.add_parser("prediction-drift", help="compare adjacent windows of batch probabilities")
    p.add_argument("--ds", type=_date, required=True, help="last handoff day of the current window")
    p.add_argument("--score-missing", action="store_true", help="score only missing batch days")
    p = sub.add_parser("prediction-performance", help="evaluate saved batches as outcomes mature")
    p.add_argument("--ds", type=_date, required=True, help="last handoff day of the window")
    p.add_argument("--cutoff", type=_date, help="exclusive, defaults to training.evaluation_cutoff")
    p = sub.add_parser("monitor", help="check saved predictions, feature drift and API benchmarks")
    p.add_argument("--ds", type=_date, required=True, help="last handoff day of the window")
    p.add_argument("--cutoff", type=_date, help="exclusive, defaults to training.evaluation_cutoff")
    p.add_argument("--strict", action="store_true", help="fail on warnings or incomplete checks")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = load_settings(args.env, args.config_dir)
    if args.command == "backfill":
        ok = backfill(
            settings, args.start or settings.replay.start, args.end or settings.replay.end
        )
    elif args.command == "rerun":
        ok = rerun(settings, args.ds)
    elif args.command == "run-step":
        ok = run_step(settings, args.step, args.ds)
    elif args.command == "train":
        ok = train(settings, args.run_id, args.models_dir)
    elif args.command == "register":
        ok = register(args.models_dir or Path(settings.training.models_dir), args.run_id)
    elif args.command in ("promote", "rollback"):
        ok = change_champion(settings, args)
    elif args.command == "monitor":
        ok = _monitor(settings, args)
    elif args.command == "prediction-performance":
        cutoff = args.cutoff or settings.training.evaluation_cutoff
        try:
            path = prediction_performance(settings, args.ds, cutoff)
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, OverflowError, pl.exceptions.PolarsError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        metrics = report["metrics"]
        print(
            f"status={report['status']} cutoff_exclusive={cutoff} "
            f"evaluated={metrics['orders']}/{report['predictions']} "
            f"not_yet_due={report['excluded']['not_yet_due']} "
            f"late={metrics['late']} caught={metrics['caught']} "
            f"recall_at_k={metrics['recall_at_k']} precision_at_k={metrics['precision_at_k']} "
            f"pr_auc={metrics['pr_auc']} report={path}"
        )
        ok = True
    elif args.command == "prediction-drift":
        try:
            path = prediction_drift(settings, args.ds, score_missing=args.score_missing)
            report = json.loads(path.read_text(encoding="utf-8"))
        except (
            OSError,
            ValueError,
            OverflowError,
            EOFError,
            UnpicklingError,
            pl.exceptions.PolarsError,
        ) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(
            f"status={report['status']} psi={report['psi']} "
            f"reference_rows={report['reference']['rows']} window_rows={report['window']['rows']} "
            f"reference_mean={report['reference']['mean_score']} "
            f"window_mean={report['window']['mean_score']} "
            f"report={path}"
        )
        ok = True
    elif args.command == "score-day":
        try:
            partition = score_day(
                settings, args.ds, args.models_dir or Path(settings.training.models_dir)
            )
        except (OSError, ValueError, EOFError, UnpicklingError, pl.exceptions.PolarsError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"{partition.path} rows={partition.rows} parquet_sha256={partition.parquet_sha256}")
        ok = True
    else:
        info = build_training_set(settings, args.cutoff)
        print(f"{info.path} rows={info.rows} hash={info.content_hash}")
        ok = True
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
