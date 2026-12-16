"""Measure the local prediction API against a fixed batch of historical handoffs."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4

import httpx2
import polars as pl
from pydantic import Field, ValidationError

from late_delivery.api import Handoff, Health, Prediction
from late_delivery.config import load_settings
from late_delivery.platform.storage import PARQUET_FILE

BASE_URL = "http://127.0.0.1:8000"
TARGET_MS = 100
TIMEOUT_S = 5
SEED = 0


class Expected(Handoff):
    model_run_id: str = Field(min_length=1)
    model_commit: str = Field(min_length=1)
    snapshot_hash: str = Field(min_length=1)
    score: float = Field(ge=0, le=1)


def load_batch(root: Path, ds: date) -> tuple[list[Expected], str]:
    path = root / "predictions" / f"ds={ds}" / PARQUET_FILE
    if not path.is_file():
        raise ValueError(f"Missing batch for {ds}. Run uv run late-delivery score-day --ds {ds}")
    raw = path.read_bytes()
    frame = pl.read_parquet(raw)
    if frame.is_empty():
        raise ValueError(f"No batch orders on {ds}. Choose another day with DS=YYYY-MM-DD.")
    is_batch = (frame["ds"] == ds) & (frame["source"] == "batch") & ~frame["fallback_used"]
    if (
        frame["order_id"].n_unique() != frame.height
        or frame.select("model_run_id", "model_commit", "snapshot_hash").n_unique() != 1
        or not is_batch.fill_null(False).all()
    ):
        raise ValueError("Expected unique batch orders from one day and one champion.")
    try:
        rows = [
            Expected.model_validate(row, strict=True)
            for row in frame.select(list(Expected.model_fields)).iter_rows(named=True)
        ]
    except ValidationError as exc:
        raise ValueError("Invalid order, model lineage or probability in the batch.") from exc
    random.Random(SEED).shuffle(rows)
    return rows, hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Sample:
    ms: float
    outcome: str
    request_id: str | None = None


async def predict(client: httpx2.AsyncClient, expected: Expected) -> Sample:
    payload = {"order_id": expected.order_id, "ds": expected.ds.isoformat()}
    start = time.perf_counter()
    try:
        async with asyncio.timeout(TIMEOUT_S):
            response = await client.post("/v1/predictions", json=payload)
    except (httpx2.HTTPError, TimeoutError) as exc:
        return Sample((time.perf_counter() - start) * 1000, type(exc).__name__)

    # The HTTP client has consumed the body. Exclude local parity checks from latency.
    ms = (time.perf_counter() - start) * 1000
    trace = response.headers.get("X-Request-ID")
    if response.status_code != 200:
        return Sample(ms, f"http_{response.status_code}", trace)
    try:
        result = Prediction.model_validate_json(response.content, strict=True)
    except ValidationError:
        return Sample(ms, "invalid_response", trace)
    if not trace or trace != result.request_id:
        return Sample(ms, "invalid_trace", trace)
    if result.fallback_used:
        return Sample(ms, "fallback", trace)
    if (
        result.ds != expected.ds
        or result.order_id != expected.order_id
        or result.model_run_id != expected.model_run_id
        or result.model_commit != expected.model_commit
        or result.snapshot_hash != expected.snapshot_hash
        or result.rule_flagged is not None
        or result.score is None
        or not math.isclose(result.score, expected.score, rel_tol=1e-9, abs_tol=1e-12)
    ):
        return Sample(ms, "mismatch", trace)
    return Sample(ms, "match", trace)


@dataclass(frozen=True)
class Summary:
    requests: int
    elapsed_s: float
    requests_per_s: float
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    error_rate: float
    fallback_rate: float
    outcomes: dict[str, int]
    passed: bool


def summarize(samples: list[Sample], seconds: float) -> Summary:
    counts = Counter(s.outcome for s in samples)
    matched = sorted(s.ms for s in samples if s.outcome == "match")
    n = len(samples)

    def percentile(p: int) -> float | None:
        return matched[math.ceil(len(matched) * p / 100) - 1] if matched else None

    p95 = percentile(95)
    return Summary(
        requests=n,
        elapsed_s=seconds,
        requests_per_s=n / seconds,
        p50_ms=percentile(50),
        p95_ms=p95,
        p99_ms=percentile(99),
        error_rate=(n - len(matched) - counts["fallback"]) / n,
        fallback_rate=counts["fallback"] / n,
        outcomes=dict(counts),
        passed=len(matched) == n and p95 is not None and p95 < TARGET_MS,
    )


async def run_level(
    client: httpx2.AsyncClient, orders: list[Expected], concurrency: int, requests: int
) -> tuple[list[Sample], list[Sample], Summary]:
    warmup = await asyncio.gather(
        *(predict(client, orders[i % len(orders)]) for i in range(concurrency))
    )
    # A worker takes the next order only after its previous response. No queued tasks
    # waiting on a semaphore are included in the per-request timer.
    remaining = iter(range(requests))
    samples: list[Sample] = []

    async def worker() -> None:
        for i in remaining:
            samples.append(await predict(client, orders[i % len(orders)]))

    start = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    elapsed = time.perf_counter() - start
    return warmup, samples, summarize(samples, elapsed)


async def run(
    root: Path, ds: date, levels: list[int], requests: int, client: httpx2.AsyncClient
) -> bool:
    orders, digest = load_batch(root, ds)
    first = orders[0]
    health = await client.get("/health")
    health.raise_for_status()
    status = Health.model_validate_json(health.content)
    if status.mode != "champion" or status.model_run_id != first.model_run_id:
        raise ValueError("The API needs the same champion as the batch. Check /health and DS.")

    started = datetime.now(UTC)
    folder = root / "reports" / "load-test"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{started:%Y%m%dT%H%M%SZ}-{uuid4().hex}.json"
    print(
        f"ds={ds} model={first.model_run_id} batch_rows={len(orders)} "
        f"prediction_requests={requests * len(levels) + sum(levels)} target=p95<{TARGET_MS}ms",
        flush=True,
    )
    results = []
    for level in levels:
        warmup, samples, stats = await run_level(client, orders, level, requests)
        warmup_errors = sum(s.outcome != "match" for s in warmup)
        passed = stats.passed and not warmup_errors
        results.append(
            {
                "concurrency": level,
                "passed": passed,
                "measured": asdict(stats),
                "warmup": [asdict(s) for s in warmup],
                "samples": [asdict(s) for s in samples],
            }
        )
        times = " ".join(
            f"p{p}={ms:.2f}ms" if ms is not None else f"p{p}=n/a"
            for p, ms in [(50, stats.p50_ms), (95, stats.p95_ms), (99, stats.p99_ms)]
        )
        print(
            f"{'PASS' if passed else 'FAIL'} concurrency={level} requests={requests} "
            f"{times} rps={stats.requests_per_s:.1f} errors={stats.error_rate:.1%} "
            f"fallback={stats.fallback_rate:.1%} warmup_errors={warmup_errors} "
            f"outcomes={stats.outcomes}",
            flush=True,
        )
    success = all(result["passed"] for result in results)
    report = {
        "started_at": started.isoformat(),
        "base_url": BASE_URL,
        "ds": ds.isoformat(),
        "batch_sha256": digest,
        "batch_orders": len(orders),
        "model_run_id": first.model_run_id,
        "model_commit": first.model_commit,
        "snapshot_hash": first.snapshot_hash,
        "seed": SEED,
        "timeout_s": TIMEOUT_S,
        "target_p95_ms": TARGET_MS,
        "levels": results,
        "passed": success,
    }
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"report={path}")
    return success


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ds", type=date.fromisoformat, default=date(2018, 8, 20))
    parser.add_argument("--requests", type=int, default=100, help="measured requests per level")
    parser.add_argument("--concurrency", default="1,4,8", help="comma-separated client counts")
    args = parser.parse_args()
    try:
        levels = [int(part) for part in args.concurrency.split(",")]
    except ValueError:
        parser.error("Use comma-separated integers for concurrency.")
    if len(set(levels)) != len(levels) or not all(1 <= c <= args.requests for c in levels):
        parser.error("Concurrency levels must be distinct and between 1 and the request count.")
    root = Path(load_settings().paths.data_root)
    try:
        async with httpx2.AsyncClient(
            base_url=BASE_URL,
            timeout=TIMEOUT_S,
            trust_env=False,
            limits=httpx2.Limits(
                max_connections=max(levels), max_keepalive_connections=max(levels)
            ),
        ) as client:
            return 0 if await run(root, args.ds, levels, args.requests, client) else 1
    except (httpx2.HTTPError, ValidationError) as exc:
        parser.error(f"API health check failed ({type(exc).__name__}). Check make serve.")
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
