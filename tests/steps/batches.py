import hashlib
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import polars as pl

from late_delivery.features import DELIVERED, ESTIMATED, HANDOFF

DAY = date(2018, 8, 26)
ONE = timedelta(days=1)
CUTOFF = DAY + 3 * ONE


def publish(root: Path, offset: int, scores: list[float], **changes: object) -> Path:
    ds = DAY - timedelta(days=offset)
    path = root / "predictions" / f"ds={ds}" / "part-0.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        {
            "order_id": [f"private-{ds}-{i}" for i in range(len(scores))],
            "ds": [ds] * len(scores),
            "score": scores,
            "model_run_id": ["champ"] * len(scores),
            "model_commit": ["abc"] * len(scores),
            "snapshot_hash": ["snapshot"] * len(scores),
            "source": ["batch"] * len(scores),
            "fallback_used": [False] * len(scores),
        },
        schema_overrides={
            "order_id": pl.String,
            "ds": pl.Date,
            "score": pl.Float64,
            "model_run_id": pl.String,
            "model_commit": pl.String,
            "snapshot_hash": pl.String,
            "source": pl.String,
            "fallback_used": pl.Boolean,
        },
    )
    if changes:
        frame = frame.with_columns(
            **{
                key: pl.lit(value) if isinstance(value, str) else value
                for key, value in changes.items()
            }
        )
    frame.write_parquet(path)
    manifest = root / "manifests" / "scoring" / f"{ds:%Y%m%d}-attempt.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(
            {
                "ds": ds.isoformat(),
                "status": "succeeded",
                "model_run_id": changes.get("model_run_id", "champ"),
                "output": {
                    "rows": frame.height,
                    "parquet_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                },
            }
        )
    )
    return path


def history(root: Path) -> None:
    t = datetime.combine(DAY, time.min)
    # The last delivery and rejection fall exactly on the cutoff and belong to the next report.
    events = [
        (0, 0, 1, "shipped"),
        (0, 2, 1, "delivered"),
        (1, 0, 1, "shipped"),
        (1, 1, 1, "delivered"),
        (2, 0, 1, "shipped"),
        (2, 3, 1, "delivered"),
        (3, 0, 3, "shipped"),
        (3, 1, 3, "delivered"),
        (4, 0, 1, "shipped"),
        (5, 0, 1, "canceled"),
    ]
    frame = pl.DataFrame(
        [
            {
                "order_id": f"private-{DAY}-{i}",
                "order_status": status,
                "_change_ts": t + delay * ONE,
                "_event_rank": 2 if status == "shipped" else 3,
                HANDOFF: t,
                DELIVERED: t + delay * ONE if status == "delivered" else None,
                ESTIMATED: t + due * ONE,
            }
            for i, delay, due, status in events
        ]
    )
    for offset in range(-1, 4):
        ds = DAY + offset * ONE
        path = root / "silver/orders_changelog" / f"ds={ds}"
        path.mkdir(parents=True)
        frame.filter(pl.col("_change_ts").dt.date() == ds).write_parquet(path / "part-0.parquet")
        path = root / "quarantine/orders" / f"ds={ds}"
        path.mkdir(parents=True)
        ids = {-1: [4], 3: [1]}.get(offset, [])
        pl.DataFrame(
            {"order_id": [f"private-{DAY}-{i}" for i in ids]}, schema={"order_id": pl.String}
        ).write_parquet(path / "part-0.parquet")
