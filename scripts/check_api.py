"""Check one local API response against an existing batch prediction."""

import argparse
import json
import math
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import polars as pl

from late_delivery.config import load_settings
from late_delivery.platform.storage import PARQUET_FILE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ds", type=date.fromisoformat, default=date(2018, 8, 20))
    ds = parser.parse_args().ds
    folder = Path(load_settings().paths.data_root) / "predictions" / f"ds={ds}"
    if not (folder / PARQUET_FILE).is_file():
        raise SystemExit(
            f"Missing batch predictions for {ds}. Run late-delivery score-day --ds {ds}"
        )
    batch = pl.read_parquet(folder / PARQUET_FILE, n_rows=1)
    if batch.is_empty():
        raise SystemExit(f"No orders on {ds}. Choose a nonempty day with DS=YYYY-MM-DD.")
    expected = batch.row(0, named=True)
    request = Request(
        "http://127.0.0.1:8000/v1/predictions",
        data=json.dumps({"ds": ds.isoformat(), "order_id": expected["order_id"]}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=5) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise SystemExit(f"Prediction failed with HTTP {exc.code}") from exc
    except URLError as exc:
        raise SystemExit("Cannot reach the local API. Start make serve first.") from exc

    if result["fallback_used"]:
        raise SystemExit("Rule fallback answered. Check the serving log for the failure.")
    if result["ds"] != ds.isoformat() or any(
        result[key] != expected[key]
        for key in ("order_id", "model_run_id", "model_commit", "snapshot_hash")
    ):
        raise SystemExit("Order or model lineage differs from the saved batch.")
    if not math.isclose(result["score"], expected["score"], rel_tol=1e-9, abs_tol=1e-12):
        raise SystemExit("API probability differs from the saved batch.")
    print(
        f"PASS ds={ds} model={result['model_run_id']} score={result['score']:.6f} "
        f"request_id={result['request_id']}"
    )


if __name__ == "__main__":
    main()
