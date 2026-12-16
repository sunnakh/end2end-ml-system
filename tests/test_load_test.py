import asyncio
import hashlib
import json
import sys
from datetime import date
from functools import partial
from pathlib import Path

import httpx2
import polars as pl
import pytest

from scripts import load_test as load
from tests.conftest import make_settings

DAY = date(2018, 8, 20)
LINEAGE = {"model_run_id": "champ", "model_commit": "abc123", "snapshot_hash": "abc"}


@pytest.fixture
def batch(tmp_path: Path) -> Path:
    folder = tmp_path / "predictions" / f"ds={DAY}"
    folder.mkdir(parents=True)
    path = folder / "part-0.parquet"
    pl.DataFrame(
        {
            "order_id": ["private-a", "private-b", "private-c"],
            "ds": DAY,
            "score": 0.3,
            "source": "batch",
            "fallback_used": False,
            **LINEAGE,
        }
    ).write_parquet(path)
    (folder / "api-other.parquet").write_bytes(b"not a batch")
    return path


def test_nearest_rank_p95_is_strict_and_uses_unrounded_values() -> None:
    samples = [load.Sample(float(i), "match") for i in range(1, 101)]
    stats = load.summarize(samples[::-1], 2)
    assert (stats.p50_ms, stats.p95_ms, stats.p99_ms) == (50, 95, 99)
    assert stats.passed and stats.requests_per_s == 50
    for ms, passed in [(99.9999, True), (100.0, False)]:
        assert load.summarize([load.Sample(ms, "match")], 1).passed is passed


def test_failed_requests_never_improve_the_result() -> None:
    bad = [load.Sample(1, outcome) for outcome in ("fallback", "mismatch", "http_503")]
    stats = load.summarize(bad, 1)
    assert not stats.passed and stats.p95_ms is None
    stats = load.summarize(bad + [load.Sample(83, "match")], 0.5)
    assert stats.p95_ms == 83 and stats.requests_per_s == 8
    assert not stats.passed and stats.fallback_rate == 0.25 and stats.error_rate == 0.5


@pytest.mark.parametrize("failure", ["empty", "duplicate", "wrong_day", "mixed", "invalid_score"])
def test_invalid_batch_is_rejected(batch: Path, tmp_path: Path, failure: str) -> None:
    df = pl.read_parquet(batch)
    broken = {
        "empty": df.head(0),
        "duplicate": pl.concat([df, df]),
        "wrong_day": df.with_columns(ds=pl.lit(date(2018, 8, 19))),
        "mixed": df.with_columns(model_run_id=pl.col("order_id")),
        "invalid_score": df.with_columns(score=pl.lit(float("nan"))),
    }
    broken[failure].write_parquet(batch)
    with pytest.raises(ValueError):
        load.load_batch(tmp_path, DAY)


def response(request: httpx2.Request, trace: str, **changes: object) -> httpx2.Response:
    body = {
        **json.loads(request.content),
        **LINEAGE,
        "score": 0.3,
        "fallback_used": False,
        "rule_flagged": None,
        "request_id": trace,
        "served_at": "2026-12-14T04:17:16Z",
        **changes,
    }
    return httpx2.Response(200, json=body, headers={"X-Request-ID": trace})


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("timeout", "ReadTimeout"),
        ("http", "http_503"),
        ("bad_json", "invalid_response"),
        ("fallback", "fallback"),
        ("bad_score", "mismatch"),
        ("wrong_model", "mismatch"),
        ("wrong_snapshot", "mismatch"),
        ("wrong_order", "mismatch"),
        ("trace", "invalid_trace"),
    ],
)
def test_handles_per_request_failures(case: str, expected: str) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        if case == "timeout":
            raise httpx2.ReadTimeout("timeout")
        if case == "http":
            return httpx2.Response(503)
        if case == "bad_json":
            return httpx2.Response(200, content=b"not json")
        changes = {
            "fallback": {
                "model_run_id": "rule",
                "fallback_used": True,
                "score": None,
                "rule_flagged": True,
                "model_commit": None,
                "snapshot_hash": None,
            },
            "bad_score": {"score": 0.4},
            "wrong_model": {"model_run_id": "other"},
            "wrong_snapshot": {"snapshot_hash": "other"},
            "wrong_order": {"order_id": "other"},
            "trace": {"request_id": "other"},
        }
        return response(request, "id", **changes[case])

    async def check() -> None:
        order = load.Expected(order_id="private", ds=DAY, score=0.3, **LINEAGE)
        async with httpx2.AsyncClient(
            base_url=load.BASE_URL, transport=httpx2.MockTransport(handler)
        ) as client:
            assert (await load.predict(client, order)).outcome == expected

    asyncio.run(check())


@pytest.mark.parametrize("fail_at", [None, 1, 2])
def test_cli_with_simulated_service(
    tmp_path: Path, batch: Path, monkeypatch: pytest.MonkeyPatch, fail_at: int | None
) -> None:
    active = peak = 0
    orders = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal active, peak
        if request.url.path == "/health":
            return httpx2.Response(200, json={"mode": "champion", "model_run_id": "champ"})
        assert request.method == "POST" and request.url.path == "/v1/predictions"
        orders.append(json.loads(request.content)["order_id"])
        index = len(orders)
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0)
        active -= 1
        return response(request, str(index), score=0.4 if index == fail_at else 0.3)

    monkeypatch.setattr(load, "load_settings", lambda: make_settings(tmp_path, tmp_path))
    monkeypatch.setattr(sys, "argv", ["load_test", "--requests", "5", "--concurrency", "1,3"])
    monkeypatch.setattr(
        httpx2, "AsyncClient", partial(httpx2.AsyncClient, transport=httpx2.MockTransport(handler))
    )
    assert asyncio.run(load.main()) == (0 if fail_at is None else 1)
    assert peak == 3 and len(orders) == 14
    assert orders[1:6] == orders[9:14] and len(set(orders)) == 3
    (path,) = (tmp_path / "reports" / "load-test").glob("*.json")
    raw = path.read_text()
    assert "private" not in raw
    report = json.loads(raw)
    assert report["batch_sha256"] == hashlib.sha256(batch.read_bytes()).hexdigest()
    assert report["passed"] == (fail_at is None)
    first, second = report["levels"]
    assert first["measured"]["error_rate"] == (0.2 if fail_at == 2 else 0)
    assert len(first["warmup"]) == 1 and len(second["warmup"]) == 3
    assert second["measured"]["outcomes"] == {"match": 5}
    assert all(s["request_id"] for s in second["samples"])


def test_preflight_rejects_different_champion(tmp_path: Path, batch: Path) -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/health"
        return httpx2.Response(200, json={"mode": "champion", "model_run_id": "other"})

    async def check() -> None:
        async with httpx2.AsyncClient(
            base_url=load.BASE_URL, transport=httpx2.MockTransport(handler)
        ) as client:
            with pytest.raises(ValueError, match="same champion"):
                await load.run(tmp_path, DAY, [1], 1, client)

    asyncio.run(check())
    assert not (tmp_path / "reports").exists()


@pytest.mark.parametrize("levels", ["", "0", "1,1", "2,abc", "101", "-1"])
def test_invalid_concurrency_stops_before_requests(
    monkeypatch: pytest.MonkeyPatch, levels: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["load_test", "--concurrency", levels])
    with pytest.raises(SystemExit) as err:
        asyncio.run(load.main())
    assert err.value.code == 2
