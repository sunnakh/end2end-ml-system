import asyncio
import io
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from urllib.request import Request

import httpx2
import numpy as np
import polars as pl
import pytest
from fastapi.testclient import TestClient

from late_delivery import api
from late_delivery.config import Settings
from late_delivery.features import HANDOFF
from late_delivery.modeling.gate import Champion, write_champion
from late_delivery.modeling.models import LogRegModel, save_model
from late_delivery.platform.storage import write_partition
from late_delivery.steps.scoring import score_day
from scripts import check_api, load_test
from tests.conftest import make_settings

DAY = date(2018, 8, 20)
ORDER = {"order_id": "private-order", "ds": DAY.isoformat()}
URL = "/v1/predictions"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    root, models = tmp_path / "lake", tmp_path / "models"
    settings = make_settings(tmp_path, root, training={"models_dir": str(models)})
    model = LogRegModel(l2=0.01, features=["remaining_days"])
    model.fit(pl.DataFrame({"remaining_days": [1, 2, 10, 11], "late": [1, 1, 0, 0]}))
    run = models / "runs" / "champ"
    save_model(model, run / "model.pkl")
    hashes = {"decision": "a" * 64, "evaluation": "b" * 64}
    (run / "run.json").write_text(json.dumps({
        "run_id": "champ", "git_commit": "abc1234", "snapshot_hashes": hashes,
        "fits": [{"purpose": "refit", "snapshot_cutoff": DAY.isoformat()}],
    }))  # fmt: skip
    write_champion(models, Champion(
        "champ", "runs/champ/model.pkl", "runs/champ/gate_model.pkl",
        hashes, {}, "2018-03-31", ["remaining_days"],
    ))  # fmt: skip
    features = pl.DataFrame({
        "order_id": ["private-order", "interstate", "local"],
        HANDOFF: [datetime(2018, 8, 20, 15)] * 3,
        "remaining_days": [1, 5, 11],
        "handling_time_h": [20.0, 1.0, 1.0],
        "seller_prior_median_handling_h": [10.0, 10.0, None],
        "same_state_all": [True, False, True],
    })  # fmt: skip
    write_partition(features, str(root), "gold", "scoring", DAY, ["order_id"])
    return settings


def events(root: Path) -> list[dict]:
    (log,) = (root / "manifests" / "serving").glob("*.log.jsonl")
    text = log.read_text()
    assert "private-order" not in text and "test-salt" not in text
    return [json.loads(line) for line in text.splitlines()]


def test_matches_batch_and_preserves_api_rows_on_rerun(settings: Settings) -> None:
    root, models = Path(settings.paths.data_root), Path(settings.training.models_dir)
    output = Path(score_day(settings, DAY, models).path)
    batch = pl.read_parquet(output / "part-0.parquet")
    expected = batch.filter(pl.col("order_id") == ORDER["order_id"]).row(0, named=True)
    with TestClient(api.create_app(settings)) as client:
        assert client.get("/health").json() == {"mode": "champion", "model_run_id": "champ"}
        response = client.post(URL, json=ORDER)
        assert response.status_code == 200
        result = response.json()
        assert result["request_id"] == response.headers["X-Request-ID"]
        assert result["score"] == pytest.approx(expected["score"])
        assert result["fallback_used"] is False and result["rule_flagged"] is None
        assert "rank" not in result and "contacted" not in result
        assert client.get("/openapi.json").status_code == 200
    score_day(settings, DAY, models)
    saved = pl.read_parquet(output / f"api-{result['request_id']}.parquet")
    assert saved.schema == batch.schema
    row = saved.row(0, named=True)
    for key in ("model_run_id", "model_commit", "snapshot_hash", "score", "order_id", "ds"):
        assert row[key] == expected[key]
    assert row["source"] == "api" and row["rank"] is None and row["contacted"] is None
    assert row["served_at"].tzinfo is not None
    (event,) = events(root)
    assert event["request_id"] == row["request_id"] == result["request_id"]
    assert event["model_run_id"] == "champ" and event["fallback_used"] is False
    assert event["status"] == 200 and event["latency_ms"] >= 0


def test_calendar_date_rejects_datetime_even_at_midnight() -> None:
    assert api.Handoff.calendar_date(DAY) == DAY
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        api.Handoff.calendar_date(datetime(2018, 8, 20))


@pytest.mark.parametrize(
    "failure", ["missing", "corrupt", "lineage", "exception", "nan", "shape", "range"]
)
def test_rule_is_a_flag_never_a_probability(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    root = Path(settings.paths.data_root)
    run = Path(settings.training.models_dir) / "runs" / "champ"
    if failure == "missing":
        (run / "model.pkl").unlink()
    elif failure == "corrupt":
        (run / "model.pkl").write_bytes(b"invalid pickle")
    elif failure == "lineage":
        (run / "run.json").write_text("{}")
    else:

        def broken(*args: object) -> np.ndarray:
            if failure == "exception":
                raise RuntimeError("private-order test-salt")
            return np.array({"nan": [np.nan], "shape": [0, 1], "range": [2]}[failure])

        monkeypatch.setattr(LogRegModel, "score", broken)

    with TestClient(api.create_app(settings)) as client:
        mode = "rule" if failure in {"missing", "corrupt", "lineage"} else "champion"
        assert client.get("/health").json()["mode"] == mode
        for order_id, flagged in [("private-order", True), ("interstate", True), ("local", False)]:
            response = client.post(URL, json={**ORDER, "order_id": order_id})
            assert response.status_code == 200
            result = response.json()
            assert result["model_run_id"] == "rule" and result["fallback_used"] is True
            assert result["score"] is result["model_commit"] is result["snapshot_hash"] is None
            assert result["rule_flagged"] is flagged
    rows = pl.read_parquet(root / "predictions" / f"ds={DAY}" / "api-*.parquet")
    assert rows.height == rows["score"].null_count() == 3
    assert rows["score"].dtype == pl.Float64 and rows["rule_flagged"].sum() == 2
    assert all(e["error_type"] and e["fallback_used"] for e in events(root))


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"order_id": "missing"}, 404),
        ({"ds": "2018-08-19"}, 422),
        ({"ds": "2018-08-21"}, 503),
        ({"ds": 0}, 422),
        ({"ds": "2018-02-30"}, 422),
        ({"order_id": " "}, 422),
        ({"order_id": 10}, 422),
        ({"late": 1}, 422),
    ],
)
def test_rejects_invalid_or_unavailable_handoff(
    settings: Settings, payload: dict, status: int
) -> None:
    root = Path(settings.paths.data_root)
    with TestClient(api.create_app(settings)) as client:
        response = client.post(URL, json={**ORDER, **payload})
    assert response.status_code == status
    assert "private-order" not in response.text and str(root) not in response.text
    assert not (root / "predictions").exists()
    (event,) = events(root)
    assert event["status"] == status and event["error_type"]
    assert event["request_id"] == response.headers["X-Request-ID"]


@pytest.mark.parametrize("failure", ["duplicate", "wrong_day", "no_rule", "write"])
def test_unusable_data_or_failed_publication_returns_503(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    root = Path(settings.paths.data_root)
    features = api.read_partition(str(root), "gold", "scoring", DAY)
    if failure == "duplicate":
        features = pl.concat([features, features])
    elif failure == "wrong_day":
        features = features.with_columns(pl.lit(datetime(2018, 8, 21)).alias(HANDOFF))
    elif failure == "no_rule":
        features = features.drop("handling_time_h", "remaining_days")
    else:

        def unavailable(*args: object, **kwargs: object) -> None:
            raise OSError("private-order")

        monkeypatch.setattr(api, "write_local_partition", unavailable)
    write_partition(features, str(root), "gold", "scoring", DAY, ["order_id"])
    with TestClient(api.create_app(settings)) as client:
        response = client.post(URL, json=ORDER)
    assert response.status_code == 503 and "private-order" not in response.text
    assert not (root / "predictions").exists()
    assert events(root)[0]["status"] == 503


def test_concurrent_requests_use_pinned_model_and_distinct_traces(settings: Settings) -> None:
    root = Path(settings.paths.data_root)
    with TestClient(api.create_app(settings)) as client:
        (Path(settings.training.models_dir) / "champion.json").unlink()
        with ThreadPoolExecutor(max_workers=3) as workers:
            results = list(workers.map(lambda _: client.post(URL, json=ORDER).json(), range(6)))
    assert all(result["model_run_id"] == "champ" for result in results)
    ids = {result["request_id"] for result in results}
    assert len(ids) == 6
    assert {event["request_id"] for event in events(root)} == ids
    assert {p.stem[4:] for p in root.glob("predictions/ds=*/api-*.parquet")} == ids


def test_check_api_compares_the_saved_batch_in_process(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    score_day(settings, DAY, Path(settings.training.models_dir))
    monkeypatch.setattr(check_api, "load_settings", lambda: settings)
    monkeypatch.setattr(sys, "argv", ["check_api.py"])
    with TestClient(api.create_app(settings)) as client:

        def local_request(request: Request, timeout: int) -> io.BytesIO:
            assert request.full_url == f"http://127.0.0.1:8000{URL}"
            response = client.post(URL, content=request.data, headers=dict(request.header_items()))
            return io.BytesIO(response.content)

        monkeypatch.setattr(check_api, "urlopen", local_request)
        check_api.main()
        assert "PASS ds=2018-08-20 model=champ" in capsys.readouterr().out
        monkeypatch.setattr(LogRegModel, "score", lambda *_: np.array([0.0]))
        with pytest.raises(SystemExit, match="probability differs"):
            check_api.main()


def test_load_client_accepts_real_api_responses_in_process(settings: Settings) -> None:
    root = Path(settings.paths.data_root)
    score_day(settings, DAY, Path(settings.training.models_dir))
    orders, _ = load_test.load_batch(root, DAY)

    async def check() -> None:
        transport = httpx2.ASGITransport(app=api.create_app(settings))
        async with httpx2.AsyncClient(base_url=load_test.BASE_URL, transport=transport) as client:
            warmup, samples, summary = await load_test.run_level(client, orders, 2, 3)
        assert summary.outcomes == {"match": 3}
        assert {s.request_id for s in warmup + samples} == {e["request_id"] for e in events(root)}

    asyncio.run(check())
