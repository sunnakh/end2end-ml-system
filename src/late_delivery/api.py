"""Single-order inference for the local handoff replay."""

from __future__ import annotations

import math
import os
import time
from datetime import UTC, date, datetime
from pathlib import Path
from pickle import UnpicklingError
from typing import Literal
from uuid import uuid4

import fsspec
import polars as pl
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fsspec.implementations.local import LocalFileSystem
from lightgbm.basic import LightGBMError
from polars.exceptions import PolarsError
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.middleware.base import RequestResponseEndpoint

from late_delivery.config import Settings, load_settings
from late_delivery.features import HANDOFF
from late_delivery.modeling.gate import read_champion
from late_delivery.modeling.inference import Scorer, load_scorer
from late_delivery.modeling.models import RuleBaseline
from late_delivery.platform.logs import log_event, run_log
from late_delivery.platform.storage import read_partition, write_local_partition

# Incompatible artifacts can fail when restored or on their first prediction.
_MODEL_ERRORS = (
    OSError,
    ValueError,
    TypeError,
    AttributeError,
    RuntimeError,
    LightGBMError,
)


class Handoff(BaseModel):
    """Identify an order by its ID and the day it was handed to the carrier."""

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(min_length=1, max_length=128, pattern=r"^\S+$")
    ds: date

    @field_validator("ds", mode="before")
    @classmethod
    def calendar_date(cls, value: object) -> date:
        """Accept a calendar date or YYYY-MM-DD string and reject timestamps."""
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        if isinstance(value, str) and len(value) == 10:
            parsed = date.fromisoformat(value)
            if parsed.isoformat() == value:
                return parsed
        raise ValueError("expected YYYY-MM-DD")


class Prediction(Handoff):
    """Return the champion probability or the fallback rule flag with its trace."""

    request_id: str
    model_run_id: str
    model_commit: str | None
    snapshot_hash: str | None
    score: float | None = Field(ge=0, le=1)
    fallback_used: bool
    rule_flagged: bool | None
    served_at: datetime


class Health(BaseModel):
    """Report the scoring mode and model loaded by this worker."""

    mode: Literal["champion", "rule"]
    model_run_id: str


class Error(BaseModel):
    """Describe a failed request without exposing order data."""

    detail: str


def _load_champion(models_dir: Path) -> tuple[Scorer | None, str | None]:
    """Keep rule scoring available when the local model cannot be loaded."""
    try:
        champion = read_champion(models_dir)
        if champion is None:
            raise FileNotFoundError("no champion")
        return load_scorer(models_dir, champion), None
    except (*_MODEL_ERRORS, UnpicklingError, EOFError, ImportError, IndexError) as exc:
        return None, type(exc).__name__


def _lookup(root: str, handoff: Handoff) -> pl.DataFrame:
    features = read_partition(root, "gold", "scoring", handoff.ds)
    if features.schema.get("order_id") != pl.String:
        raise ValueError("invalid order ID column")
    row = features.filter(pl.col("order_id") == handoff.order_id)
    if row.is_empty():
        raise HTTPException(404, "Order not found on this handoff day")
    if row.height != 1 or row[HANDOFF].dt.date().item() != handoff.ds:
        raise ValueError("ambiguous or mispartitioned handoff")
    return row


def _predict(
    request: Request, handoff: Handoff, row: pl.DataFrame, scorer: Scorer | None
) -> Prediction:
    score = None
    flagged = None
    if scorer is not None:
        try:
            score = float(scorer.score(row)[0])
        except (
            *_MODEL_ERRORS,
            ArithmeticError,
            LookupError,
            AssertionError,
            PolarsError,
        ) as exc:
            # Only the model boundary may degrade to the rule. Never log feature values.
            request.state.error_type = type(exc).__name__
            scorer = None
    if scorer is None:
        ranking = float(RuleBaseline().score(row)[0])
        # The rule uses -inf for unflagged orders. Even negative excess can be flagged.
        if not math.isfinite(ranking) and ranking != -math.inf:
            raise ValueError("invalid rule result")
        flagged = ranking != -math.inf
    return Prediction(
        order_id=handoff.order_id,
        ds=handoff.ds,
        request_id=request.state.request_id,
        model_run_id=scorer.champion.run_id if scorer else "rule",
        model_commit=scorer.commit if scorer else None,
        snapshot_hash=scorer.snapshot if scorer else None,
        score=score,
        fallback_used=scorer is None,
        rule_flagged=flagged,
        served_at=datetime.now(UTC),
    )


def _publish(root: str, result: Prediction) -> None:
    row = pl.DataFrame(
        {**result.model_dump(), "rank": None, "contacted": None, "source": "api"},
        schema_overrides={
            "score": pl.Float64,
            "rank": pl.UInt32,
            "contacted": pl.Boolean,
            "rule_flagged": pl.Boolean,
            "model_commit": pl.String,
            "snapshot_hash": pl.String,
        },
    )
    row = row.select(
        "order_id",
        "ds",
        "model_run_id",
        "model_commit",
        "snapshot_hash",
        "score",
        "rank",
        "contacted",
        "fallback_used",
        "source",
        "request_id",
        "served_at",
        "rule_flagged",
    )
    write_local_partition(
        row,
        f"{root}/predictions/ds={result.ds}",
        ["request_id"],
        filename=f"api-{result.request_id}.parquet",
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Pin one trusted local champion per worker until the next restart."""
    settings = settings or load_settings()
    fs, root = fsspec.core.url_to_fs(settings.paths.data_root)
    if not isinstance(fs, LocalFileSystem):
        raise ValueError("online scoring requires a local data root")
    run_id = uuid4().hex
    log_path = f"{root}/manifests/serving/{run_id}.log.jsonl"
    secret = os.environ.get(settings.pii.salt_env, "")
    app = FastAPI(title="Late delivery risk", version="1")
    scorer, load_error = _load_champion(Path(settings.training.models_dir))

    @app.get("/health")
    def health() -> Health:
        if scorer is None:
            return Health(mode="rule", model_run_id="rule")
        return Health(mode="champion", model_run_id=scorer.champion.run_id)

    @app.middleware("http")
    async def trace(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path != "/v1/predictions":
            return await call_next(request)
        started = time.perf_counter()
        request_id = uuid4().hex
        request.state.request_id = request_id
        with run_log(log_path, component="serving", run_id=run_id, secret=secret):
            response = await call_next(request)
            response.headers["X-Request-ID"] = request_id
            result: Prediction | None = getattr(request.state, "result", None)
            log_event(
                "prediction_request",
                request_id=request_id,
                status=response.status_code,
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
                model_run_id=result.model_run_id if result else None,
                fallback_used=result.fallback_used if result else False,
                error_type=getattr(request.state, "error_type", None),
            )
            return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        request.state.error_type = type(exc).__name__
        return JSONResponse(
            status_code=422, content={"detail": "Expected order_id and ds (YYYY-MM-DD)"}
        )

    @app.post(
        "/v1/predictions",
        responses={code: {"model": Error} for code in (404, 422, 503)},
    )
    def predict(handoff: Handoff, request: Request) -> Prediction:
        if scorer is not None:
            try:
                scorer.check_date(handoff.ds)
            except ValueError as exc:
                request.state.error_type = "BeforeRefitCutoff"
                raise HTTPException(422, "Handoff precedes the model cutoff") from exc
        try:
            row = _lookup(root, handoff)
            request.state.error_type = load_error
            result = _predict(request, handoff, row, scorer)
            _publish(root, result)
        except HTTPException:
            request.state.error_type = "OrderNotFound"
            raise
        except (OSError, ValueError, TypeError, PolarsError) as exc:
            request.state.error_type = type(exc).__name__
            raise HTTPException(503, "Prediction unavailable") from exc
        request.state.result = result
        return result

    return app
