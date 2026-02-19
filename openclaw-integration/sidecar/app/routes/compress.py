import logging
import time
import uuid
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import ValidationError

from app.middleware.logging_mw import build_log_entry
from app.models import CompressionRequest, CompressionResponse, Turn
from app.services.strategy_router import StrategyRouter
from app.metrics import (
    compression_requests_total,
    compression_latency_seconds,
    compression_ratio as compression_ratio_metric,
)

logger = logging.getLogger("sidecar.compress")
router = APIRouter()

_strategy_router: Optional[StrategyRouter] = None


def set_strategy_router(strategy_router: StrategyRouter) -> None:
    global _strategy_router
    _strategy_router = strategy_router


def get_strategy_router() -> StrategyRouter:
    if _strategy_router is None:
        raise RuntimeError("Strategy router not wired")
    return _strategy_router


@router.post("/compress", response_model=CompressionResponse)
async def compress_context(
    http_request: Request,
    strategy_router: StrategyRouter = Depends(get_strategy_router),
) -> CompressionResponse:
    request_id = str(uuid.uuid4())
    started_at = time.perf_counter()

    try:
        try:
            payload = await http_request.json()
        except Exception as exc:
            logger.warning(
                build_log_entry(
                    level="WARNING",
                    event="compression_validation_error",
                    request_id=request_id,
                    error="Invalid JSON payload",
                )
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "request_id": request_id,
                    "error": "validation_error",
                    "fields": [
                        {
                            "loc": ["body"],
                            "msg": "Invalid JSON payload",
                            "type": "value_error.jsondecode",
                        }
                    ],
                },
            ) from exc

        try:
            request = CompressionRequest.model_validate(payload)
        except ValidationError as exc:
            logger.warning(
                build_log_entry(
                    level="WARNING",
                    event="compression_validation_error",
                    request_id=request_id,
                    errors=exc.errors(),
                )
            )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={
                    "request_id": request_id,
                    "error": "validation_error",
                    "fields": exc.errors(),
                },
            ) from exc

        context_dicts = [turn.model_dump() for turn in request.context]

        logger.info(
            build_log_entry(
                level="INFO",
                event="compression_request",
                request_id=request_id,
                strategy=request.strategy,
                tokens=sum(len(turn.content.split()) for turn in request.context),
            )
        )

        result: dict[str, Any] = strategy_router.compress(
            context=context_dicts,
            goal=request.goal,
            constraints=request.constraints,
            strategy_name=request.strategy,
            request_id=request_id,
            keep_recent_turns=request.keep_recent_turns,
        )

        latency_ms = int((time.perf_counter() - started_at) * 1000)

        response = CompressionResponse(
            compressed_context=[Turn.model_validate(turn) for turn in result["compressed_context"]],
            original_tokens=result["original_tokens"],
            compressed_tokens=result["compressed_tokens"],
            compression_ratio=result["compression_ratio"],
            latency_ms=latency_ms,
            strategy=result["strategy_used"],
            model=result["model"],
            metadata=result.get("metadata"),
        )

        # Record success metrics
        latency_seconds = time.perf_counter() - started_at
        compression_latency_seconds.labels(strategy=response.strategy).observe(latency_seconds)
        compression_ratio_metric.labels(strategy=response.strategy).observe(response.compression_ratio)
        compression_requests_total.labels(strategy=response.strategy, status="success").inc()

        logger.info(
            build_log_entry(
                level="INFO",
                event="compression_success",
                request_id=request_id,
                latency_ms=latency_ms,
                ratio=response.compression_ratio,
            )
        )

        return response

    except HTTPException:
        raise

    except ValueError as exc:
        # Record failure metrics
        try:
            compression_requests_total.labels(strategy=request.strategy, status="failure").inc()
        except Exception:
            pass  # If request wasn't parsed, skip metrics
        
        logger.error(
            build_log_entry(
                level="ERROR",
                event="compression_error",
                request_id=request_id,
                error=str(exc),
            )
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"request_id": request_id, "error": str(exc)},
        ) from exc

    except Exception as exc:
        # Record failure metrics
        try:
            compression_requests_total.labels(strategy=request.strategy, status="failure").inc()
        except Exception:
            pass  # If request wasn't parsed, skip metrics
        
        logger.error(
            build_log_entry(
                level="ERROR",
                event="compression_error",
                request_id=request_id,
                error=str(exc),
            ),
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"request_id": request_id, "error": str(exc)},
        ) from exc
