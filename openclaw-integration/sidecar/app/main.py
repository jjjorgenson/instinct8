from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI

from app.config import settings
from app.middleware.error_handler import register_exception_handlers
from app.middleware.logging_mw import JSONLoggingMiddleware, build_log_entry, configure_logging
from app.middleware.request_id import RequestIDMiddleware
from app.routes import compress, health, metrics
from app.services.anthropic_summarizer import AnthropicSummarizer
from app.services.strategy_f import StrategyF
from app.services.strategy_h import SelectiveSalienceStrategy
from app.services.strategy_router import StrategyRouter


@asynccontextmanager
async def lifespan(_: FastAPI):
    lifecycle_logger = logging.getLogger("sidecar.lifecycle")
    lifecycle_logger.info(
        build_log_entry(level="INFO", event="service_startup", service=settings.service_name)
    )
    yield
    lifecycle_logger.info(
        build_log_entry(level="INFO", event="service_shutdown", service=settings.service_name)
    )


def create_app() -> FastAPI:
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.service_name,
        version=settings.version,
        lifespan=lifespan,
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(JSONLoggingMiddleware)
    register_exception_handlers(app)

    strategy_router = _build_strategy_router()
    compress.set_strategy_router(strategy_router)

    app.include_router(health.router)
    app.include_router(compress.router)
    app.include_router(metrics.router, tags=["metrics"])
    return app


def _build_strategy_router() -> StrategyRouter:
    summarizer = AnthropicSummarizer(
        api_key=settings.anthropic_api_key or "missing-api-key",
        extraction_model=settings.anthropic_extraction_model,
        compression_model=settings.anthropic_compression_model
    )
    
    strategy_f = StrategyF(summarizer=summarizer, keep_recent_turns=settings.keep_recent_turns)
    
    strategy_h = SelectiveSalienceStrategy(
        summarizer=summarizer,
        similarity_threshold=settings.similarity_threshold,
        keep_recent_turns=settings.keep_recent_turns
    )
    
    return StrategyRouter(
        strategy_f=strategy_f,
        strategy_h=strategy_h,
        strategy_h_timeout=settings.strategy_h_timeout
    )


app = create_app()
