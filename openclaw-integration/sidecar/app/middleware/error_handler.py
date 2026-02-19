import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.middleware.logging_mw import build_log_entry

logger = logging.getLogger("sidecar.error")


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = getattr(request.state, "request_id", None)

        logger.error(
            build_log_entry(
                level="ERROR",
                event="unhandled_exception",
                request_id=request_id,
                exception_type=type(exc).__name__,
                method=request.method,
                path=request.url.path,
            )
        )

        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "message": "An unexpected error occurred.",
                "request_id": request_id,
            },
        )
