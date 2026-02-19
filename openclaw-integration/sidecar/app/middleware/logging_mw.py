import json
import logging
import sys
import time
from datetime import datetime, timezone
from typing import Optional

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response


def iso8601_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def build_log_entry(
    *,
    level: str,
    event: str,
    request_id: Optional[str] = None,
    **fields: object,
) -> str:
    payload = {
        "timestamp": iso8601_now(),
        "level": level.upper(),
        "event": event,
        "request_id": request_id,
    }
    payload.update(fields)
    return json.dumps(payload, default=str)


def configure_logging(level: str) -> None:
    resolved_level = (level or "INFO").upper()
    root_logger = logging.getLogger()

    # Replace default handlers so stdout always receives JSON log lines.
    root_logger.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger.addHandler(handler)
    root_logger.setLevel(resolved_level)


class JSONLoggingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self.logger = logging.getLogger("sidecar.http")

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        started_at = time.perf_counter()
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            self.logger.info(
                build_log_entry(
                    level="INFO",
                    event="http_request_complete",
                    request_id=getattr(request.state, "request_id", None),
                    method=request.method,
                    path=request.url.path,
                    status_code=status_code,
                    latency_ms=round((time.perf_counter() - started_at) * 1000, 2),
                )
            )
