"""
HTTP middleware for request correlation, latency profiling, and access logging.
"""
from __future__ import annotations

import logging
import time
from typing import Callable
import uuid
from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from src.observability.collector import TelemetryCollector, get_telemetry_collector
from src.observability.logging import (
    reset_current_request_id,
    set_current_request_id,
)

logger = logging.getLogger("src.api.access")

REQUEST_ID_HEADER = "X-Request-ID"
PROCESS_TIME_HEADER = "X-Process-Time"


def _get_route_label(request: Request) -> str:
    """
    Resolve the matched route template (e.g. '/repos/{owner}/{repo}') for
    low-cardinality metrics and structured logs. Falls back to 'unmatched'.
    """
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str) and route_path.strip():
        return route_path.strip()
    return "unmatched"


class RequestTracingMiddleware(BaseHTTPMiddleware):
    """
    Middleware that manages request correlation IDs, monotonic process timing,
    HTTP request telemetry collection, contextual request-scoped logging, and
    graceful unhandled exception handling.
    """

    def __init__(self, app: ASGIApp, collector: TelemetryCollector | None = None) -> None:
        super().__init__(app)
        self._collector = collector

    def _resolve_collector(self, request: Request) -> TelemetryCollector:
        if self._collector is not None:
            return self._collector
        app = request.scope.get("app")
        overrides = getattr(app, "dependency_overrides", None)
        if isinstance(overrides, dict):
            from src.api.dependencies import get_telemetry

            override = overrides.get(get_telemetry)
            if callable(override):
                return override()
        return get_telemetry_collector()

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        raw_req_id = request.headers.get(REQUEST_ID_HEADER)
        if raw_req_id and raw_req_id.strip():
            request_id = raw_req_id.strip()
        else:
            request_id = uuid.uuid4().hex

        # Store on request state for dependency or endpoint access
        request.state.request_id = request_id

        # Bind contextvar for downstream log records
        token = set_current_request_id(request_id)
        collector = self._resolve_collector(request)
        collector.increment_http_in_flight()
        start_time = time.perf_counter()

        client_host = request.client.host if request.client else "unknown"
        request_extra = {
            "http_method": request.method,
            "http_path": request.url.path,
            "client_ip": client_host,
        }
        logger.info(
            f"Incoming request {request.method} {request.url.path} from {client_host}",
            extra=request_extra,
        )

        try:
            try:
                response = await call_next(request)
            except Exception as exc:
                duration_ms = (time.perf_counter() - start_time) * 1000.0
                route_label = _get_route_label(request)
                logger.error(
                    f"Unhandled exception during {request.method} {request.url.path} "
                    f"after {duration_ms:.2f}ms: {exc}",
                    exc_info=True,
                    extra={
                        **request_extra,
                        "http_route": route_label,
                        "status_code": 500,
                        "duration_ms": round(duration_ms, 2),
                    },
                )
                response = JSONResponse(
                    status_code=500,
                    content={
                        "detail": "Internal server error",
                        "request_id": request_id,
                    },
                )

            duration_ms = (time.perf_counter() - start_time) * 1000.0
            route_label = _get_route_label(request)
            collector.record_http_request(
                method=request.method,
                route=route_label,
                status_code=response.status_code,
                duration_ms=duration_ms,
            )

            response.headers[REQUEST_ID_HEADER] = request_id
            response.headers[PROCESS_TIME_HEADER] = f"{duration_ms:.2f}ms"

            logger.info(
                f"Completed {request.method} {request.url.path} -> {response.status_code} "
                f"in {duration_ms:.2f}ms",
                extra={
                    **request_extra,
                    "http_route": route_label,
                    "status_code": response.status_code,
                    "duration_ms": round(duration_ms, 2),
                },
            )

            return response
        finally:
            collector.decrement_http_in_flight()
            reset_current_request_id(token)
