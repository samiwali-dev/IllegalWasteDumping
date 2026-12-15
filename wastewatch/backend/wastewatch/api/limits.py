"""Request-size limits per route (the site is public: no unbounded uploads)."""
from __future__ import annotations

from starlette.types import ASGIApp, Receive, Scope, Send

MB = 1024 * 1024
LIMITS = {
    "/api/analyze": 200 * MB,
    "/api/analyses": 500 * MB,
    "/api/classify-waste": 25 * MB,
}
DEFAULT_LIMIT = 1 * MB


class BodyLimit:
    """Rejects requests whose declared or streamed body exceeds the route's limit (HTTP 413)."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS"):
            return await self.app(scope, receive, send)
        limit = LIMITS.get(scope["path"], DEFAULT_LIMIT)
        headers = dict(scope.get("headers") or [])
        declared = headers.get(b"content-length")
        if declared is not None and (not declared.isdigit() or int(declared) > limit):
            return await _too_large(send, limit)
        seen = 0

        async def limited_receive():
            nonlocal seen
            message = await receive()
            if message["type"] == "http.request":
                seen += len(message.get("body", b""))
                if seen > limit:
                    raise _TooLarge()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _TooLarge:
            await _too_large(send, limit)


class _TooLarge(Exception):
    pass


async def _too_large(send: Send, limit: int):
    body = f'{{"error": "Request too large (max {limit // MB} MB)."}}'.encode()
    await send({"type": "http.response.start", "status": 413,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})
