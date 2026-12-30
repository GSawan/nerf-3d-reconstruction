"""Opt-in, single-origin visitor preview. Keep local jobs outside visitor namespaces."""
from contextvars import ContextVar
from hashlib import sha256
import re
import secrets

from fastapi.responses import JSONResponse

_namespace = ContextVar("visitor_namespace", default="")


def owns(job_id: str) -> bool:
    return job_id.startswith("job_" + _namespace.get())


def scoped(token: str) -> str:
    return _namespace.get() + token


async def visitor(request, call_next, origin):
    # Only the studio reverse proxy should reach this loopback API.
    if request.headers.get("origin", origin) != origin or request.headers.get("sec-fetch-site") == "cross-site":
        return JSONResponse({"detail": "Use the studio website."}, 403)
    if request.method not in ("GET", "HEAD") and request.headers.get("origin") != origin:
        return JSONResponse({"detail": "Missing studio origin."}, 403)
    if request.url.path.rstrip("/") == "/api/jobs" and request.method != "GET":
        return JSONResponse({"detail": "Use the batched upload route."}, 405)
    secure = origin.startswith("https://")
    key = "__Host-neo3d" if secure else "neo3d_preview"
    value = request.cookies.get(key, "")
    fresh = not re.fullmatch("[a-f0-9]{64}", value)
    if fresh:
        value = secrets.token_hex(32)
        if request.method not in ("GET", "HEAD"):
            return JSONResponse({"detail": "Reload the studio to begin a session."}, 403)
    scope = _namespace.set(sha256(value.encode()).hexdigest()[:24] + "_")
    try:
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "private, no-store"
        if fresh and request.url.path == "/api/device":
            response.set_cookie(key, value, httponly=True, secure=secure, samesite="strict", path="/")
        return response
    finally:
        _namespace.reset(scope)
