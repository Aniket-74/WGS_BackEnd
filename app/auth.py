"""
==============================================================================
  API Key Authentication Middleware
==============================================================================
  Protects API endpoints by requiring a valid API key in the
  X-API-Key header. Public endpoints (health, docs) are excluded.
==============================================================================
"""

import logging
from fastapi import Request, HTTPException, Security
from fastapi.security import APIKeyHeader
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

# ── Header-based API key scheme ──────────────────────────────────────────

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

# Paths that never require authentication
PUBLIC_PATHS = {
    "/",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/api/health",
}

# Path prefixes that are public
PUBLIC_PREFIXES = (
    "/docs",
    "/redoc",
)


class APIKeyMiddleware(BaseHTTPMiddleware):
    """
    Middleware that validates every incoming request against a set
    of valid API keys. Requests to public endpoints are allowed
    through without a key.

    Usage in main.py:
        from app.auth import APIKeyMiddleware
        app.add_middleware(APIKeyMiddleware, api_keys=["your-key-here"])
    """

    def __init__(self, app, api_keys: list[str] | None = None):
        super().__init__(app)
        self.api_keys = set(api_keys or [])
        self.enabled = bool(self.api_keys)
        if self.enabled:
            logger.info(f"  API Key auth enabled ({len(self.api_keys)} key(s) loaded)")
        else:
            logger.warning("  API Key auth DISABLED — no keys configured")

    async def dispatch(self, request: Request, call_next):
        # Skip auth if no keys are configured
        if not self.enabled:
            return await call_next(request)

        # Skip auth for public endpoints
        path = request.url.path
        if path in PUBLIC_PATHS or path.startswith(PUBLIC_PREFIXES):
            return await call_next(request)

        # Skip preflight CORS requests
        if request.method == "OPTIONS":
            return await call_next(request)

        # Validate API key
        api_key = request.headers.get("X-API-Key")
        if not api_key:
            return JSONResponse(
                status_code=401,
                content={
                    "success": False,
                    "error": "Missing API key",
                    "detail": "Include your API key in the X-API-Key header.",
                },
            )

        if api_key not in self.api_keys:
            logger.warning(f"Invalid API key attempt from {request.client.host}")
            return JSONResponse(
                status_code=403,
                content={
                    "success": False,
                    "error": "Invalid API key",
                    "detail": "The provided API key is not valid.",
                },
            )

        return await call_next(request)


# ── Dependency for route-level auth (optional use) ───────────────────────

async def require_api_key(
    api_key: str = Security(API_KEY_HEADER),
) -> str:
    """
    FastAPI dependency that can be added to individual routes
    instead of the global middleware.

    Usage:
        @router.get("/protected", dependencies=[Depends(require_api_key)])
    """
    from app.config import get_settings
    settings = get_settings()

    if not settings.API_KEYS:
        return "no-auth"

    if not api_key:
        raise HTTPException(status_code=401, detail="Missing API key.")

    if api_key not in settings.API_KEYS:
        raise HTTPException(status_code=403, detail="Invalid API key.")

    return api_key
