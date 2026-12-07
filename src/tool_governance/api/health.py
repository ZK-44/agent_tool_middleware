"""Health and readiness probe endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Request

from tool_governance import __version__

router = APIRouter(tags=["health"])


@router.get("/health")
async def health_check(request: Request) -> dict[str, object]:
    """Liveness and readiness probe."""
    store = getattr(request.app.state, "tool_store", None)
    tool_count = store.count() if store is not None else 0
    return {
        "status": "ok",
        "version": __version__,
        "registered_tools": tool_count,
    }
