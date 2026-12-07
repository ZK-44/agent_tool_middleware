"""Session intent anchoring (I_0) and sanitized trace (H_{1:k-1}) HTTP endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from tool_governance.core.session import SessionManager
from tool_governance.models.session import ActionTraceEntry, SessionGovernanceContext

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])


def _get_sessions(request: Request) -> SessionManager:
    mgr = getattr(request.app.state, "session_manager", None)
    if mgr is None:
        raise HTTPException(status_code=503, detail="Session manager not initialized")
    return mgr


class CreateSessionRequest(BaseModel):
    original_intent: str = Field(..., min_length=1)
    session_id: str | None = Field(default=None)


class RecordTraceRequest(BaseModel):
    tool_name: str = Field(..., min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    status: str = Field(default="executed")
    raw_output: Any = Field(default=None)


@router.post("", response_model=SessionGovernanceContext)
async def create_session(body: CreateSessionRequest, request: Request) -> SessionGovernanceContext:
    mgr = _get_sessions(request)
    try:
        return mgr.create_session(body.original_intent, session_id=body.session_id)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/{session_id}", response_model=SessionGovernanceContext)
async def get_session(session_id: str, request: Request) -> SessionGovernanceContext:
    ctx = _get_sessions(request).get_session(session_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return ctx


@router.post("/{session_id}/trace", response_model=ActionTraceEntry)
async def record_session_trace(
    session_id: str, body: RecordTraceRequest, request: Request
) -> ActionTraceEntry:
    mgr = _get_sessions(request)
    try:
        return mgr.record_action(
            session_id,
            tool_name=body.tool_name,
            raw_args=body.args,
            status=body.status,
            raw_output=body.raw_output,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
