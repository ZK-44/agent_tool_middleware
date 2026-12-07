"""Human-in-the-Loop (HITL) approval workflow HTTP endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from tool_governance.core.guardrail import HITLApprovalRequest, HITLManager

router = APIRouter(prefix="/api/v1/hitl", tags=["hitl"])


def _get_hitl(request: Request) -> HITLManager:
    mgr = getattr(request.app.state, "hitl_manager", None)
    if mgr is None:
        raise HTTPException(status_code=503, detail="HITL manager not initialized")
    return mgr


class HITLReviewRequest(BaseModel):
    reviewer: str = Field(default="operator", min_length=1)
    note: str = Field(default="")


@router.get("/pending", response_model=list[HITLApprovalRequest])
async def list_pending_hitl(
    request: Request,
    session_id: str | None = Query(default=None),
) -> list[HITLApprovalRequest]:
    return _get_hitl(request).list_pending(session_id=session_id)


@router.get("/{token}", response_model=HITLApprovalRequest)
async def get_hitl_request(token: str, request: Request) -> HITLApprovalRequest:
    req = _get_hitl(request).get(token)
    if req is None:
        raise HTTPException(status_code=404, detail=f"HITL token '{token}' not found")
    return req


@router.post("/{token}/approve", response_model=HITLApprovalRequest)
async def approve_hitl_request(
    token: str, body: HITLReviewRequest, request: Request
) -> HITLApprovalRequest:
    try:
        return _get_hitl(request).approve(token, reviewer=body.reviewer, note=body.note)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/{token}/reject", response_model=HITLApprovalRequest)
async def reject_hitl_request(
    token: str, body: HITLReviewRequest, request: Request
) -> HITLApprovalRequest:
    try:
        return _get_hitl(request).reject(token, reviewer=body.reviewer, note=body.note)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
