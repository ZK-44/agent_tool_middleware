"""Human-in-the-Loop (HITL) approval state machine for Tier 2 high-risk actions."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from tool_governance.core.session.manager import SessionManager
from tool_governance.core.session.sanitizer import sanitize_args
from tool_governance.infra.logging import AuditLogger, get_audit_logger


class HITLStatus(StrEnum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class HITLApprovalRequest(BaseModel):
    """Represents a suspended high-risk tool call awaiting human confirmation."""

    token: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)
    tool_id: str = Field(..., min_length=1)
    original_intent: str = Field(..., min_length=1)
    sanitized_args: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(..., min_length=1)
    status: HITLStatus = Field(default=HITLStatus.PENDING)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    resolved_at: datetime | None = Field(default=None)
    reviewer: str | None = Field(default=None)
    review_note: str | None = Field(default=None)


class HITLManager:
    """Manages pending, approved, and rejected HITL confirmation tokens."""

    def __init__(
        self,
        *,
        session_manager: SessionManager,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._sessions = session_manager
        self._audit = audit_logger or get_audit_logger()
        self._requests: dict[str, HITLApprovalRequest] = {}

    def create_request(
        self,
        *,
        session_id: str,
        tool_id: str,
        original_intent: str,
        raw_args: dict[str, Any],
        reason: str,
    ) -> HITLApprovalRequest:
        """Suspend a high-risk call and issue an approval token."""
        token = f"hitl_{uuid.uuid4().hex[:16]}"
        safe_args = sanitize_args(raw_args)
        req = HITLApprovalRequest(
            token=token,
            session_id=session_id,
            tool_id=tool_id,
            original_intent=original_intent,
            sanitized_args=safe_args,
            reason=reason,
        )
        self._requests[token] = req

        self._sessions.record_action(
            session_id,
            tool_name=tool_id,
            raw_args=raw_args,
            status="pending_hitl",
            controlled_note=f"token={token}; {reason}",
        )
        self._audit.emit(
            "hitl_requested",
            token=token,
            session_id=session_id,
            tool_id=tool_id,
        )
        return req

    def get(self, token: str) -> HITLApprovalRequest | None:
        return self._requests.get(token)

    def list_pending(self, *, session_id: str | None = None) -> list[HITLApprovalRequest]:
        items = [req for req in self._requests.values() if req.status == HITLStatus.PENDING]
        if session_id is not None:
            items = [req for req in items if req.session_id == session_id]
        return items

    def approve(
        self, token: str, *, reviewer: str = "operator", note: str = ""
    ) -> HITLApprovalRequest:
        """Transition a PENDING request to APPROVED so execution may resume."""
        req = self._require_pending(token)
        req.status = HITLStatus.APPROVED
        req.resolved_at = datetime.now(UTC)
        req.reviewer = reviewer
        req.review_note = note or None

        self._sessions.record_action(
            req.session_id,
            tool_name=req.tool_id,
            raw_args=req.sanitized_args,
            status="hitl_approved",
            controlled_note=f"token={token}; reviewer={reviewer}",
        )
        self._audit.emit(
            "hitl_approved",
            token=token,
            session_id=req.session_id,
            tool_id=req.tool_id,
            reviewer=reviewer,
        )
        return req

    def reject(
        self, token: str, *, reviewer: str = "operator", note: str = ""
    ) -> HITLApprovalRequest:
        """Transition a PENDING request to REJECTED to terminate the risky path."""
        req = self._require_pending(token)
        req.status = HITLStatus.REJECTED
        req.resolved_at = datetime.now(UTC)
        req.reviewer = reviewer
        req.review_note = note or None

        self._sessions.record_action(
            req.session_id,
            tool_name=req.tool_id,
            raw_args=req.sanitized_args,
            status="hitl_rejected",
            controlled_note=f"token={token}; reviewer={reviewer}; {note}".strip(),
        )
        self._audit.emit(
            "hitl_rejected",
            token=token,
            session_id=req.session_id,
            tool_id=req.tool_id,
            reviewer=reviewer,
        )
        return req

    def _require_pending(self, token: str) -> HITLApprovalRequest:
        req = self._requests.get(token)
        if req is None:
            raise KeyError(f"HITL approval token '{token}' not found")
        if req.status != HITLStatus.PENDING:
            raise ValueError(f"HITL token '{token}' is already finalized with status '{req.status}'")
        return req
