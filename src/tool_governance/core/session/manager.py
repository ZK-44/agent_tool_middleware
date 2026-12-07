"""Session lifecycle manager maintaining read-only intent I_0 and sanitized trace H_{1:k-1}."""

from __future__ import annotations

import uuid
from typing import Any

from tool_governance.core.session.sanitizer import sanitize_args, summarize_tool_outcome
from tool_governance.infra.logging import AuditLogger, get_audit_logger
from tool_governance.models.session import ActionTraceEntry, SessionGovernanceContext, ToolAliasMap


class SessionManager:
    """In-memory session governance store with strict I_0 immutability."""

    def __init__(self, audit_logger: AuditLogger | None = None) -> None:
        self._sessions: dict[str, SessionGovernanceContext] = {}
        self._audit = audit_logger or get_audit_logger()

    def create_session(
        self, original_intent: str, *, session_id: str | None = None
    ) -> SessionGovernanceContext:
        """Create a new governance session and lock original_intent (I_0) as read-only."""
        sid = session_id or f"sess_{uuid.uuid4().hex[:12]}"
        if sid in self._sessions:
            raise ValueError(f"Session '{sid}' already exists; original_intent I_0 cannot be overwritten")

        ctx = SessionGovernanceContext(session_id=sid, original_intent=original_intent)
        self._sessions[sid] = ctx
        self._audit.emit("session_created", session_id=sid, intent_len=len(original_intent))
        return ctx

    def get_session(self, session_id: str) -> SessionGovernanceContext | None:
        return self._sessions.get(session_id)

    def require_session(self, session_id: str) -> SessionGovernanceContext:
        ctx = self._sessions.get(session_id)
        if ctx is None:
            raise KeyError(f"Session '{session_id}' not found")
        return ctx

    def update_alias_map(self, session_id: str, alias_map: ToolAliasMap) -> SessionGovernanceContext:
        ctx = self.require_session(session_id)
        for alias, real_name in alias_map.alias_to_real.items():
            ctx.alias_map.register(alias, real_name)
        return ctx

    def record_action(
        self,
        session_id: str,
        *,
        tool_name: str,
        raw_args: dict[str, Any],
        status: str,
        raw_output: Any = None,
        controlled_note: str | None = None,
    ) -> ActionTraceEntry:
        """Append a strictly sanitized action record to H_{1:k-1} without raw untrusted outputs."""
        ctx = self.require_session(session_id)
        safe_args = sanitize_args(raw_args)
        summary = summarize_tool_outcome(
            tool_name=tool_name,
            status=status,
            raw_output=raw_output,
            controlled_note=controlled_note,
        )
        entry = ctx.append_trace(
            tool_name=tool_name,
            sanitized_args=safe_args,
            status=status,
            state_summary=summary,
        )
        self._audit.emit(
            "session_trace_recorded",
            session_id=session_id,
            step=entry.step,
            tool_name=tool_name,
            status=status,
        )
        return entry

    def delete_session(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def list_sessions(self) -> list[SessionGovernanceContext]:
        return list(self._sessions.values())
