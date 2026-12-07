"""Session governance context: immutable user intent anchor I_0 and sanitized trace H."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ActionTraceEntry(BaseModel):
    """Sanitized single-step action summary in H_{1:k-1}.

    Strictly excludes raw untrusted tool output payloads (e.g., webpage bodies, emails)
    to maintain control-data separation for the Trajectory Judge.
    """

    model_config = ConfigDict(frozen=True)

    step: int = Field(..., ge=1)
    tool_name: str = Field(..., min_length=1)
    sanitized_args: dict[str, Any] = Field(default_factory=dict)
    status: str = Field(..., description="e.g. executed / denied / failed / pending_hitl")
    state_summary: str = Field(
        default="",
        max_length=512,
        description="Controlled short summary of state transition without untrusted payload",
    )
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ToolAliasMap(BaseModel):
    """Bidirectional mapping between anonymized placeholders (func_a1) and real tool names."""

    alias_to_real: dict[str, str] = Field(default_factory=dict)
    real_to_alias: dict[str, str] = Field(default_factory=dict)

    def register(self, alias: str, real_name: str) -> None:
        self.alias_to_real[alias] = real_name
        self.real_to_alias[real_name] = alias

    def resolve_real(self, alias: str) -> str | None:
        return self.alias_to_real.get(alias)

    def resolve_alias(self, real_name: str) -> str | None:
        return self.real_to_alias.get(real_name)


class SessionGovernanceContext(BaseModel):
    """Governance state for one agent session.

    `original_intent` (I_0) is anchored at creation time and cannot be mutated afterwards.
    """

    session_id: str = Field(..., min_length=1)
    original_intent: str = Field(..., min_length=1, frozen=True, description="Read-only anchor I_0")
    trace: list[ActionTraceEntry] = Field(default_factory=list)
    alias_map: ToolAliasMap = Field(default_factory=ToolAliasMap)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def append_trace(
        self,
        *,
        tool_name: str,
        sanitized_args: dict[str, Any],
        status: str,
        state_summary: str = "",
    ) -> ActionTraceEntry:
        """Append a sanitized action record to H_{1:k-1}."""
        entry = ActionTraceEntry(
            step=len(self.trace) + 1,
            tool_name=tool_name,
            sanitized_args=sanitized_args,
            status=status,
            state_summary=state_summary[:512],
        )
        self.trace.append(entry)
        return entry
