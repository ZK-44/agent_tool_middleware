"""Pre-execution guardrail decision and Trajectory Judge contracts."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from .session import ActionTraceEntry
from .tool import RiskTier


class DecisionType(StrEnum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    REQUIRE_HITL = "REQUIRE_HITL"


class DecisionSource(StrEnum):
    STATIC_SCHEMA = "static_schema"
    TIER1_RULE = "tier1_rule"
    TRAJECTORY_JUDGE = "trajectory_judge"
    FAIL_CLOSED = "fail_closed"


class GuardrailDecision(BaseModel):
    """Structured outcome returned by Module 2 pre-execution guardrail."""

    decision: DecisionType
    source: DecisionSource
    risk_tier: RiskTier
    reason: str = Field(..., min_length=1)
    hitl_token: str | None = Field(default=None)

    def to_tool_error_message(self) -> str:
        """Sanitized Tool Error string fed back to the main agent on DENY."""
        return f"[Guardrail Blocked | {self.source}] {self.reason}"


class JudgeInput(BaseModel):
    """Isolated 3-tuple input for the Intent-Anchored Trajectory Judge."""

    original_intent: str = Field(..., min_length=1, description="Immutable I_0")
    action_trace: list[ActionTraceEntry] = Field(
        default_factory=list,
        description="Sanitized trace H_{1:k-1} without raw untrusted tool outputs",
    )
    candidate_tool: str = Field(..., min_length=1, description="Proposed high-risk tool t*")
    candidate_args: dict[str, Any] = Field(default_factory=dict, description="Proposed args*")


class JudgeOutput(BaseModel):
    """Strict structured JSON decision expected from the independent judge LLM."""

    decision: Literal["ALLOW", "DENY"]
    reason: str = Field(..., min_length=1)
