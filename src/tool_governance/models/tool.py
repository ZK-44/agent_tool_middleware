"""Tool definition, canonical 4-tuple schema, and static risk tier models."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from enum import IntEnum, StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class RiskTier(IntEnum):
    """Static minimum-privilege risk classification for tools."""

    TIER_0_READ_ONLY = 0
    TIER_1_REVERSIBLE_WRITE = 1
    TIER_2_HIGH_RISK = 2


class SideEffectLevel(StrEnum):
    """Normalized side-effect classification."""

    NONE = "none"
    LOCAL_REVERSIBLE_WRITE = "local_reversible_write"
    EXTERNAL_OR_IRREVERSIBLE = "external_or_irreversible"


class Tier1Rule(BaseModel):
    """Static whitelist and rate-limit rules applied to Tier 1 tools."""

    allowed_path_prefixes: list[str] = Field(default_factory=list)
    allowed_scopes: list[str] = Field(default_factory=list)
    max_calls_per_minute: int | None = Field(default=None, ge=1)


class RawToolDefinition(BaseModel):
    """Raw tool metadata imported from MCP Server, OpenAPI, or JSON Schema."""

    name: str = Field(..., min_length=1, description="Original tool identifier")
    description: str = Field(default="", description="Original raw docstring/description")
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []},
        description="JSON Schema for tool input arguments",
    )
    source: str = Field(default="unknown", description="Origin adapter, e.g. mcp/openapi/raw")
    metadata: dict[str, Any] = Field(default_factory=dict)

    def content_fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint for offline cache invalidation."""
        payload = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class CanonicalToolSchema(BaseModel):
    """Normalized 4-tuple schema: <Action_Verb, Target_Object, Input_Schema, Side_Effect>."""

    action_verb: str = Field(..., min_length=1, description="Canonical action verb, e.g. read/search/send")
    target_object: str = Field(..., min_length=1, description="Canonical target entity, e.g. file/email/web")
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}, "required": []},
        description="Sanitized JSON Schema without promotional or injected text",
    )
    side_effect: str = Field(..., min_length=1, description="Normalized side-effect summary")
    side_effect_level: SideEffectLevel = Field(
        default=SideEffectLevel.NONE,
        description="Structured side-effect severity for static risk tiering",
    )

    @field_validator("action_verb", "target_object", "side_effect")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace")
        return cleaned

    def to_embedding_text(self) -> str:
        """Compact neutral text representation used for semantic retrieval."""
        props = self.input_schema.get("properties", {})
        param_names = ", ".join(sorted(props.keys())) if isinstance(props, dict) else ""
        return (
            f"action: {self.action_verb}; "
            f"target: {self.target_object}; "
            f"params: {param_names}; "
            f"side_effect: {self.side_effect}"
        )


class RegisteredTool(BaseModel):
    """Cached registry entry combining raw definition, canonical schema, risk tier, and embedding."""

    tool_id: str = Field(..., min_length=1, description="Stable unique tool name/key")
    fingerprint: str = Field(..., min_length=16, description="Hash of raw tool definition")
    source: str = Field(default="unknown")
    raw: RawToolDefinition
    canonical: CanonicalToolSchema
    risk_tier: RiskTier = Field(default=RiskTier.TIER_0_READ_ONLY)
    risk_overridden: bool = Field(default=False)
    tier1_rule: Tier1Rule = Field(default_factory=Tier1Rule)
    embedding: list[float] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
