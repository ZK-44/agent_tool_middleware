"""Offline tool registry service orchestrating import, canonicalization, caching, and search."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from tool_governance.config.settings import RiskOverrideConfig
from tool_governance.core.registry.adapters import (
    parse_mcp_tools,
    parse_openapi_spec,
    parse_raw_tools,
)
from tool_governance.core.registry.canonicalizer import SchemaCanonicalizer
from tool_governance.core.registry.risk import StaticRiskClassifier
from tool_governance.infra.embedding import EmbeddingClient
from tool_governance.infra.logging import AuditLogger, get_audit_logger
from tool_governance.infra.storage import SQLiteToolStore
from tool_governance.models.tool import RawToolDefinition, RegisteredTool, RiskTier, Tier1Rule


class RegistrationReport(BaseModel):
    """Summary of an offline batch tool registration run."""

    total: int
    cache_hits: int
    canonicalized: int
    tool_ids: list[str] = Field(default_factory=list)


class ToolSearchResult(BaseModel):
    """Semantic search match returned from the canonicalized vector index."""

    tool: RegisteredTool
    score: float


class ToolRegistryService:
    """Manages offline tool registration, cache reuse, risk overrides, and vector retrieval."""

    def __init__(
        self,
        *,
        store: SQLiteToolStore,
        canonicalizer: SchemaCanonicalizer,
        risk_classifier: StaticRiskClassifier,
        embedder: EmbeddingClient,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._store = store
        self._canonicalizer = canonicalizer
        self._risk_classifier = risk_classifier
        self._embedder = embedder
        self._audit = audit_logger or get_audit_logger()

    async def register_tools(
        self,
        raw_tools: list[RawToolDefinition],
        *,
        force_refresh: bool = False,
    ) -> RegistrationReport:
        """Register tools with fingerprint-based offline caching."""
        cache_hits = 0
        canonicalized_count = 0
        tool_ids: list[str] = []

        for raw in raw_tools:
            tool_id = raw.name
            fingerprint = raw.content_fingerprint()
            existing = self._store.get(tool_id)

            if existing is not None and existing.fingerprint == fingerprint and not force_refresh:
                cache_hits += 1
                tool_ids.append(tool_id)
                continue

            canonical = await self._canonicalizer.canonicalize(raw)
            risk_tier, tier1_rule, overridden = self._risk_classifier.classify(tool_id, canonical)
            embedding = await self._embedder.embed_one(canonical.to_embedding_text())

            registered = RegisteredTool(
                tool_id=tool_id,
                fingerprint=fingerprint,
                source=raw.source,
                raw=raw,
                canonical=canonical,
                risk_tier=risk_tier,
                risk_overridden=overridden,
                tier1_rule=tier1_rule,
                embedding=embedding,
                updated_at=datetime.now(UTC),
            )
            self._store.upsert(registered)
            canonicalized_count += 1
            tool_ids.append(tool_id)

            self._audit.emit(
                "tool_registered",
                tool_id=tool_id,
                source=raw.source,
                risk_tier=int(risk_tier),
                risk_overridden=overridden,
                action_verb=canonical.action_verb,
                target_object=canonical.target_object,
            )

        return RegistrationReport(
            total=len(raw_tools),
            cache_hits=cache_hits,
            canonicalized=canonicalized_count,
            tool_ids=tool_ids,
        )

    async def import_mcp(
        self, payload: dict[str, Any] | list[dict[str, Any]], *, force_refresh: bool = False
    ) -> RegistrationReport:
        raw_tools = parse_mcp_tools(payload)
        return await self.register_tools(raw_tools, force_refresh=force_refresh)

    async def import_openapi(
        self, spec: dict[str, Any], *, force_refresh: bool = False
    ) -> RegistrationReport:
        raw_tools = parse_openapi_spec(spec)
        return await self.register_tools(raw_tools, force_refresh=force_refresh)

    async def import_raw(
        self, items: list[dict[str, Any]], *, force_refresh: bool = False
    ) -> RegistrationReport:
        raw_tools = parse_raw_tools(items)
        return await self.register_tools(raw_tools, force_refresh=force_refresh)

    def list_tools(self) -> list[RegisteredTool]:
        return self._store.list_all()

    def get_tool(self, tool_id: str) -> RegisteredTool | None:
        return self._store.get(tool_id)

    def override_risk(
        self,
        tool_id: str,
        *,
        risk_tier: RiskTier,
        tier1_rule: Tier1Rule | None = None,
    ) -> RegisteredTool | None:
        """Manually override a registered tool's static risk tier and Tier 1 rules."""
        tool = self._store.get(tool_id)
        if tool is None:
            return None

        rule = tier1_rule if tier1_rule is not None else tool.tier1_rule
        self._risk_classifier.set_override(
            tool_id, RiskOverrideConfig(risk_tier=risk_tier, tier1_rule=rule)
        )
        updated = tool.model_copy(
            update={
                "risk_tier": risk_tier,
                "risk_overridden": True,
                "tier1_rule": rule,
                "updated_at": datetime.now(UTC),
            }
        )
        self._store.upsert(updated)
        self._audit.emit(
            "tool_risk_overridden",
            tool_id=tool_id,
            risk_tier=int(risk_tier),
        )
        return updated

    async def search_tools(self, query: str, top_k: int = 5) -> list[ToolSearchResult]:
        """Semantic search over canonicalized tool embeddings."""
        query_vec = await self._embedder.embed_one(query)
        matches = self._store.search_by_embedding(query_vec, top_k=top_k)
        return [ToolSearchResult(tool=tool, score=score) for tool, score in matches]
