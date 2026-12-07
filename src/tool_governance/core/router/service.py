"""Module 1: Debiased Tool Router orchestrating Top-K retrieval, anonymization, and shuffling."""

from __future__ import annotations

import json
import random

from pydantic import BaseModel, Field

from tool_governance.config.settings import RouterConfig
from tool_governance.core.registry.service import ToolRegistryService
from tool_governance.core.router.anonymizer import AnonymizedToolView, ToolAnonymizer
from tool_governance.core.router.position import (
    ConsistencyVoteResult,
    PositionDebiaser,
    ToolSelectorFn,
)
from tool_governance.infra.llm import LLMClient, RuleOnlyLLMClient
from tool_governance.infra.logging import AuditLogger, get_audit_logger
from tool_governance.models.session import ToolAliasMap
from tool_governance.models.tool import RegisteredTool

_SELECTOR_SYSTEM_PROMPT = """You are a neutral tool selector.
Given a user sub-goal and a list of anonymized candidate tools, select the single most functionally appropriate tool alias.
Return strict JSON only: {"selected_alias": "<alias>"}."""


class RouteResult(BaseModel):
    """Output of upstream debiased tool routing ready for injection into the main LLM."""

    query: str
    candidates: list[AnonymizedToolView] = Field(default_factory=list)
    alias_map: ToolAliasMap = Field(default_factory=ToolAliasMap)
    retrieved_count: int = Field(default=0, ge=0)
    shuffled: bool = Field(default=True)


class DebiasedRouterService:
    """Upstream debiased router eliminating naming bias, description artifacts, and position bias."""

    def __init__(
        self,
        *,
        registry: ToolRegistryService,
        config: RouterConfig | None = None,
        anonymizer: ToolAnonymizer | None = None,
        position_debiaser: PositionDebiaser | None = None,
        main_llm: LLMClient | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._registry = registry
        self._config = config or RouterConfig()
        self._anonymizer = anonymizer or ToolAnonymizer()
        self._position_debiaser = position_debiaser or PositionDebiaser()
        self._main_llm = main_llm or RuleOnlyLLMClient()
        self._audit = audit_logger or get_audit_logger()

    async def route(
        self,
        query: str,
        *,
        top_k: int | None = None,
        shuffle: bool | None = None,
        alias_map: ToolAliasMap | None = None,
        seed: int | None = None,
    ) -> RouteResult:
        """Retrieve Top-K canonicalized tools, optionally shuffle, and anonymize names."""
        k = top_k if top_k is not None else self._config.top_k
        should_shuffle = shuffle if shuffle is not None else self._config.shuffle_candidates
        rng = random.Random(seed) if seed is not None else random.Random()

        search_matches = await self._registry.search_tools(query, top_k=k)
        tools = [match.tool for match in search_matches]

        if should_shuffle and len(tools) > 1:
            tools = self._position_debiaser.shuffle_candidates(tools, rng=rng)

        views, updated_map = self._anonymizer.anonymize_tools(
            tools, alias_map=alias_map, rng=rng
        )

        self._audit.emit(
            "router_routed",
            query_len=len(query),
            top_k=k,
            retrieved_count=len(views),
            shuffled=should_shuffle,
        )

        return RouteResult(
            query=query,
            candidates=views,
            alias_map=updated_map,
            retrieved_count=len(views),
            shuffled=should_shuffle,
        )

    def resolve_tool_call(self, alias: str, alias_map: ToolAliasMap) -> RegisteredTool:
        """Transparently restore an anonymized alias back to its RegisteredTool."""
        real_id = self._anonymizer.resolve_real_name(alias, alias_map)
        tool = self._registry.get_tool(real_id)
        if tool is None:
            raise KeyError(f"Resolved tool '{real_id}' not found in registry")

        self._audit.emit(
            "router_resolved",
            alias=alias,
            real_tool_id=real_id,
            risk_tier=int(tool.risk_tier),
        )
        return tool

    async def _llm_selector(self, query: str, views: list[AnonymizedToolView]) -> str:
        user_prompt = json.dumps(
            {
                "sub_goal": query,
                "tools": [v.model_dump() for v in views],
            },
            ensure_ascii=False,
        )
        result = await self._main_llm.complete_json(_SELECTOR_SYSTEM_PROMPT, user_prompt)
        return str(result.get("selected_alias", ""))

    async def select_with_consistency_voting(
        self,
        query: str,
        *,
        selector: ToolSelectorFn | None = None,
        top_k: int | None = None,
        num_votes: int | None = None,
        seed: int | None = None,
    ) -> ConsistencyVoteResult:
        """Run multi-permutation consistency voting to stabilize selection under position bias."""
        k = top_k if top_k is not None else self._config.top_k
        votes = num_votes if num_votes is not None else max(self._config.consistency_votes, 3)
        rng = random.Random(seed) if seed is not None else random.Random()

        search_matches = await self._registry.search_tools(query, top_k=k)
        tools = [match.tool for match in search_matches]

        if selector is None:
            if not self._main_llm.is_enabled:
                raise RuntimeError(
                    "Consistency voting requires either a custom selector or an enabled main_llm"
                )

            async def _bound_selector(views: list[AnonymizedToolView]) -> str:
                return await self._llm_selector(query, views)

            effective_selector: ToolSelectorFn = _bound_selector
        else:
            effective_selector = selector

        vote_result = await self._position_debiaser.vote_across_permutations(
            candidates=tools,
            anonymizer=self._anonymizer,
            selector=effective_selector,
            num_votes=votes,
            rng=rng,
        )

        self._audit.emit(
            "router_consistency_voted",
            selected_tool_id=vote_result.selected_tool_id,
            total_votes=vote_result.total_votes,
            agreement_ratio=vote_result.agreement_ratio,
        )
        return vote_result
