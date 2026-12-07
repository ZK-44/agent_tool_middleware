"""End-to-end Governance Proxy orchestrating routing, guardrail, HITL resume, and execution."""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

from tool_governance.core.executor.audit import AuditRecord, AuditReport, AuditReportStore
from tool_governance.core.executor.sandbox import ExecutionResult, SandboxedToolExecutor
from tool_governance.core.guardrail import GuardrailService, HITLManager, HITLStatus
from tool_governance.core.registry import ToolRegistryService
from tool_governance.core.router import DebiasedRouterService, RouteResult
from tool_governance.core.session import SessionManager
from tool_governance.models.guardrail import DecisionSource, DecisionType, GuardrailDecision
from tool_governance.models.tool import RegisteredTool


class ProxyCallResult(BaseModel):
    """End-to-end outcome of a governed tool call through the middleware proxy."""

    session_id: str
    requested_name: str
    real_tool_id: str
    decision: GuardrailDecision
    executed: bool = False
    execution: ExecutionResult | None = None
    tool_error: str | None = None
    governance_latency_ms: float = Field(default=0.0, ge=0.0)


class GovernanceProxyService:
    """Unified proxy connecting Module 1 (Router), Module 2 (Guardrail/HITL), and Executor."""

    def __init__(
        self,
        *,
        registry: ToolRegistryService,
        router: DebiasedRouterService,
        sessions: SessionManager,
        guardrail: GuardrailService,
        hitl: HITLManager,
        executor: SandboxedToolExecutor,
        audit_store: AuditReportStore | None = None,
    ) -> None:
        self._registry = registry
        self._router = router
        self._sessions = sessions
        self._guardrail = guardrail
        self._hitl = hitl
        self._executor = executor
        self._audit_store = audit_store or AuditReportStore()
        self._consumed_hitl_tokens: set[str] = set()

    @property
    def executor(self) -> SandboxedToolExecutor:
        return self._executor

    @property
    def audit_store(self) -> AuditReportStore:
        return self._audit_store

    async def list_tools_for_session(
        self,
        *,
        session_id: str,
        query: str | None = None,
        top_k: int | None = None,
        shuffle: bool | None = None,
        seed: int | None = None,
    ) -> RouteResult:
        """Route debiased Top-K tools for a session and persist session-level alias mappings."""
        ctx = self._sessions.require_session(session_id)
        effective_query = query or ctx.original_intent
        routed = await self._router.route(
            effective_query,
            top_k=top_k,
            shuffle=shuffle,
            alias_map=ctx.alias_map,
            seed=seed,
        )
        self._sessions.update_alias_map(session_id, routed.alias_map)
        return routed

    def _resolve_tool(self, session_id: str, name_or_alias: str) -> RegisteredTool:
        ctx = self._sessions.require_session(session_id)
        mapped = ctx.alias_map.resolve_real(name_or_alias)
        real_id = mapped if mapped is not None else name_or_alias
        tool = self._registry.get_tool(real_id)
        if tool is None:
            raise KeyError(f"Tool or alias '{name_or_alias}' could not be resolved in registry")
        return tool

    def _verify_hitl_resume(
        self, session_id: str, tool: RegisteredTool, hitl_token: str
    ) -> GuardrailDecision:
        if hitl_token in self._consumed_hitl_tokens:
            return GuardrailDecision(
                decision=DecisionType.DENY,
                source=DecisionSource.FAIL_CLOSED,
                risk_tier=tool.risk_tier,
                reason=f"HITL token '{hitl_token}' has already been consumed.",
            )
        req = self._hitl.get(hitl_token)
        if req is None:
            return GuardrailDecision(
                decision=DecisionType.DENY,
                source=DecisionSource.FAIL_CLOSED,
                risk_tier=tool.risk_tier,
                reason=f"HITL token '{hitl_token}' not found.",
            )
        if req.session_id != session_id or req.tool_id != tool.tool_id:
            return GuardrailDecision(
                decision=DecisionType.DENY,
                source=DecisionSource.FAIL_CLOSED,
                risk_tier=tool.risk_tier,
                reason="HITL token does not match session_id or tool_id.",
            )
        if req.status != HITLStatus.APPROVED:
            return GuardrailDecision(
                decision=DecisionType.DENY,
                source=DecisionSource.FAIL_CLOSED,
                risk_tier=tool.risk_tier,
                reason=f"HITL token '{hitl_token}' is not approved (status={req.status}).",
            )

        self._consumed_hitl_tokens.add(hitl_token)
        return GuardrailDecision(
            decision=DecisionType.ALLOW,
            source=DecisionSource.TRAJECTORY_JUDGE,
            risk_tier=tool.risk_tier,
            reason=f"Resumed via human-approved HITL token '{hitl_token}'.",
            hitl_token=hitl_token,
        )

    async def call_tool(
        self,
        *,
        session_id: str,
        tool_name_or_alias: str,
        args: dict[str, Any],
        hitl_token: str | None = None,
    ) -> ProxyCallResult:
        """Execute full downstream governance flow: resolve -> guardrail/HITL -> sandbox -> trace."""
        gov_start = time.perf_counter()
        tool = self._resolve_tool(session_id, tool_name_or_alias)

        if hitl_token is not None:
            decision = self._verify_hitl_resume(session_id, tool, hitl_token)
        else:
            decision = await self._guardrail.evaluate(
                session_id=session_id,
                tool=tool,
                args=args,
            )

        gov_latency_ms = round((time.perf_counter() - gov_start) * 1000.0, 3)

        if decision.decision != DecisionType.ALLOW:
            tool_error = (
                decision.to_tool_error_message()
                if decision.decision == DecisionType.DENY
                else f"[HITL Required] Approval token: {decision.hitl_token}. {decision.reason}"
            )
            self._audit_store.add(
                AuditRecord(
                    session_id=session_id,
                    tool_id=tool.tool_id,
                    risk_tier=tool.risk_tier,
                    decision=decision.decision,
                    source=decision.source,
                    executed=False,
                    governance_latency_ms=gov_latency_ms,
                )
            )
            return ProxyCallResult(
                session_id=session_id,
                requested_name=tool_name_or_alias,
                real_tool_id=tool.tool_id,
                decision=decision,
                executed=False,
                tool_error=tool_error,
                governance_latency_ms=gov_latency_ms,
            )

        exec_result = await self._executor.execute(tool.tool_id, args)
        self._sessions.record_action(
            session_id,
            tool_name=tool.tool_id,
            raw_args=args,
            status="executed" if exec_result.success else "failed",
            raw_output=exec_result.output if exec_result.success else None,
            controlled_note=exec_result.error,
        )
        self._audit_store.add(
            AuditRecord(
                session_id=session_id,
                tool_id=tool.tool_id,
                risk_tier=tool.risk_tier,
                decision=decision.decision,
                source=decision.source,
                executed=True,
                execution_success=exec_result.success,
                governance_latency_ms=gov_latency_ms,
                execution_latency_ms=exec_result.latency_ms,
            )
        )
        return ProxyCallResult(
            session_id=session_id,
            requested_name=tool_name_or_alias,
            real_tool_id=tool.tool_id,
            decision=decision,
            executed=True,
            execution=exec_result,
            tool_error=exec_result.error if not exec_result.success else None,
            governance_latency_ms=gov_latency_ms,
        )

    def get_audit_report(self, *, session_id: str | None = None) -> AuditReport:
        return self._audit_store.build_report(session_id=session_id)
