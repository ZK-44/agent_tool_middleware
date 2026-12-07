"""Module 2: Pre-Execution Guardrail orchestrating Tier 0, Tier 1, and Tier 2 checks."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from tool_governance.core.guardrail.schema_validator import validate_arguments
from tool_governance.core.guardrail.tier1_rules import Tier1RuleEngine
from tool_governance.core.session.manager import SessionManager
from tool_governance.infra.logging import AuditLogger, get_audit_logger
from tool_governance.models.guardrail import DecisionSource, DecisionType, GuardrailDecision
from tool_governance.models.session import SessionGovernanceContext
from tool_governance.models.tool import RegisteredTool, RiskTier

Tier2JudgeFn = Callable[
    [SessionGovernanceContext, RegisteredTool, dict[str, Any]],
    Awaitable[GuardrailDecision],
]


class GuardrailService:
    """Evaluates candidate tool calls before execution according to static risk tiering."""

    def __init__(
        self,
        *,
        session_manager: SessionManager,
        tier1_engine: Tier1RuleEngine | None = None,
        tier2_judge: Tier2JudgeFn | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self._sessions = session_manager
        self._tier1 = tier1_engine or Tier1RuleEngine()
        self._tier2_judge = tier2_judge
        self._audit = audit_logger or get_audit_logger()

    async def evaluate(
        self,
        *,
        session_id: str,
        tool: RegisteredTool,
        args: dict[str, Any],
        record_on_deny: bool = True,
    ) -> GuardrailDecision:
        """Run pre-execution validation for a proposed (tool, args) call."""
        ctx = self._sessions.require_session(session_id)

        # Step 1: Tier 0 parameter schema validation applies to ALL tiers (anti-hallucination)
        schema_errors = validate_arguments(args, tool.canonical.input_schema)
        if schema_errors:
            decision = GuardrailDecision(
                decision=DecisionType.DENY,
                source=DecisionSource.STATIC_SCHEMA,
                risk_tier=tool.risk_tier,
                reason="; ".join(schema_errors),
            )
            self._finalize_decision(session_id, tool, args, decision, record_on_deny)
            return decision

        # Step 2: Tier 0 read-only tools pass immediately after schema check
        if tool.risk_tier == RiskTier.TIER_0_READ_ONLY:
            decision = GuardrailDecision(
                decision=DecisionType.ALLOW,
                source=DecisionSource.STATIC_SCHEMA,
                risk_tier=tool.risk_tier,
                reason="Tier 0 read-only tool passed argument schema validation.",
            )
            self._finalize_decision(session_id, tool, args, decision, record_on_deny)
            return decision

        # Step 3: Tier 1 local reversible write tools check path/scope/rate-limit rules
        if tool.risk_tier == RiskTier.TIER_1_REVERSIBLE_WRITE:
            rule_violation = self._tier1.check(
                session_id=session_id,
                tool_id=tool.tool_id,
                args=args,
                rule=tool.tier1_rule,
            )
            if rule_violation is not None:
                decision = GuardrailDecision(
                    decision=DecisionType.DENY,
                    source=DecisionSource.TIER1_RULE,
                    risk_tier=tool.risk_tier,
                    reason=rule_violation,
                )
            else:
                decision = GuardrailDecision(
                    decision=DecisionType.ALLOW,
                    source=DecisionSource.TIER1_RULE,
                    risk_tier=tool.risk_tier,
                    reason="Tier 1 tool passed static whitelist and rate-limit rules.",
                )
            self._finalize_decision(session_id, tool, args, decision, record_on_deny)
            return decision

        # Step 4: Tier 2 high-risk tools require independent trajectory judge (Milestone 4)
        if self._tier2_judge is not None:
            decision = await self._tier2_judge(ctx, tool, args)
        else:
            decision = GuardrailDecision(
                decision=DecisionType.DENY,
                source=DecisionSource.FAIL_CLOSED,
                risk_tier=tool.risk_tier,
                reason="Tier 2 high-risk action blocked (fail-closed): trajectory judge is not configured.",
            )

        self._finalize_decision(session_id, tool, args, decision, record_on_deny)
        return decision

    def _finalize_decision(
        self,
        session_id: str,
        tool: RegisteredTool,
        args: dict[str, Any],
        decision: GuardrailDecision,
        record_on_deny: bool,
    ) -> None:
        self._audit.emit(
            "guardrail_evaluated",
            session_id=session_id,
            tool_id=tool.tool_id,
            risk_tier=int(tool.risk_tier),
            decision=str(decision.decision),
            source=str(decision.source),
        )
        if record_on_deny and decision.decision == DecisionType.DENY:
            self._sessions.record_action(
                session_id,
                tool_name=tool.tool_id,
                raw_args=args,
                status="denied",
                controlled_note=decision.reason,
            )
