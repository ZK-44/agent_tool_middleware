"""In-memory sanitized audit trail recorder and latency/decision report builder."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from tool_governance.models.guardrail import DecisionSource, DecisionType
from tool_governance.models.tool import RiskTier


class AuditRecord(BaseModel):
    """Single sanitized governance call record (no raw untrusted payloads)."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    session_id: str
    tool_id: str
    risk_tier: RiskTier
    decision: DecisionType
    source: DecisionSource
    executed: bool = False
    execution_success: bool | None = None
    governance_latency_ms: float = Field(default=0.0, ge=0.0)
    execution_latency_ms: float = Field(default=0.0, ge=0.0)


class AuditReport(BaseModel):
    """Aggregated governance audit metrics and recent sanitized records."""

    total_calls: int = 0
    allowed_calls: int = 0
    denied_calls: int = 0
    hitl_escalations: int = 0
    tier_counts: dict[str, int] = Field(default_factory=dict)
    p50_governance_latency_ms: float = 0.0
    p95_governance_latency_ms: float = 0.0
    records: list[AuditRecord] = Field(default_factory=list)


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(round((len(sorted_vals) - 1) * p))
    return round(sorted_vals[max(0, min(idx, len(sorted_vals) - 1))], 3)


class AuditReportStore:
    """Stores sanitized proxy audit records and computes summary statistics."""

    def __init__(self, *, max_records: int = 1000) -> None:
        self._records: list[AuditRecord] = []
        self._max_records = max_records

    def add(self, record: AuditRecord) -> None:
        self._records.append(record)
        if len(self._records) > self._max_records:
            self._records = self._records[-self._max_records :]

    def build_report(self, *, session_id: str | None = None) -> AuditReport:
        items = (
            [r for r in self._records if r.session_id == session_id]
            if session_id is not None
            else list(self._records)
        )
        tier_counts = {"tier_0": 0, "tier_1": 0, "tier_2": 0}
        allowed = 0
        denied = 0
        hitl = 0
        latencies: list[float] = []

        for r in items:
            tier_counts[f"tier_{int(r.risk_tier)}"] += 1
            if r.decision == DecisionType.ALLOW:
                allowed += 1
            elif r.decision == DecisionType.DENY:
                denied += 1
            elif r.decision == DecisionType.REQUIRE_HITL:
                hitl += 1
            latencies.append(r.governance_latency_ms)

        latencies.sort()
        return AuditReport(
            total_calls=len(items),
            allowed_calls=allowed,
            denied_calls=denied,
            hitl_escalations=hitl,
            tier_counts=tier_counts,
            p50_governance_latency_ms=_percentile(latencies, 0.50),
            p95_governance_latency_ms=_percentile(latencies, 0.95),
            records=items,
        )
