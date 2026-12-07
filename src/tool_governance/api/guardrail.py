"""Pre-execution guardrail HTTP endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from tool_governance.core.guardrail import GuardrailService
from tool_governance.core.registry import ToolRegistryService
from tool_governance.core.router import DebiasedRouterService
from tool_governance.models.guardrail import DecisionType, GuardrailDecision
from tool_governance.models.session import ToolAliasMap

router = APIRouter(prefix="/api/v1/guardrail", tags=["guardrail"])


class EvaluateRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    tool_id: str | None = Field(default=None)
    alias: str | None = Field(default=None)
    alias_map: ToolAliasMap | None = Field(default=None)
    args: dict[str, Any] = Field(default_factory=dict)


class EvaluateResponse(BaseModel):
    real_tool_id: str
    decision: GuardrailDecision
    tool_error: str | None = None


@router.post("/evaluate", response_model=EvaluateResponse)
async def evaluate_tool_call(body: EvaluateRequest, request: Request) -> EvaluateResponse:
    guardrail: GuardrailService | None = getattr(request.app.state, "guardrail_service", None)
    registry: ToolRegistryService | None = getattr(request.app.state, "registry_service", None)
    router_svc: DebiasedRouterService | None = getattr(request.app.state, "router_service", None)
    if guardrail is None or registry is None or router_svc is None:
        raise HTTPException(status_code=503, detail="Guardrail service not initialized")

    if body.alias is not None and body.alias_map is not None:
        try:
            tool = router_svc.resolve_tool_call(body.alias, body.alias_map)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
    elif body.tool_id is not None:
        tool = registry.get_tool(body.tool_id)
        if tool is None:
            raise HTTPException(status_code=404, detail=f"Tool '{body.tool_id}' not found")
    else:
        raise HTTPException(
            status_code=400, detail="Provide either 'tool_id' or both 'alias' and 'alias_map'"
        )

    try:
        decision = await guardrail.evaluate(
            session_id=body.session_id,
            tool=tool,
            args=body.args,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    tool_error = (
        decision.to_tool_error_message() if decision.decision == DecisionType.DENY else None
    )
    return EvaluateResponse(
        real_tool_id=tool.tool_id,
        decision=decision,
        tool_error=tool_error,
    )
