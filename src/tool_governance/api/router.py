"""Debiased tool routing and alias resolution HTTP endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from tool_governance.core.router.service import DebiasedRouterService, RouteResult
from tool_governance.models.session import ToolAliasMap
from tool_governance.models.tool import CanonicalToolSchema, RiskTier

router = APIRouter(prefix="/api/v1/router", tags=["router"])


def _get_router_service(request: Request) -> DebiasedRouterService:
    service = getattr(request.app.state, "router_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Router service not initialized")
    return service


class RouteRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)
    shuffle: bool | None = Field(default=None)
    alias_map: ToolAliasMap | None = Field(default=None)
    seed: int | None = Field(default=None)


class ResolveRequest(BaseModel):
    alias: str = Field(..., min_length=1)
    alias_map: ToolAliasMap


class ResolveResponse(BaseModel):
    alias: str
    real_tool_id: str
    risk_tier: RiskTier
    canonical: CanonicalToolSchema


@router.post("/route", response_model=RouteResult)
async def route_tools(body: RouteRequest, request: Request) -> RouteResult:
    service = _get_router_service(request)
    return await service.route(
        body.query,
        top_k=body.top_k,
        shuffle=body.shuffle,
        alias_map=body.alias_map,
        seed=body.seed,
    )


@router.post("/resolve", response_model=ResolveResponse)
async def resolve_tool_alias(body: ResolveRequest, request: Request) -> ResolveResponse:
    service = _get_router_service(request)
    try:
        tool = service.resolve_tool_call(body.alias, body.alias_map)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return ResolveResponse(
        alias=body.alias,
        real_tool_id=tool.tool_id,
        risk_tier=tool.risk_tier,
        canonical=tool.canonical,
    )
