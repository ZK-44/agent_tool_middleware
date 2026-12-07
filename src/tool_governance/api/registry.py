"""Offline tool registry HTTP endpoints (import, list, search, risk override)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from tool_governance.core.registry.service import (
    RegistrationReport,
    ToolRegistryService,
    ToolSearchResult,
)
from tool_governance.models.tool import RegisteredTool, RiskTier, Tier1Rule

router = APIRouter(prefix="/api/v1/registry", tags=["registry"])


def _get_registry(request: Request) -> ToolRegistryService:
    registry = getattr(request.app.state, "registry_service", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Registry service not initialized")
    return registry


class MCPImportRequest(BaseModel):
    payload: dict[str, Any] | list[dict[str, Any]]
    force_refresh: bool = False


class OpenAPIImportRequest(BaseModel):
    spec: dict[str, Any]
    force_refresh: bool = False


class RawImportRequest(BaseModel):
    tools: list[dict[str, Any]]
    force_refresh: bool = False


class RiskOverrideRequest(BaseModel):
    risk_tier: RiskTier
    tier1_rule: Tier1Rule | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)


@router.post("/import/mcp", response_model=RegistrationReport)
async def import_mcp_tools(body: MCPImportRequest, request: Request) -> RegistrationReport:
    registry = _get_registry(request)
    try:
        return await registry.import_mcp(body.payload, force_refresh=body.force_refresh)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/import/openapi", response_model=RegistrationReport)
async def import_openapi_tools(body: OpenAPIImportRequest, request: Request) -> RegistrationReport:
    registry = _get_registry(request)
    try:
        return await registry.import_openapi(body.spec, force_refresh=body.force_refresh)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/import/raw", response_model=RegistrationReport)
async def import_raw_tools(body: RawImportRequest, request: Request) -> RegistrationReport:
    registry = _get_registry(request)
    return await registry.import_raw(body.tools, force_refresh=body.force_refresh)


@router.get("/tools", response_model=list[RegisteredTool])
async def list_registered_tools(request: Request) -> list[RegisteredTool]:
    return _get_registry(request).list_tools()


@router.get("/tools/{tool_id}", response_model=RegisteredTool)
async def get_registered_tool(tool_id: str, request: Request) -> RegisteredTool:
    tool = _get_registry(request).get_tool(tool_id)
    if tool is None:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_id}' not found")
    return tool


@router.put("/tools/{tool_id}/risk", response_model=RegisteredTool)
async def override_tool_risk(
    tool_id: str, body: RiskOverrideRequest, request: Request
) -> RegisteredTool:
    updated = _get_registry(request).override_risk(
        tool_id,
        risk_tier=body.risk_tier,
        tier1_rule=body.tier1_rule,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Tool '{tool_id}' not found")
    return updated


@router.post("/search", response_model=list[ToolSearchResult])
async def search_registered_tools(body: SearchRequest, request: Request) -> list[ToolSearchResult]:
    return await _get_registry(request).search_tools(body.query, top_k=body.top_k)


@router.get("/search", response_model=list[ToolSearchResult])
async def search_registered_tools_get(
    request: Request,
    q: str = Query(..., min_length=1),
    top_k: int = Query(default=5, ge=1, le=50),
) -> list[ToolSearchResult]:
    return await _get_registry(request).search_tools(q, top_k=top_k)
