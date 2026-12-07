"""HTTP Gateway, MCP JSON-RPC 2.0 Proxy, and Audit Report endpoints."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from tool_governance.core.executor import AuditReport, GovernanceProxyService, ProxyCallResult
from tool_governance.core.router import RouteResult

router = APIRouter(tags=["proxy"])


def _get_proxy(request: Request) -> GovernanceProxyService:
    proxy = getattr(request.app.state, "proxy_service", None)
    if proxy is None:
        raise HTTPException(status_code=503, detail="Proxy service not initialized")
    return proxy


class ProxyListRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str | None = Field(default=None)
    top_k: int | None = Field(default=None, ge=1, le=50)
    shuffle: bool | None = Field(default=None)
    seed: int | None = Field(default=None)


class ProxyCallRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    tool_name: str = Field(..., min_length=1, description="Anonymized alias (func_xx) or real tool_id")
    args: dict[str, Any] = Field(default_factory=dict)
    hitl_token: str | None = Field(default=None)


class MCPJsonRpcRequest(BaseModel):
    jsonrpc: str = Field(default="2.0")
    id: str | int | None = Field(default=None)
    method: str = Field(..., min_length=1)
    params: dict[str, Any] = Field(default_factory=dict)


@router.post("/api/v1/proxy/tools/list", response_model=RouteResult)
async def proxy_list_tools(body: ProxyListRequest, request: Request) -> RouteResult:
    proxy = _get_proxy(request)
    try:
        return await proxy.list_tools_for_session(
            session_id=body.session_id,
            query=body.query,
            top_k=body.top_k,
            shuffle=body.shuffle,
            seed=body.seed,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/api/v1/proxy/tools/call", response_model=ProxyCallResult)
async def proxy_call_tool(body: ProxyCallRequest, request: Request) -> ProxyCallResult:
    proxy = _get_proxy(request)
    try:
        return await proxy.call_tool(
            session_id=body.session_id,
            tool_name_or_alias=body.tool_name,
            args=body.args,
            hitl_token=body.hitl_token,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/api/v1/proxy/audit", response_model=AuditReport)
async def get_proxy_audit_report(
    request: Request,
    session_id: str | None = Query(default=None),
) -> AuditReport:
    return _get_proxy(request).get_audit_report(session_id=session_id)


@router.post("/mcp/rpc")
async def mcp_json_rpc_proxy(
    body: MCPJsonRpcRequest,
    request: Request,
    x_session_id: str | None = Header(default=None),
) -> dict[str, Any]:
    """MCP JSON-RPC 2.0 proxy supporting `tools/list` and `tools/call`."""
    proxy = _get_proxy(request)
    meta = body.params.get("_meta") if isinstance(body.params.get("_meta"), dict) else {}
    session_id = meta.get("session_id") or x_session_id

    if not session_id:
        return {
            "jsonrpc": "2.0",
            "id": body.id,
            "error": {"code": -32602, "message": "Missing session_id in params._meta or X-Session-Id header"},
        }

    if body.method == "tools/list":
        try:
            routed = await proxy.list_tools_for_session(
                session_id=str(session_id),
                query=body.params.get("query"),
                top_k=body.params.get("top_k"),
                shuffle=body.params.get("shuffle"),
                seed=body.params.get("seed"),
            )
            return {
                "jsonrpc": "2.0",
                "id": body.id,
                "result": {
                    "tools": [view.to_mcp_tool() for view in routed.candidates],
                },
            }
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": body.id,
                "error": {"code": -32004, "message": str(exc)},
            }

    if body.method == "tools/call":
        name = body.params.get("name")
        arguments = body.params.get("arguments") or {}
        hitl_token = meta.get("hitl_token")
        if not isinstance(name, str) or not name:
            return {
                "jsonrpc": "2.0",
                "id": body.id,
                "error": {"code": -32602, "message": "Missing required 'name' parameter"},
            }
        try:
            outcome = await proxy.call_tool(
                session_id=str(session_id),
                tool_name_or_alias=name,
                args=arguments if isinstance(arguments, dict) else {},
                hitl_token=str(hitl_token) if hitl_token else None,
            )
        except KeyError as exc:
            return {
                "jsonrpc": "2.0",
                "id": body.id,
                "error": {"code": -32004, "message": str(exc)},
            }

        if not outcome.executed or (outcome.execution and not outcome.execution.success):
            return {
                "jsonrpc": "2.0",
                "id": body.id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": outcome.tool_error or "Blocked by guardrail"}],
                    "_governance": {
                        "decision": str(outcome.decision.decision),
                        "hitl_token": outcome.decision.hitl_token,
                    },
                },
            }

        output_text = (
            outcome.execution.output
            if isinstance(outcome.execution.output, str)
            else json.dumps(outcome.execution.output, ensure_ascii=False)
        )
        return {
            "jsonrpc": "2.0",
            "id": body.id,
            "result": {
                "isError": False,
                "content": [{"type": "text", "text": output_text}],
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": body.id,
        "error": {"code": -32601, "message": f"Method '{body.method}' not supported by MCP proxy"},
    }
