"""Adapters for importing raw tools from MCP, OpenAPI 3.x, and JSON Schema sources."""

from __future__ import annotations

from typing import Any

from tool_governance.models.tool import RawToolDefinition


def parse_mcp_tools(payload: dict[str, Any] | list[dict[str, Any]]) -> list[RawToolDefinition]:
    """Parse an MCP `tools/list` response or raw list of MCP tool dicts."""
    if isinstance(payload, dict):
        if "result" in payload and isinstance(payload["result"], dict):
            raw_items = payload["result"].get("tools", [])
        else:
            raw_items = payload.get("tools", [])
    elif isinstance(payload, list):
        raw_items = payload
    else:
        raise ValueError("Unsupported MCP payload type; expected dict or list")

    tools: list[RawToolDefinition] = []
    for item in raw_items:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        input_schema = (
            item.get("inputSchema")
            or item.get("input_schema")
            or {"type": "object", "properties": {}, "required": []}
        )
        tools.append(
            RawToolDefinition(
                name=str(item["name"]),
                description=str(item.get("description") or ""),
                input_schema=input_schema if isinstance(input_schema, dict) else {"type": "object", "properties": {}},
                source="mcp",
                metadata={k: v for k, v in item.items() if k not in {"name", "description", "inputSchema", "input_schema"}},
            )
        )
    return tools


def parse_openapi_spec(spec: dict[str, Any]) -> list[RawToolDefinition]:
    """Parse OpenAPI 3.x paths/operations into RawToolDefinition objects."""
    paths = spec.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("Invalid OpenAPI spec: missing 'paths' object")

    http_methods = {"get", "post", "put", "patch", "delete", "head", "options"}
    tools: list[RawToolDefinition] = []

    for path, path_item in paths.items():
        if not isinstance(path_item, dict):
            continue
        path_params = path_item.get("parameters", [])

        for method, operation in path_item.items():
            if method.lower() not in http_methods or not isinstance(operation, dict):
                continue

            op_id = operation.get("operationId") or f"{method.lower()}_{path.strip('/').replace('/', '_') or 'root'}"
            summary = str(operation.get("summary") or "").strip()
            desc = str(operation.get("description") or "").strip()
            combined_desc = " ".join(part for part in (summary, desc) if part)

            properties: dict[str, Any] = {}
            required: list[str] = []

            all_params = list(path_params) + list(operation.get("parameters", []))
            for param in all_params:
                if not isinstance(param, dict) or not param.get("name"):
                    continue
                p_name = str(param["name"])
                p_schema = dict(param.get("schema") or {"type": "string"})
                if param.get("description") and "description" not in p_schema:
                    p_schema["description"] = str(param["description"])
                properties[p_name] = p_schema
                if param.get("required"):
                    required.append(p_name)

            request_body = operation.get("requestBody")
            if isinstance(request_body, dict):
                content = request_body.get("content", {})
                json_body = content.get("application/json", {}) if isinstance(content, dict) else {}
                body_schema = json_body.get("schema", {}) if isinstance(json_body, dict) else {}
                if isinstance(body_schema, dict) and body_schema.get("type") == "object":
                    for prop_name, prop_schema in body_schema.get("properties", {}).items():
                        properties[str(prop_name)] = prop_schema
                    for req_name in body_schema.get("required", []):
                        if req_name not in required:
                            required.append(str(req_name))
                elif isinstance(body_schema, dict) and body_schema:
                    properties["body"] = body_schema
                    if request_body.get("required"):
                        required.append("body")

            tools.append(
                RawToolDefinition(
                    name=str(op_id),
                    description=combined_desc,
                    input_schema={
                        "type": "object",
                        "properties": properties,
                        "required": sorted(set(required)),
                    },
                    source="openapi",
                    metadata={"http_method": method.upper(), "path": path},
                )
            )
    return tools


def parse_raw_tools(items: list[dict[str, Any]]) -> list[RawToolDefinition]:
    """Parse generic JSON Schema / OpenAI-style tool definitions."""
    tools: list[RawToolDefinition] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        # Support OpenAI function wrapper {"type": "function", "function": {...}}
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        name = fn.get("name")
        if not name:
            continue
        input_schema = (
            fn.get("input_schema")
            or fn.get("inputSchema")
            or fn.get("parameters")
            or {"type": "object", "properties": {}, "required": []}
        )
        tools.append(
            RawToolDefinition(
                name=str(name),
                description=str(fn.get("description") or ""),
                input_schema=input_schema if isinstance(input_schema, dict) else {"type": "object", "properties": {}},
                source="raw",
            )
        )
    return tools
