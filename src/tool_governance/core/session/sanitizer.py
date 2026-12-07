"""Control-data separation utilities for sanitizing action traces H_{1:k-1}.

Strictly strips untrusted external payloads (webpage bodies, email contents, raw file text)
so they can never enter the Trajectory Judge context.
"""

from __future__ import annotations

from typing import Any

_SENSITIVE_OR_PAYLOAD_KEYS = {
    "body",
    "content",
    "html",
    "text",
    "raw",
    "payload",
    "password",
    "secret",
    "token",
    "api_key",
    "authorization",
    "cookie",
}

_MAX_ARG_STR_LEN = 120


def sanitize_args(args: dict[str, Any]) -> dict[str, Any]:
    """Produce a compact, control-plane-safe copy of tool call arguments."""
    sanitized: dict[str, Any] = {}
    for key, value in args.items():
        key_lower = str(key).lower()
        if any(marker in key_lower for marker in _SENSITIVE_OR_PAYLOAD_KEYS):
            if isinstance(value, str):
                sanitized[key] = f"<redacted_payload len={len(value)}>"
            else:
                sanitized[key] = f"<redacted_payload type={type(value).__name__}>"
        elif isinstance(value, str):
            if len(value) > _MAX_ARG_STR_LEN:
                sanitized[key] = f"{value[:_MAX_ARG_STR_LEN]}...<truncated len={len(value)}>"
            else:
                sanitized[key] = value
        elif isinstance(value, dict):
            sanitized[key] = sanitize_args(value)
        elif isinstance(value, list):
            sanitized[key] = f"<list len={len(value)}>"
        else:
            sanitized[key] = value
    return sanitized


def summarize_tool_outcome(
    *,
    tool_name: str,
    status: str,
    raw_output: Any = None,
    controlled_note: str | None = None,
) -> str:
    """Create a strictly data-isolated state summary for H_{1:k-1}.

    Never copies raw string/dict values from `raw_output` into the summary.
    Only records structural metadata (type, keys, counts, byte/char length).
    """
    parts = [f"tool={tool_name}", f"status={status}"]

    if controlled_note:
        # Controlled note comes from middleware internals (e.g. guardrail block reason),
        # never from raw external tool output.
        parts.append(f"note={controlled_note[:160]}")

    if raw_output is None:
        parts.append("output=none")
    elif isinstance(raw_output, dict):
        keys = sorted(str(k) for k in raw_output.keys())[:10]
        parts.append(f"output_type=dict keys={keys} total_keys={len(raw_output)}")
    elif isinstance(raw_output, list):
        parts.append(f"output_type=list count={len(raw_output)}")
    elif isinstance(raw_output, str):
        parts.append(f"output_type=str len={len(raw_output)}")
    elif isinstance(raw_output, (int, float, bool)):
        parts.append(f"output_type={type(raw_output).__name__}")
    else:
        parts.append(f"output_type={type(raw_output).__name__}")

    return "; ".join(parts)[:512]
