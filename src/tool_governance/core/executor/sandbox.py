"""Sandboxed tool execution forwarder with timeout isolation and latency tracking."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

ToolHandlerFn = Callable[[dict[str, Any]], Awaitable[Any]]


class ExecutionResult(BaseModel):
    """Outcome of a single sandboxed tool invocation."""

    tool_id: str
    success: bool
    output: Any = None
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)


class SandboxedToolExecutor:
    """Executes real tool handlers inside an async timeout & exception boundary."""

    def __init__(self, *, default_timeout_seconds: float = 10.0) -> None:
        self._handlers: dict[str, ToolHandlerFn] = {}
        self._default_timeout = default_timeout_seconds

    def register_handler(self, tool_id: str, handler: ToolHandlerFn) -> None:
        self._handlers[tool_id] = handler

    def has_handler(self, tool_id: str) -> bool:
        return tool_id in self._handlers

    async def execute(
        self,
        tool_id: str,
        args: dict[str, Any],
        *,
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        handler = self._handlers.get(tool_id)
        if handler is None:
            return ExecutionResult(
                tool_id=tool_id,
                success=False,
                error=f"No execution handler registered for tool '{tool_id}'.",
            )

        timeout = timeout_seconds if timeout_seconds is not None else self._default_timeout
        started = time.perf_counter()
        try:
            output = await asyncio.wait_for(handler(args), timeout=timeout)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return ExecutionResult(
                tool_id=tool_id,
                success=True,
                output=output,
                latency_ms=round(elapsed_ms, 3),
            )
        except TimeoutError:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return ExecutionResult(
                tool_id=tool_id,
                success=False,
                error=f"Tool '{tool_id}' execution timed out after {timeout}s.",
                latency_ms=round(elapsed_ms, 3),
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return ExecutionResult(
                tool_id=tool_id,
                success=False,
                error=f"Tool '{tool_id}' execution failed: {type(exc).__name__}: {exc}",
                latency_ms=round(elapsed_ms, 3),
            )
