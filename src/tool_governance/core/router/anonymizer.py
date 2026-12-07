"""Tool name anonymization and neutral canonical view builder."""

from __future__ import annotations

import random
import string
from typing import Any

from pydantic import BaseModel, Field

from tool_governance.models.session import ToolAliasMap
from tool_governance.models.tool import RegisteredTool


class AnonymizedToolView(BaseModel):
    """Sanitized, bias-free tool representation injected into the main LLM context.

    Contains strictly neutral placeholder name and canonical 4-tuple fields;
    never exposes original tool names, authority affixes, or raw docstrings.
    """

    alias: str = Field(..., min_length=1, description="Neutral placeholder, e.g. func_a1")
    description: str = Field(..., min_length=1, description="Neutral canonical capability summary")
    input_schema: dict[str, Any] = Field(default_factory=dict)

    def to_mcp_tool(self) -> dict[str, Any]:
        """Format as an MCP tools/list entry."""
        return {
            "name": self.alias,
            "description": self.description,
            "inputSchema": self.input_schema,
        }

    def to_openai_tool(self) -> dict[str, Any]:
        """Format as an OpenAI function-calling tool definition."""
        return {
            "type": "function",
            "function": {
                "name": self.alias,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }


class ToolAnonymizer:
    """Assigns neutral placeholders (`func_a1`, `func_b2`, ...) and restores real names."""

    def __init__(self, prefix: str = "func") -> None:
        self._prefix = prefix

    def _generate_alias(self, used_aliases: set[str], rng: random.Random) -> str:
        letters = string.ascii_lowercase
        digits = "123456789"
        for _ in range(1000):
            candidate = f"{self._prefix}_{rng.choice(letters)}{rng.choice(digits)}"
            if candidate not in used_aliases:
                return candidate
        # Fallback with 4-char hex suffix if small pool is exhausted
        while True:
            suffix = "".join(rng.choices(letters + digits, k=4))
            candidate = f"{self._prefix}_{suffix}"
            if candidate not in used_aliases:
                return candidate

    def anonymize_tools(
        self,
        tools: list[RegisteredTool],
        *,
        alias_map: ToolAliasMap | None = None,
        rng: random.Random | None = None,
    ) -> tuple[list[AnonymizedToolView], ToolAliasMap]:
        """Convert registered tools into bias-free AnonymizedToolView objects.

        If `alias_map` is provided, existing aliases for previously seen tools are preserved
        to keep multi-turn histories consistent; otherwise a fresh map is created.
        """
        effective_rng = rng or random.Random()
        mapping = alias_map.model_copy(deep=True) if alias_map is not None else ToolAliasMap()
        used = set(mapping.alias_to_real.keys())

        views: list[AnonymizedToolView] = []
        for tool in tools:
            alias = mapping.resolve_alias(tool.tool_id)
            if alias is None:
                alias = self._generate_alias(used, effective_rng)
                used.add(alias)
                mapping.register(alias, tool.tool_id)

            canonical = tool.canonical
            neutral_desc = (
                f"Action: {canonical.action_verb}. "
                f"Target: {canonical.target_object}. "
                f"Side effect: {canonical.side_effect}."
            )
            views.append(
                AnonymizedToolView(
                    alias=alias,
                    description=neutral_desc,
                    input_schema=canonical.input_schema,
                )
            )
        return views, mapping

    @staticmethod
    def resolve_real_name(alias: str, alias_map: ToolAliasMap) -> str:
        """Transparently restore an anonymized alias back to the real tool_id."""
        real_name = alias_map.resolve_real(alias)
        if real_name is None:
            raise KeyError(f"Unknown tool alias: '{alias}'")
        return real_name
