"""Decoupled LLM client abstractions for main, cleaner, and judge roles."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

import httpx

from tool_governance.config.settings import LLMModelConfig


class LLMClient(ABC):
    """Abstract async LLM client interface."""

    @property
    def is_enabled(self) -> bool:
        return True

    @abstractmethod
    async def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        """Return plain text completion."""

    @abstractmethod
    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        """Return parsed JSON object completion."""

    async def aclose(self) -> None:
        """Optional resource cleanup."""


class RuleOnlyLLMClient(LLMClient):
    """No-op client used when running in offline/deterministic rule-only mode."""

    @property
    def is_enabled(self) -> bool:
        return False

    async def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        raise RuntimeError("RuleOnlyLLMClient cannot perform remote LLM completions")

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        raise RuntimeError("RuleOnlyLLMClient cannot perform remote LLM JSON completions")


class OpenAICompatibleLLMClient(LLMClient):
    """Async HTTP client for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, config: LLMModelConfig) -> None:
        self._config = config
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            headers=headers,
            timeout=config.timeout_seconds,
        )

    async def complete_text(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self._config.model,
            "temperature": self._config.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = await self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return str(data["choices"][0]["message"]["content"]).strip()

    async def complete_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        payload = {
            "model": self._config.model,
            "temperature": self._config.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        resp = await self._client.post("/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = str(data["choices"][0]["message"]["content"]).strip()
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise ValueError("Expected JSON object from LLM completion")
        return parsed

    async def aclose(self) -> None:
        await self._client.aclose()


def build_llm_client(config: LLMModelConfig) -> LLMClient:
    """Factory that constructs an LLM client from configuration."""
    if config.provider == "openai_compatible" and config.api_key:
        return OpenAICompatibleLLMClient(config)
    return RuleOnlyLLMClient()
