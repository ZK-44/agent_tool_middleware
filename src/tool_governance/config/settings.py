"""Application settings backed by YAML configuration and environment overrides."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from tool_governance.models.tool import RiskTier, Tier1Rule


class LLMModelConfig(BaseModel):
    """Connection config for an OpenAI-compatible LLM endpoint."""

    provider: str = Field(default="rule", description="'rule' | 'openai_compatible'")
    model: str = Field(default="gpt-4o-mini")
    base_url: str = Field(default="https://api.openai.com/v1")
    api_key: str | None = Field(default=None)
    timeout_seconds: float = Field(default=20.0, gt=0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)


class EmbeddingConfig(BaseModel):
    """Connection config for semantic embeddings."""

    provider: str = Field(default="local_hash", description="'local_hash' | 'openai_compatible'")
    model: str = Field(default="text-embedding-3-small")
    base_url: str = Field(default="https://api.openai.com/v1")
    api_key: str | None = Field(default=None)
    dimensions: int = Field(default=256, ge=16, le=4096)
    timeout_seconds: float = Field(default=15.0, gt=0)


class RiskOverrideConfig(BaseModel):
    """Manual risk tier override and optional Tier 1 whitelist rules for a specific tool."""

    risk_tier: RiskTier
    tier1_rule: Tier1Rule = Field(default_factory=Tier1Rule)


class RegistryConfig(BaseModel):
    """Offline tool registry and cache settings."""

    db_path: str = Field(default=".data/registry.db")
    risk_overrides: dict[str, RiskOverrideConfig] = Field(default_factory=dict)


class RouterConfig(BaseModel):
    """Module 1 debiased router defaults (used from Milestone 2 onward)."""

    top_k: int = Field(default=5, ge=1, le=50)
    shuffle_candidates: bool = Field(default=True)
    consistency_votes: int = Field(default=1, ge=1, le=9)


class GuardrailConfig(BaseModel):
    """Module 2 pre-execution guardrail and Tier 2 judge / HITL settings."""

    fail_closed_mode: str = Field(
        default="deny",
        description="Action when Tier 2 judge is unavailable/errors: 'deny' | 'hitl'",
    )
    judge_timeout_seconds: float = Field(default=15.0, gt=0)
    hitl_required_tools: list[str] = Field(
        default_factory=list,
        description="Tier 2 tool IDs that always escalate to HITL even after judge ALLOW",
    )


class AppSettings(BaseSettings):
    """Top-level settings for Tool-Governance Middleware."""

    model_config = SettingsConfigDict(
        env_prefix="TGM_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    app_name: str = Field(default="Tool-Governance Middleware")
    environment: str = Field(default="development")
    log_level: str = Field(default="INFO")
    log_json: bool = Field(default=True)

    main_llm: LLMModelConfig = Field(default_factory=LLMModelConfig)
    cleaner_llm: LLMModelConfig = Field(default_factory=LLMModelConfig)
    judge_llm: LLMModelConfig = Field(default_factory=LLMModelConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)

    registry: RegistryConfig = Field(default_factory=RegistryConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)
    guardrail: GuardrailConfig = Field(default_factory=GuardrailConfig)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_settings(config_path: str | Path | None = None) -> AppSettings:
    """Load settings from YAML file (if present) and apply TGM_* env overrides."""
    resolved_path = config_path or os.getenv("TGM_CONFIG_PATH")
    yaml_data: dict[str, Any] = {}

    if resolved_path is not None:
        path = Path(resolved_path)
        if path.exists():
            with path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
                if isinstance(loaded, dict):
                    yaml_data = loaded
    else:
        default_path = Path("config/default.yaml")
        if default_path.exists():
            with default_path.open("r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
                if isinstance(loaded, dict):
                    yaml_data = loaded

    return AppSettings(**yaml_data)
