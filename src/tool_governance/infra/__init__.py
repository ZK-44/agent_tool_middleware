"""Infrastructure layer: structured logging, LLM/Embedding clients, SQLite store."""

from .embedding import (
    EmbeddingClient,
    LocalHashEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
    build_embedding_client,
)
from .llm import LLMClient, OpenAICompatibleLLMClient, RuleOnlyLLMClient, build_llm_client
from .logging import AuditLogger, configure_logging, get_audit_logger
from .storage import SQLiteToolStore

__all__ = [
    "AuditLogger",
    "EmbeddingClient",
    "LLMClient",
    "LocalHashEmbeddingClient",
    "OpenAICompatibleEmbeddingClient",
    "OpenAICompatibleLLMClient",
    "RuleOnlyLLMClient",
    "SQLiteToolStore",
    "build_embedding_client",
    "build_llm_client",
    "configure_logging",
    "get_audit_logger",
]
