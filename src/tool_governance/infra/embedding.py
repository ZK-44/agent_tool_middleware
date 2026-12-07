"""Embedding client abstractions with offline deterministic fallback."""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import httpx

from tool_governance.config.settings import EmbeddingConfig

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]")


class EmbeddingClient(ABC):
    """Abstract async embedding provider."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return L2-normalized embedding vectors for each input text."""

    async def embed_one(self, text: str) -> list[float]:
        vectors = await self.embed([text])
        return vectors[0]

    async def aclose(self) -> None:
        """Optional resource cleanup."""


class LocalHashEmbeddingClient(EmbeddingClient):
    """Zero-dependency deterministic feature-hashing embedder for offline/dev use.

    Combines word tokens and character trigrams into an L2-normalized dense vector.
    """

    def __init__(self, dimensions: int = 256) -> None:
        self._dimensions = dimensions

    def _tokenize(self, text: str) -> list[str]:
        lowered = text.lower()
        tokens = _TOKEN_RE.findall(lowered)
        features: list[str] = []
        for tok in tokens:
            features.append(f"w:{tok}")
            if len(tok) >= 3 and tok.isascii():
                for i in range(len(tok) - 2):
                    features.append(f"c:{tok[i : i + 3]}")
        return features

    def _encode_one(self, text: str) -> list[float]:
        vec = [0.0] * self._dimensions
        features = self._tokenize(text)
        if not features:
            return vec

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "big")
            idx = val % self._dimensions
            sign = 1.0 if ((val >> 8) & 1) == 0 else -1.0
            weight = 2.0 if feat.startswith("w:") else 0.5
            vec[idx] += sign * weight

        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            vec = [v / norm for v in vec]
        return vec

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._encode_one(t) for t in texts]


class OpenAICompatibleEmbeddingClient(EmbeddingClient):
    """Async HTTP client for OpenAI-compatible /embeddings endpoints."""

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        headers = {"Content-Type": "application/json"}
        if config.api_key:
            headers["Authorization"] = f"Bearer {config.api_key}"
        self._client = httpx.AsyncClient(
            base_url=config.base_url.rstrip("/"),
            headers=headers,
            timeout=config.timeout_seconds,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        payload = {"model": self._config.model, "input": texts}
        resp = await self._client.post("/embeddings", json=payload)
        resp.raise_for_status()
        data = resp.json()["data"]
        ordered = sorted(data, key=lambda item: item["index"])
        vectors: list[list[float]] = []
        for item in ordered:
            vec = [float(x) for x in item["embedding"]]
            norm = math.sqrt(sum(v * v for v in vec))
            if norm > 0.0:
                vec = [v / norm for v in vec]
            vectors.append(vec)
        return vectors

    async def aclose(self) -> None:
        await self._client.aclose()


def build_embedding_client(config: EmbeddingConfig) -> EmbeddingClient:
    """Factory that constructs an EmbeddingClient from configuration."""
    if config.provider == "openai_compatible" and config.api_key:
        return OpenAICompatibleEmbeddingClient(config)
    return LocalHashEmbeddingClient(dimensions=config.dimensions)
