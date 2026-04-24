"""Embedding providers.

OpenAIEmbedder talks to `/v1/embeddings`. MockEmbedder generates deterministic
pseudo-embeddings from text hashes — great for tests, demos, and local dev
without an API key.
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod

import httpx

from rag.settings import get_settings


class Embedder(ABC):
    """Common interface for all embedding providers."""

    dim: int

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts. Returns N vectors of length `self.dim`."""
        ...


class MockEmbedder(Embedder):
    """Deterministic embeddings derived from SHA256(text) + trig smoothing.

    The resulting vectors are L2-normalized so cosine similarity works as expected.
    Not meaningful for real retrieval — just stable for tests.
    """

    def __init__(self, dim: int = 1536):
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            # Seed a pseudo-random sequence and smooth with sin/cos to get a
            # stable dense vector.
            seed = int.from_bytes(digest[:8], "big")
            vec = [math.sin(seed + i) for i in range(self.dim)]
            # L2 normalize
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class OpenAIEmbedder(Embedder):
    """Calls OpenAI's /v1/embeddings endpoint."""

    def __init__(self, api_key: str, model: str, dim: int):
        self.dim = dim
        self._model = model
        self._client = httpx.AsyncClient(
            base_url="https://api.openai.com/v1",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60.0,
        )

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        r = await self._client.post("/embeddings", json={"model": self._model, "input": texts})
        r.raise_for_status()
        data = r.json()["data"]
        # OpenAI returns them in the same order as input; assert that.
        return [item["embedding"] for item in sorted(data, key=lambda d: d["index"])]

    async def aclose(self) -> None:
        await self._client.aclose()


def get_embedder() -> Embedder:
    """Factory: picks a provider from settings. Falls back to mock if OpenAI key missing."""
    s = get_settings()
    if s.embedding_provider == "openai":
        if not s.openai_api_key:
            raise RuntimeError("EMBEDDING_PROVIDER=openai but OPENAI_API_KEY is not set")
        return OpenAIEmbedder(s.openai_api_key, s.embedding_model, s.embedding_dim)
    return MockEmbedder(dim=s.embedding_dim)
