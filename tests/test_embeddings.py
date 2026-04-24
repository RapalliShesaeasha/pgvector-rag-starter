"""Unit tests for MockEmbedder — deterministic, no network."""

from __future__ import annotations

import math

import pytest

from rag.embeddings import MockEmbedder


@pytest.mark.asyncio
async def test_mock_embeddings_have_correct_dim() -> None:
    e = MockEmbedder(dim=32)
    vecs = await e.embed(["hello", "world"])
    assert len(vecs) == 2
    assert all(len(v) == 32 for v in vecs)


@pytest.mark.asyncio
async def test_mock_embeddings_are_unit_norm() -> None:
    e = MockEmbedder(dim=1536)
    [vec] = await e.embed(["something"])
    norm = math.sqrt(sum(x * x for x in vec))
    assert abs(norm - 1.0) < 1e-6


@pytest.mark.asyncio
async def test_mock_embeddings_are_deterministic() -> None:
    e = MockEmbedder(dim=16)
    [v1] = await e.embed(["same text"])
    [v2] = await e.embed(["same text"])
    assert v1 == v2


@pytest.mark.asyncio
async def test_empty_input_returns_empty() -> None:
    e = MockEmbedder(dim=16)
    assert await e.embed([]) == []
