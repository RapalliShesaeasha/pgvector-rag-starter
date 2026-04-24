"""Unit tests for the chunker — no DB, no network."""

from __future__ import annotations

import pytest

from rag.chunking import chunk_text


def test_empty_text_produces_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_single_chunk_when_text_fits() -> None:
    chunks = chunk_text("hello world", size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].content == "hello world"
    assert chunks[0].index == 0


def test_overlapping_chunks() -> None:
    # 2000 chars, size=500, overlap=100 → stride=400 → ceil(2000/400) = 5 chunks
    text = "a" * 2000
    chunks = chunk_text(text, size=500, overlap=100)
    assert len(chunks) == 5
    # chunk 0: chars 0-500, chunk 1: chars 400-900, etc.
    assert chunks[0].content.startswith("a")
    # Each non-last chunk is `size` long
    for c in chunks[:-1]:
        assert len(c.content) == 500


def test_invalid_overlap_raises() -> None:
    with pytest.raises(ValueError):
        chunk_text("x", size=100, overlap=200)
    with pytest.raises(ValueError):
        chunk_text("x", size=0)
