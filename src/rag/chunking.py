"""Character-based chunker with configurable overlap.

Token-based chunking is more accurate but requires a tokenizer dependency
(tiktoken). Char-based chunking at 1200/200 approximates ~300 tokens for English
prose and is good enough for most RAG starters.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Chunk:
    """One unit of retrievable text, with its position in the source document."""

    index: int
    content: str


def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[Chunk]:
    """Split `text` into overlapping chunks of approximately `size` characters.

    The last chunk may be shorter than `size`. Overlap preserves sentence
    continuity across chunk boundaries.
    """
    if size <= 0:
        raise ValueError("size must be > 0")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be in [0, size)")

    text = text.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    stride = size - overlap
    start = 0
    idx = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(Chunk(index=idx, content=text[start:end]))
        idx += 1
        if end == len(text):
            break
        start += stride
    return chunks
