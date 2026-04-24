"""Ingest pipeline: chunk → embed → persist (one row per chunk)."""

from __future__ import annotations

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from rag.chunking import chunk_text
from rag.embeddings import Embedder
from rag.models import DocumentChunk


async def ingest_document(
    session: AsyncSession,
    embedder: Embedder,
    source_id: str,
    text: str,
    meta: dict | None = None,
) -> int:
    """Ingest one document. Re-ingesting a source_id *replaces* its chunks."""
    chunks = chunk_text(text)
    if not chunks:
        return 0

    # Upsert-by-replace: wipe existing chunks for this source_id first.
    await session.execute(
        delete(DocumentChunk).where(DocumentChunk.source_id == source_id)
    )

    embeddings = await embedder.embed([c.content for c in chunks])

    session.add_all(
        [
            DocumentChunk(
                source_id=source_id,
                chunk_index=c.index,
                content=c.content,
                embedding=emb,
                meta=meta or {},
            )
            for c, emb in zip(chunks, embeddings, strict=True)
        ]
    )
    await session.commit()
    return len(chunks)
