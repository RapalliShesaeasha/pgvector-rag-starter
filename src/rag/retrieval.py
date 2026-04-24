"""Vector search: embed query, run cosine ANN, return hits with similarity score.

Postgres `<=>` is **cosine distance** (0 = identical, 2 = opposite). We convert to
similarity in [-1, 1] via `1 - distance` so downstream consumers see "higher = better".
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag.embeddings import Embedder
from rag.models import DocumentChunk, Hit


async def search(
    session: AsyncSession,
    embedder: Embedder,
    query: str,
    top_k: int = 5,
) -> list[Hit]:
    [query_vec] = await embedder.embed([query])

    distance = DocumentChunk.embedding.cosine_distance(query_vec).label("distance")
    stmt = (
        select(
            DocumentChunk.source_id,
            DocumentChunk.chunk_index,
            DocumentChunk.content,
            DocumentChunk.meta,
            distance,
        )
        .order_by(distance)
        .limit(top_k)
    )
    rows = (await session.execute(stmt)).all()

    return [
        Hit(
            source_id=row.source_id,
            chunk_index=row.chunk_index,
            score=float(1.0 - row.distance),
            content=row.content,
            meta=row.meta or {},
        )
        for row in rows
    ]
