"""Query the sample document ingested in `ingest_sample.py`.

    python examples/query_sample.py
"""

from __future__ import annotations

import asyncio

from rag.db import session_factory
from rag.embeddings import get_embedder
from rag.retrieval import search


async def main() -> None:
    async with session_factory()() as session:
        hits = await search(
            session=session,
            embedder=get_embedder(),
            query="What is pgvector?",
            top_k=3,
        )
    for i, hit in enumerate(hits, 1):
        print(f"\n#{i} · {hit.source_id}#{hit.chunk_index} · score={hit.score:.3f}")
        print(hit.content[:200])


if __name__ == "__main__":
    asyncio.run(main())
