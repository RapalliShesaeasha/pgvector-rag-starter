"""Ingest a sample document. Requires Postgres+pgvector running via docker compose.

    docker compose up -d
    python -m rag.db migrate
    python examples/ingest_sample.py
"""

from __future__ import annotations

import asyncio

from rag.db import session_factory
from rag.embeddings import get_embedder
from rag.ingest import ingest_document

SAMPLE = """
Postgres is an open-source, relational database system known for reliability,
feature robustness, and performance. It supports both SQL (relational) and JSON
(non-relational) querying.

pgvector is an extension that adds vector similarity search to Postgres, enabling
use cases like semantic search, recommendations, and RAG (Retrieval-Augmented
Generation) pipelines.

Using Postgres with pgvector means you can store your application data and your
embeddings in a single database — simplifying operations for small-to-medium
scale RAG systems.
"""


async def main() -> None:
    async with session_factory()() as session:
        n = await ingest_document(
            session=session,
            embedder=get_embedder(),
            source_id="wiki-postgres-intro",
            text=SAMPLE,
        )
    print(f"Wrote {n} chunks.")


if __name__ == "__main__":
    asyncio.run(main())
