"""Database engine, session factory, and schema bootstrap."""

from __future__ import annotations

import asyncio
import sys

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from rag.models import Base
from rag.settings import get_settings

_engine = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def engine():
    global _engine
    if _engine is None:
        _engine = create_async_engine(get_settings().database_url, echo=False, future=True)
    return _engine


def session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(engine(), expire_on_commit=False)
    return _session_factory


async def migrate() -> None:
    """Create tables and indexes. Idempotent."""
    from sqlalchemy import text

    async with engine().begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        # HNSW index for cosine similarity. `<=>` is the cosine distance operator.
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS documents_embedding_idx "
                "ON documents USING hnsw (embedding vector_cosine_ops)"
            )
        )
    print("migrate: ok")


def main() -> None:
    """CLI: `python -m rag.db migrate`."""
    if len(sys.argv) < 2 or sys.argv[1] != "migrate":
        print("Usage: python -m rag.db migrate")
        sys.exit(1)
    asyncio.run(migrate())


if __name__ == "__main__":
    main()
