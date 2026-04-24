"""FastAPI app: POST /ingest, POST /query, GET /health."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import Depends, FastAPI
from sqlalchemy.ext.asyncio import AsyncSession

from rag.db import migrate, session_factory
from rag.embeddings import Embedder, get_embedder
from rag.ingest import ingest_document
from rag.models import (
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from rag.retrieval import search


@asynccontextmanager
async def lifespan(app: FastAPI):
    await migrate()
    yield


app = FastAPI(title="pgvector-rag-starter", version="0.1.0", lifespan=lifespan)


async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with session_factory()() as session:
        yield session


def _embedder() -> Embedder:
    return get_embedder()


@app.get("/health")
async def health() -> dict:
    return {"ok": True}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    req: IngestRequest,
    session: AsyncSession = Depends(get_session),
    embedder: Embedder = Depends(_embedder),
) -> IngestResponse:
    n = await ingest_document(session, embedder, req.source_id, req.text, req.meta)
    return IngestResponse(source_id=req.source_id, chunks_written=n)


@app.post("/query", response_model=QueryResponse)
async def query(
    req: QueryRequest,
    session: AsyncSession = Depends(get_session),
    embedder: Embedder = Depends(_embedder),
) -> QueryResponse:
    hits = await search(session, embedder, req.query, req.top_k)
    return QueryResponse(hits=hits)
