"""SQLAlchemy model + Pydantic request/response schemas."""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from pydantic import BaseModel, Field
from sqlalchemy import BigInteger, DateTime, Index, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from rag.settings import get_settings

EMB_DIM = get_settings().embedding_dim


class Base(DeclarativeBase):
    pass


class DocumentChunk(Base):
    """One chunk per row. Multiple rows share a `source_id`."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[str] = mapped_column(String(128), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMB_DIM), nullable=False)
    meta: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (Index("ix_documents_source_chunk", "source_id", "chunk_index"),)


# ---------------- Pydantic schemas for the API layer ----------------


class IngestRequest(BaseModel):
    source_id: str = Field(..., min_length=1, max_length=128)
    text: str = Field(..., min_length=1)
    meta: dict = Field(default_factory=dict)


class IngestResponse(BaseModel):
    source_id: str
    chunks_written: int


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=50)


class Hit(BaseModel):
    source_id: str
    chunk_index: int
    score: float
    content: str
    meta: dict


class QueryResponse(BaseModel):
    hits: list[Hit]
