# pgvector-rag-starter

A minimal, production-shaped **Retrieval-Augmented Generation (RAG)** starter
in Python — FastAPI, async SQLAlchemy, and Postgres with `pgvector`.

Ingest documents, chunk them, embed the chunks, store them. At query time,
embed the query, run a cosine-similarity search, and return the top-k chunks
with citation metadata ready to feed an LLM.

**No framework lock-in, no magic.** ~400 lines of readable code.

---

## ✨ Features

- 📦 **FastAPI** endpoints: `POST /ingest`, `POST /query`
- 🧵 **Async SQLAlchemy 2.0** with `asyncpg` driver
- 🔍 **pgvector** for cosine similarity search (HNSW index)
- ✂️ **Smart chunking** — char-based with overlap, token-estimate aware
- 🧠 **Pluggable embedding providers** — OpenAI `text-embedding-3-small` by default,
  `MockEmbedder` for tests (deterministic, no network)
- 🔗 **Citation tracking** — every retrieved chunk carries `source_id`, `chunk_index`, similarity score
- 🐳 **One-command Docker** — `docker compose up` gives you Postgres + pgvector ready
- ✅ **Tests** — pytest-asyncio suite using the mock embedder

---

## 📐 Architecture

```
                 ┌───────────────────────────────┐
  Ingest API     │        POST /ingest           │
  ─────────────► │ body: { source_id, text }     │
                 └───────────────┬───────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
        Chunker            Embedder           Repository
    (1200 char, 200   (OpenAI / Mock)      (asyncpg + pgvector)
     overlap)              │                        │
        │                  ▼                        │
        └────────►  [chunk, embedding]  ────────────┘
                    stored as ONE row per chunk

 ═══════════════════════════════════════════════════════════════

                 ┌───────────────────────────────┐
  Query API      │        POST /query            │
  ─────────────► │ body: { query, top_k }        │
                 └───────────────┬───────────────┘
                                 │
                 Embedder: embed(query)
                                 │
                                 ▼
                  pgvector cosine search ORDER BY embedding <=> $1
                                 │
                                 ▼
                 top-k chunks with citations
```

Storage layout (`documents` table):

```
 id BIGSERIAL PK
 source_id TEXT           -- your app's ID for the original document
 chunk_index INT          -- position of chunk within the document
 content TEXT             -- the chunk text
 embedding VECTOR(1536)   -- text-embedding-3-small dimension
 metadata JSONB           -- arbitrary per-chunk metadata (URL, page #, etc.)
 created_at TIMESTAMPTZ
```

---

## 🚀 Quick start

```bash
# 1. Start Postgres + pgvector
docker compose up -d

# 2. Install & run migrations
pip install -e ".[dev]"
python -m rag.db migrate

# 3. Start the API
uvicorn rag.main:app --reload
```

Ingest a doc:

```bash
curl -X POST http://localhost:8000/ingest \
  -H 'content-type: application/json' \
  -d '{"source_id": "doc-001", "text": "Postgres is an open source relational database. ..."}'
```

Query it:

```bash
curl -X POST http://localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"query": "what is postgres?", "top_k": 3}'
```

Response:

```json
{
  "hits": [
    {"source_id": "doc-001", "chunk_index": 0, "score": 0.89, "content": "Postgres is..."}
  ]
}
```

---

## 🧠 Design notes

### Why pgvector instead of a dedicated vector DB?

For teams already running Postgres, `pgvector` removes an entire infra component.
HNSW indexes on pgvector are competitive with Qdrant / Weaviate up to ~10M vectors
with modest recall targets, and you keep transactional semantics with the rest of
your schema.

When to *not* use pgvector:

- You need multi-tenant hybrid search (BM25 + vector) at massive scale → Elastic / Vespa
- You need GPU-accelerated vector search at serving time → Milvus / pinecone

### Chunking trade-offs

1200 chars with 200 char overlap is a reasonable default for English prose — roughly
300-token chunks, which give good recall without fragmenting sentences. For code or
tabular data, use smaller chunks (400 chars) and zero overlap to avoid partial
function bodies.

### Citation tracking

Every row has `(source_id, chunk_index)` — your app can reassemble the source
context on display, or quote the exact chunk that contributed to the answer. This
is what "RAG with citations" actually looks like under the hood.

---

## 🗂 Project layout

```
pgvector-rag-starter/
├── src/rag/
│   ├── main.py          # FastAPI app + routes
│   ├── db.py            # Engine, session, migrations
│   ├── models.py        # SQLAlchemy model + Pydantic schemas
│   ├── chunking.py      # Character-based chunker with overlap
│   ├── embeddings.py    # Embedder ABC + OpenAI + Mock
│   ├── ingest.py        # Ingest pipeline
│   └── retrieval.py     # Vector search
├── tests/
├── examples/
├── docker/init.sql      # CREATE EXTENSION, table, indexes
└── docker-compose.yml
```

---

## 🛣 Roadmap

- [ ] Hybrid search (pgvector + tsvector BM25)
- [ ] Streaming ingest for very large documents
- [ ] Reranking pass (cross-encoder or Cohere Rerank)
- [ ] Per-tenant row-level security

---

## 📜 License

MIT — see [LICENSE](LICENSE).

---

## 🙋 About

LinkedIn: [shesaeasha-rapalli](https://www.linkedin.com/in/shesaeasha-rapalli) · GitHub: [@RapalliShesaeasha](https://github.com/RapalliShesaeasha)
