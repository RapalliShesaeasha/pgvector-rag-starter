-- Bootstrap script run once when the Postgres container is first created.
-- Enables the pgvector extension; the table is created by the app on `rag.db migrate`.

CREATE EXTENSION IF NOT EXISTS vector;
