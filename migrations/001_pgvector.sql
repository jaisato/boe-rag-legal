-- Reference schema. The application creates this automatically and validates
-- the vector dimension. Adjust the table/dimension when using another model.
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS boe_legal_chunks (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    source TEXT NOT NULL,
    article_number TEXT,
    publication_date TEXT,
    title TEXT NOT NULL,
    section_title TEXT NOT NULL,
    text TEXT NOT NULL,
    payload JSONB NOT NULL,
    embedding vector(1024) NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS boe_legal_chunks_document_idx ON boe_legal_chunks(document_id);
CREATE INDEX IF NOT EXISTS boe_legal_chunks_source_idx ON boe_legal_chunks(source);
CREATE INDEX IF NOT EXISTS boe_legal_chunks_embedding_hnsw_idx
    ON boe_legal_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 128);
