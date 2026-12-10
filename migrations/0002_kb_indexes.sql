-- Plan 002: ParadeDB BM25 index + pgvector HNSW cosine index on chunks.
-- Build after initial KB load (`ai-service load-kb`) for optimal index build speed and memory usage.

CREATE INDEX IF NOT EXISTS idx_chunks_bm25
    ON chunks
    USING bm25 (chunk_id, index_text, heading_path, skills, tier)
    WITH (key_field = 'chunk_id');

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks
    USING hnsw (embedding halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 64);
