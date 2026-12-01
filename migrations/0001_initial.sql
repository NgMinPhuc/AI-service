-- AI-service initial schema (ParadeDB: pgvector + pg_search)
-- Note: BM25 and HNSW cosine indexes are created in Plan 002 after initial KB load.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_url TEXT NOT NULL DEFAULT '',
    license TEXT NOT NULL DEFAULT '',
    attribution TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL,
    hint_skill_ids TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    heading_path TEXT NOT NULL DEFAULT '',
    text TEXT NOT NULL,
    token_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_parent_chunks_document_id ON parent_chunks (document_id);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    parent_id TEXT REFERENCES parent_chunks(parent_id) ON DELETE SET NULL,
    index_text TEXT NOT NULL,
    heading_path TEXT NOT NULL DEFAULT '',
    skills TEXT[] NOT NULL DEFAULT '{}',
    tier SMALLINT NOT NULL DEFAULT 1,
    split TEXT NOT NULL DEFAULT 'train',
    license TEXT NOT NULL DEFAULT '',
    attribution TEXT NOT NULL DEFAULT '',
    embedding halfvec(512),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks (document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_parent_id ON chunks (parent_id);
CREATE INDEX IF NOT EXISTS idx_chunks_skills ON chunks USING GIN (skills);
CREATE INDEX IF NOT EXISTS idx_chunks_split ON chunks (split);

CREATE TABLE IF NOT EXISTS cards (
    card_id TEXT PRIMARY KEY,
    skill_ids TEXT[] NOT NULL DEFAULT '{}',
    kind TEXT NOT NULL CHECK (kind IN ('main', 'probe', 'diagnose')),
    question_text TEXT NOT NULL,
    difficulty SMALLINT NOT NULL DEFAULT 1 CHECK (difficulty BETWEEN 1 AND 5),
    parent_card_id TEXT REFERENCES cards(card_id) ON DELETE SET NULL,
    embedding halfvec(512),
    rejected_at TIMESTAMPTZ,
    rejected_reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cards_skill_ids ON cards USING GIN (skill_ids);
CREATE INDEX IF NOT EXISTS idx_cards_kind ON cards (kind);
CREATE INDEX IF NOT EXISTS idx_cards_active ON cards (kind) WHERE rejected_at IS NULL;

CREATE TABLE IF NOT EXISTS nuggets (
    nugget_id TEXT PRIMARY KEY,
    card_id TEXT NOT NULL REFERENCES cards(card_id) ON DELETE CASCADE,
    text TEXT NOT NULL,
    importance TEXT NOT NULL DEFAULT 'core' CHECK (importance IN ('core', 'detail')),
    chunk_ids TEXT[] NOT NULL DEFAULT '{}',
    verified BOOLEAN NOT NULL DEFAULT FALSE,
    verdict TEXT CHECK (verdict IS NULL OR verdict IN ('supported', 'partial', 'unsupported')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_nuggets_card_id ON nuggets (card_id);

CREATE TABLE IF NOT EXISTS build_jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL CHECK (job_type IN ('ingest', 'card_bank')),
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    total_items INTEGER NOT NULL DEFAULT 0,
    processed_items INTEGER NOT NULL DEFAULT 0,
    failed_items INTEGER NOT NULL DEFAULT 0,
    cards_created INTEGER NOT NULL DEFAULT 0,
    cards_verified INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    error_message TEXT NOT NULL DEFAULT '',
    started_at TIMESTAMPTZ,
    finished_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS build_job_items (
    item_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES build_jobs(job_id) ON DELETE CASCADE,
    target_key TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    error_message TEXT NOT NULL DEFAULT '',
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (job_id, target_key)
);

CREATE INDEX IF NOT EXISTS idx_build_job_items_job_id ON build_job_items (job_id);

-- Non-PII turn telemetry: stores IDs, SHA-256 hash, tokens, cost, latency only (never user text).
CREATE TABLE IF NOT EXISTS turn_traces (
    trace_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    answer_sha256 TEXT NOT NULL,
    guard_verdict TEXT NOT NULL CHECK (guard_verdict IN ('allow', 'warn', 'block')),
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    model_id TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_turn_traces_session_id ON turn_traces (session_id);
CREATE INDEX IF NOT EXISTS idx_turn_traces_request_id ON turn_traces (request_id);

CREATE TABLE IF NOT EXISTS llm_usage (
    usage_id BIGSERIAL PRIMARY KEY,
    usage_date DATE NOT NULL DEFAULT (NOW() AT TIME ZONE 'UTC')::date,
    model_id TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_llm_usage_date ON llm_usage (usage_date);
