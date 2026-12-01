-- Plan 003: Extend llm_usage with call metadata (kind, latency, job/trace linkage) and indexes.

ALTER TABLE llm_usage
    ADD COLUMN IF NOT EXISTS call_id TEXT NOT NULL DEFAULT '',
    ADD COLUMN IF NOT EXISTS kind TEXT NOT NULL DEFAULT 'L1'
        CHECK (kind IN ('L1', 'L2', 'L3', 'G1', 'rerank')),
    ADD COLUMN IF NOT EXISTS latency_ms INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN IF NOT EXISTS job_id TEXT,
    ADD COLUMN IF NOT EXISTS trace_id TEXT;

CREATE INDEX IF NOT EXISTS idx_llm_usage_date_kind
    ON llm_usage (usage_date, kind);

CREATE INDEX IF NOT EXISTS idx_llm_usage_job_id
    ON llm_usage (job_id)
    WHERE job_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_llm_usage_trace_id
    ON llm_usage (trace_id)
    WHERE trace_id IS NOT NULL;
