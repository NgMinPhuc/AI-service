-- The call that plans the main questions at session start is recorded with its own kind (L6).

ALTER TABLE llm_usage DROP CONSTRAINT IF EXISTS llm_usage_kind_check;
ALTER TABLE llm_usage
    ADD CONSTRAINT llm_usage_kind_check
        CHECK (kind IN ('L1', 'L2', 'L3', 'L5', 'L6', 'G1', 'rerank'));
