-- Report generation calls are recorded with their own kind (L5).

ALTER TABLE llm_usage DROP CONSTRAINT IF EXISTS llm_usage_kind_check;
ALTER TABLE llm_usage
    ADD CONSTRAINT llm_usage_kind_check
        CHECK (kind IN ('L1', 'L2', 'L3', 'L5', 'G1', 'rerank'));
