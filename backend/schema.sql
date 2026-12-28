-- Metric store of the VLM quality gate (gate version 2).
-- One row per gate run, written after the decision, so blocked runs are recorded too.
-- The table is never dropped: on the permanent database it keeps the history of all runs.
CREATE TABLE IF NOT EXISTS evaluations (
    id SERIAL PRIMARY KEY,
    model_version VARCHAR(255) NOT NULL,
    scenario VARCHAR(50),               -- normal, new_xray_batch or broken_preprocessing
    mmd_p_value NUMERIC(6,4),           -- Stage 1: p-value of the batch that plays the new images
    similarity_score NUMERIC(6,4),      -- Stage 2: mean ROUGE-L (recorded only)
    word_overlap_error NUMERIC(6,4),    -- Stage 2: 1 - ROUGE-L (decision rule of gate version 1)
    chair_i NUMERIC(6,4),               -- Stage 2: invented object mentions / all object mentions
    chair_s NUMERIC(6,4),               -- Stage 2: captions with an invented object / all captions
    deployment_status VARCHAR(50),      -- PASSED, BLOCKED_DRIFT, BLOCKED_CAPTIONS or DETECTOR_FAILED
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
-- Added for traceability: which CI run and which commit produced the row.
ALTER TABLE evaluations ADD COLUMN IF NOT EXISTS run_number INTEGER;
ALTER TABLE evaluations ADD COLUMN IF NOT EXISTS commit_sha VARCHAR(40);
