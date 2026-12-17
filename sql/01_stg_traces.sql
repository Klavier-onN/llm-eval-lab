-- Staging view: standardize per-call LLM evaluation traces.
CREATE OR REPLACE VIEW stg_traces AS
SELECT
    CAST(task_id AS VARCHAR) AS task_id,
    CAST(category AS VARCHAR) AS category,
    CAST(difficulty AS VARCHAR) AS difficulty,
    CAST(system_id AS VARCHAR) AS system_id,
    CAST(model_name AS VARCHAR) AS model_name,
    CAST(prompt_version AS VARCHAR) AS prompt_version,
    CAST(is_correct AS INTEGER) AS is_correct,
    CAST(schema_valid AS INTEGER) AS schema_valid,
    CAST(tool_correct AS INTEGER) AS tool_correct,
    CAST(confidence AS DOUBLE) AS confidence,
    CAST(input_tokens AS INTEGER) AS input_tokens,
    CAST(output_tokens AS INTEGER) AS output_tokens,
    CAST(latency_ms AS DOUBLE) AS latency_ms,
    CAST(cost_usd AS DOUBLE) AS cost_usd
FROM raw_traces;
