-- Model-level KPI summary: accuracy, schema reliability, P50/P95 latency, and cost per 1k calls.
SELECT
    system_id,
    MIN(model_name) AS model_name,
    MIN(prompt_version) AS prompt_version,
    COUNT(*) AS n_tasks,
    AVG(is_correct) AS accuracy,
    AVG(schema_valid) AS schema_pass_rate,
    AVG(tool_correct) AS tool_pass_rate,
    QUANTILE_CONT(latency_ms, 0.50) AS latency_p50_ms,
    QUANTILE_CONT(latency_ms, 0.95) AS latency_p95_ms,
    SUM(cost_usd) AS total_cost_usd,
    AVG(cost_usd) * 1000.0 AS cost_per_1k_usd,
    AVG(input_tokens + output_tokens) AS avg_total_tokens
FROM stg_traces
GROUP BY system_id
ORDER BY accuracy DESC, cost_per_1k_usd ASC;
