-- 0001: security event log, /ask request log, and evaluation run tracking.
-- Applied by `python -m risklens.migrations` (tracked in schema_migrations). Portable across
-- PostgreSQL 16 and SQLite (SERIAL is rewritten for SQLite by risklens.db).

CREATE TABLE IF NOT EXISTS security_events (
    event_id SERIAL PRIMARY KEY,
    request_id VARCHAR(64),
    event_type VARCHAR(64),
    severity VARCHAR(16),
    stage VARCHAR(32),
    caller_role VARCHAR(64),
    user_id_masked VARCHAR(64),
    details TEXT,
    created_at VARCHAR(40)
);

CREATE TABLE IF NOT EXISTS rag_ask_log (
    ask_id SERIAL PRIMARY KEY,
    request_id VARCHAR(64),
    correlation_id VARCHAR(64),
    user_id_masked VARCHAR(64),
    caller_role VARCHAR(64),
    conversation_id VARCHAR(64),
    query_fingerprint VARCHAR(32),
    query_masked TEXT,
    status VARCHAR(16),
    abstain_reason VARCHAR(64),
    cited_chunk_ids TEXT,
    llm_provider VARCHAR(64),
    fallback_used INTEGER,
    guardrails TEXT,
    latency_ms DOUBLE PRECISION,
    created_at VARCHAR(40)
);

CREATE TABLE IF NOT EXISTS rag_eval_runs (
    run_id SERIAL PRIMARY KEY,
    job_id VARCHAR(64),
    status VARCHAR(16),
    gate_passed INTEGER,
    config_fingerprint VARCHAR(32),
    summary TEXT,
    started_at VARCHAR(40),
    finished_at VARCHAR(40)
);
