-- RiskLens core relational schema (PostgreSQL 16 native, SQLite-compatible via risklens.db)

CREATE TABLE IF NOT EXISTS customers (
    customer_id VARCHAR(64) PRIMARY KEY,
    signup_date VARCHAR(32),
    age_band VARCHAR(16),
    income_annual DOUBLE PRECISION,
    employment_type VARCHAR(32),
    region VARCHAR(32),
    phone_hash VARCHAR(64),
    address_hash VARCHAR(64),
    primary_device_hash VARCHAR(64),
    kyc_tier VARCHAR(16)
);

CREATE TABLE IF NOT EXISTS transactions (
    tx_id VARCHAR(64),
    customer_id VARCHAR(64),
    tx_timestamp VARCHAR(40),
    amount DOUBLE PRECISION,
    merchant_id VARCHAR(64),
    merchant_category VARCHAR(32),
    channel VARCHAR(16),
    device_id VARCHAR(64),
    geo_region VARCHAR(32),
    is_international INTEGER
);

CREATE TABLE IF NOT EXISTS credit_bureau_snapshots (
    snapshot_id VARCHAR(64),
    customer_id VARCHAR(64),
    snapshot_date VARCHAR(40),
    credit_score DOUBLE PRECISION,
    num_open_tradelines DOUBLE PRECISION,
    credit_utilization DOUBLE PRECISION,
    delinquency_30d_count DOUBLE PRECISION,
    delinquency_90d_count DOUBLE PRECISION,
    inquiries_6m DOUBLE PRECISION,
    total_debt DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS crm_collections (
    record_id VARCHAR(64),
    customer_id VARCHAR(64),
    event_timestamp VARCHAR(40),
    channel VARCHAR(16),
    collections_stage VARCHAR(32),
    agent_note TEXT
);

CREATE TABLE IF NOT EXISTS loan_applications (
    application_id VARCHAR(64),
    customer_id VARCHAR(64),
    application_timestamp VARCHAR(40),
    loan_amount DOUBLE PRECISION,
    loan_term_months INTEGER,
    purpose VARCHAR(32),
    channel VARCHAR(16),
    device_id VARCHAR(64),
    ip_region VARCHAR(32),
    post_app_recovery_score DOUBLE PRECISION,
    default_label INTEGER,
    fraud_label INTEGER
);

CREATE TABLE IF NOT EXISTS policy_documents (
    doc_id VARCHAR(64) PRIMARY KEY,
    title VARCHAR(256),
    product VARCHAR(64),
    department VARCHAR(64),
    access_level VARCHAR(64),
    version VARCHAR(32),
    effective_date VARCHAR(32),
    content TEXT
);

CREATE TABLE IF NOT EXISTS validation_quarantine (
    quarantine_id SERIAL PRIMARY KEY,
    run_id VARCHAR(64),
    source_table VARCHAR(64),
    record_key VARCHAR(128),
    failure_reason TEXT,
    raw_payload TEXT,
    quarantined_at VARCHAR(40)
);

CREATE TABLE IF NOT EXISTS api_audit_log (
    audit_id SERIAL PRIMARY KEY,
    request_id VARCHAR(64),
    endpoint VARCHAR(64),
    caller_role VARCHAR(64),
    query_summary TEXT,
    returned_doc_ids TEXT,
    latency_ms DOUBLE PRECISION,
    status_code INTEGER,
    created_at VARCHAR(40)
);
