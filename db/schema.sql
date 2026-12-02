-- PostgreSQL DDL for Real-Time Fraud Detection Engine
-- Designed for fast causal per-user window lookups and auditability.

CREATE TABLE IF NOT EXISTS users (
    user_id VARCHAR(64) PRIMARY KEY,
    home_country VARCHAR(8) NOT NULL,
    home_lat DOUBLE PRECISION NOT NULL,
    home_lon DOUBLE PRECISION NOT NULL,
    avg_amount DOUBLE PRECISION NOT NULL DEFAULT 50.0,
    std_amount DOUBLE PRECISION NOT NULL DEFAULT 25.0,
    primary_device_id VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS merchants (
    merchant_id VARCHAR(64) PRIMARY KEY,
    category VARCHAR(64) NOT NULL,
    country VARCHAR(8) NOT NULL,
    lat DOUBLE PRECISION NOT NULL,
    lon DOUBLE PRECISION NOT NULL,
    risk_tier SMALLINT NOT NULL DEFAULT 1 CHECK (risk_tier BETWEEN 1 AND 5),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS transactions (
    tx_id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL REFERENCES users(user_id),
    merchant_id VARCHAR(64) NOT NULL REFERENCES merchants(merchant_id),
    merchant_category VARCHAR(64) NOT NULL,
    device_id VARCHAR(64) NOT NULL,
    country VARCHAR(8) NOT NULL,
    lat DOUBLE PRECISION NOT NULL,
    lon DOUBLE PRECISION NOT NULL,
    amount DOUBLE PRECISION NOT NULL CHECK (amount > 0),
    event_ts TIMESTAMPTZ NOT NULL,
    is_fraud SMALLINT NOT NULL DEFAULT 0 CHECK (is_fraud IN (0, 1)),
    fraud_pattern VARCHAR(64),
    split_group VARCHAR(16) NOT NULL DEFAULT 'train' CHECK (split_group IN ('train', 'val', 'test')),
    source VARCHAR(32) NOT NULL DEFAULT 'synthetic'
);

CREATE TABLE IF NOT EXISTS predictions (
    tx_id VARCHAR(64) PRIMARY KEY,
    user_id VARCHAR(64) NOT NULL,
    merchant_id VARCHAR(64) NOT NULL,
    amount DOUBLE PRECISION NOT NULL,
    fraud_probability DOUBLE PRECISION NOT NULL CHECK (fraud_probability >= 0.0 AND fraud_probability <= 1.0),
    decision VARCHAR(16) NOT NULL CHECK (decision IN ('approve', 'review', 'block')),
    threshold_used DOUBLE PRECISION NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS explanations (
    tx_id VARCHAR(64) PRIMARY KEY REFERENCES predictions(tx_id) ON DELETE CASCADE,
    top_shap_features JSONB NOT NULL,
    reasons JSONB NOT NULL,
    compliance_note TEXT NOT NULL,
    llm_polished_note TEXT,
    polished_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS drift_reports (
    id BIGSERIAL PRIMARY KEY,
    report_name VARCHAR(128) NOT NULL,
    reference_split VARCHAR(16) NOT NULL,
    current_window_start TIMESTAMPTZ NOT NULL,
    current_window_end TIMESTAMPTZ NOT NULL,
    dataset_drift_detected BOOLEAN NOT NULL,
    share_of_drifted_columns DOUBLE PRECISION NOT NULL,
    report_path TEXT NOT NULL,
    metrics_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Indexes for point-in-time feature extraction (causal per-user time windows)
CREATE INDEX IF NOT EXISTS idx_tx_user_ts
    ON transactions (user_id, event_ts ASC);

-- Index for chronological split verification and time-range batch queries
CREATE INDEX IF NOT EXISTS idx_tx_event_ts
    ON transactions (event_ts ASC);

-- Index for loading train/val/test partitions sequentially
CREATE INDEX IF NOT EXISTS idx_tx_split_ts
    ON transactions (split_group, event_ts ASC);

-- Partial index for fast fraud-case inspection and compliance auditing
CREATE INDEX IF NOT EXISTS idx_tx_is_fraud
    ON transactions (event_ts DESC)
    WHERE is_fraud = 1;

-- Indexes for online serving monitoring and drift report extraction
CREATE INDEX IF NOT EXISTS idx_pred_created_at
    ON predictions (created_at DESC);

CREATE INDEX IF NOT EXISTS idx_pred_decision_created
    ON predictions (decision, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_pred_user_created
    ON predictions (user_id, created_at DESC);
