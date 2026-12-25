-- V2.5 共享持久化存储基线迁移脚本（兼容 PostgreSQL 14+ 与 SQLite 3.35+ 离线仿真）
-- 包含：sessions、runs（乐观锁 row_version）、action_receipts（action_key 唯一约束）、evaluations、audits

CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    tenant_id       TEXT NOT NULL DEFAULT 'default',
    payload_json    TEXT NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sessions_tenant ON sessions (tenant_id, session_id);

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    session_id      TEXT NOT NULL,
    tenant_id       TEXT NOT NULL DEFAULT 'default',
    phase           TEXT NOT NULL,
    row_version     INTEGER NOT NULL DEFAULT 1,
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL,
    payload_json    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_session_created ON runs (session_id, created_at, run_id);
CREATE INDEX IF NOT EXISTS idx_runs_tenant_phase ON runs (tenant_id, phase);

CREATE TABLE IF NOT EXISTS action_receipts (
    action_key      TEXT PRIMARY KEY,
    run_id          TEXT,
    session_id      TEXT NOT NULL DEFAULT 'default',
    tenant_id       TEXT NOT NULL DEFAULT 'default',
    tool_name       TEXT NOT NULL,
    args_digest     TEXT NOT NULL,
    status          TEXT NOT NULL,
    created_at      DOUBLE PRECISION NOT NULL,
    updated_at      DOUBLE PRECISION NOT NULL,
    payload_json    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_receipts_run ON action_receipts (run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_receipts_tenant ON action_receipts (tenant_id, action_key);

CREATE TABLE IF NOT EXISTS evaluations (
    evaluation_id   TEXT PRIMARY KEY,
    reply_id        TEXT NOT NULL,
    run_id          TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    tenant_id       TEXT NOT NULL DEFAULT 'default',
    evaluator_id    TEXT NOT NULL,
    created_at      DOUBLE PRECISION NOT NULL,
    payload_json    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_evaluations_reply ON evaluations (reply_id, created_at, evaluation_id);
CREATE INDEX IF NOT EXISTS idx_evaluations_run ON evaluations (run_id, created_at, evaluation_id);

CREATE TABLE IF NOT EXISTS audits (
    audit_id        TEXT PRIMARY KEY,
    run_id          TEXT NOT NULL,
    session_id      TEXT NOT NULL,
    reply_id        TEXT,
    tenant_id       TEXT NOT NULL DEFAULT 'default',
    created_at      DOUBLE PRECISION NOT NULL,
    action_keys_json TEXT NOT NULL,
    eval_ids_json   TEXT NOT NULL,
    payload_json    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audits_run ON audits (run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_audits_reply ON audits (reply_id, created_at);
CREATE INDEX IF NOT EXISTS idx_audits_tenant ON audits (tenant_id, created_at);
