//! Database schema and migrations.

use rusqlite::Connection;

pub const VERSION: u32 = 2;

const MIGRATIONS: &[&str] = &[r#"
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS project (
    id TEXT PRIMARY KEY,
    directory TEXT NOT NULL UNIQUE,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS session (
    id TEXT PRIMARY KEY,
    parent_id TEXT,
    project_id TEXT NOT NULL,
    title TEXT,
    agent_id TEXT,
    model_ref TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    archived_at INTEGER,
    tokens_input INTEGER NOT NULL DEFAULT 0,
    tokens_output INTEGER NOT NULL DEFAULT 0,
    tokens_reasoning INTEGER NOT NULL DEFAULT 0,
    tokens_cache_read INTEGER NOT NULL DEFAULT 0,
    cost REAL NOT NULL DEFAULT 0,
    FOREIGN KEY (project_id) REFERENCES project(id)
);
CREATE INDEX IF NOT EXISTS session_project ON session(project_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS message (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    completed_at INTEGER,
    agent_id TEXT,
    model_ref TEXT,
    finish TEXT,
    error TEXT,
    tokens_input INTEGER NOT NULL DEFAULT 0,
    tokens_output INTEGER NOT NULL DEFAULT 0,
    tokens_reasoning INTEGER NOT NULL DEFAULT 0,
    tokens_cache_read INTEGER NOT NULL DEFAULT 0,
    cost REAL NOT NULL DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES session(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS message_session ON message(session_id, created_at);

CREATE TABLE IF NOT EXISTS part (
    id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    type TEXT NOT NULL,
    text TEXT,
    tool_call_id TEXT,
    tool_name TEXT,
    tool_input TEXT,
    tool_output TEXT,
    tool_error TEXT,
    tool_status TEXT,
    tool_metadata TEXT,
    created_at INTEGER NOT NULL,
    completed_at INTEGER,
    FOREIGN KEY (message_id) REFERENCES message(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS part_message ON part(message_id, ordinal);

CREATE TABLE IF NOT EXISTS permission (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    action TEXT NOT NULL,
    resource TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    UNIQUE(project_id, action, resource)
);
CREATE INDEX IF NOT EXISTS permission_project ON permission(project_id);

CREATE INDEX IF NOT EXISTS message_projection_session_order ON message(session_id, created_at, id);
CREATE INDEX IF NOT EXISTS message_projection_session_agent_model ON message(session_id, agent_id, model_ref);

CREATE TABLE IF NOT EXISTS session_inbox (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    type TEXT NOT NULL DEFAULT 'prompt',
    payload TEXT NOT NULL,
    metadata TEXT,
    enqueued_at INTEGER NOT NULL,
    delivered_at INTEGER,
    cancelled_at INTEGER,
    FOREIGN KEY (session_id) REFERENCES session(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS inbox_session_enqueued ON session_inbox(session_id, enqueued_at, delivered_at);

CREATE TABLE IF NOT EXISTS instruction_blob (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    source_key TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    FOREIGN KEY (session_id) REFERENCES session(id) ON DELETE CASCADE,
    UNIQUE(session_id, source_key, content_hash)
);
CREATE INDEX IF NOT EXISTS instruction_blob_session ON instruction_blob(session_id, source_key);

CREATE TABLE IF NOT EXISTS instruction_state (
    session_id TEXT PRIMARY KEY,
    epoch_id TEXT NOT NULL,
    initial_blob_ids TEXT NOT NULL,
    updated_blob_ids TEXT NOT NULL,
    frozen_update_text TEXT,
    updated_at INTEGER NOT NULL,
    FOREIGN KEY (session_id) REFERENCES session(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS session_context (
    session_id TEXT PRIMARY KEY,
    workspace_id TEXT,
    snapshot_json TEXT,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL,
    FOREIGN KEY (session_id) REFERENCES session(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS provider_config (
    provider_id TEXT PRIMARY KEY,
    base_url TEXT,
    api_key TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS provider_config_active ON provider_config(active);

CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at INTEGER NOT NULL
);
"#];

const MIGRATIONS_V2: &str = r##"
CREATE TABLE IF NOT EXISTS execution_claim (
    session_id TEXT PRIMARY KEY,
    claimed_at INTEGER NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES session(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS execution_claim_session ON execution_claim(session_id);
"##;

/// Applies every migration that has not run yet.
pub fn migrate(connection: &Connection) -> rusqlite::Result<u32> {
    let current: u32 = connection
        .query_row("SELECT value FROM meta WHERE key = 'version'", [], |row| {
            row.get::<_, String>(0).map(|value| value.parse().unwrap_or(0))
        })
        .unwrap_or(0);

    for (index, migration) in MIGRATIONS.iter().enumerate() {
        let version = index as u32 + 1;
        if current >= version {
            continue;
        }
        connection.execute_batch(migration)?;
        connection.execute(
            "INSERT INTO meta (key, value) VALUES ('version', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [version.to_string()],
        )?;
    }
    // V2 migration (execution claim) applied separately if needed.
    if current < 2 {
        connection.execute_batch(MIGRATIONS_V2)?;
        connection.execute(
            "INSERT INTO meta (key, value) VALUES ('version', ?1)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            ["2"],
        )?;
    }
    Ok(current.max(VERSION))
}
