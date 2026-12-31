//! Database schema and migrations.

use rusqlite::Connection;

/// Retires the v4 `session_event` table, superseded by `event`.
///
/// It was write-only and unusable: every row carried `sequence = 0` and its id
/// was derived from a millisecond timestamp, so two events in the same
/// millisecond collided. Nothing read it. Dropping is safe and leaves the log
/// with exactly one representation.
const MIGRATIONS_V6: &str = r##"
DROP TABLE IF EXISTS session_event;
"##;

/// Separates "forked from" from `parent_id`.
///
/// One column had been doing two jobs, and the session list, which hides
/// `parent_id IS NULL` children so a subagent's transcript does not clutter the
/// user's sessions, was hiding the forks too. A fork is a session the user
/// works in; a subagent is a session that exists only for its parent. Giving
/// forks their own column is the difference between a fork you can get back to
/// and one that vanishes from the list the moment it is created.
const MIGRATIONS_V7: &str = r##"
ALTER TABLE session ADD COLUMN forked_from TEXT;
CREATE INDEX IF NOT EXISTS session_forked_from ON session(forked_from);
"##;

/// Makes permission mode a durable session property. Existing sessions default
/// to deny so a migration cannot silently widen their authority.
const MIGRATIONS_V8: &str = r##"
ALTER TABLE session ADD COLUMN permission_mode TEXT NOT NULL DEFAULT 'deny_all';
ALTER TABLE session ADD COLUMN policy_generation INTEGER NOT NULL DEFAULT 0;
"##;

/// Durable scheduler definitions and occurrence runs, shared with the session store.
const MIGRATIONS_V9: &str = r##"
CREATE TABLE scheduler_config (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    generation INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
INSERT INTO scheduler_config (id, generation, updated_at) VALUES (1, 0, 0);

CREATE TABLE scheduled_task (
    task_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    enabled INTEGER NOT NULL,
    config_json TEXT NOT NULL,
    next_fire_utc INTEGER,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (task_id, generation)
);
CREATE INDEX scheduled_task_generation_enabled
    ON scheduled_task(generation, enabled, next_fire_utc);

CREATE TABLE scheduled_task_run (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    generation INTEGER NOT NULL,
    occurrence_utc INTEGER NOT NULL,
    state TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    claimed_at INTEGER,
    claim_owner TEXT,
    fence INTEGER NOT NULL DEFAULT 0,
    started_at INTEGER,
    finished_at INTEGER,
    session_id TEXT,
    effective_policy_json TEXT,
    error TEXT,
    UNIQUE(task_id, generation, occurrence_utc)
);
CREATE INDEX scheduled_task_run_state_created
    ON scheduled_task_run(state, created_at);
CREATE INDEX scheduled_task_run_task_occurrence
    ON scheduled_task_run(task_id, occurrence_utc DESC);
"##;

/// Durable shell-job metadata points to output spools kept in per-user state.
const MIGRATIONS_V10: &str = r##"
CREATE TABLE shell_job (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    owner_epoch TEXT NOT NULL,
    job_json TEXT NOT NULL,
    started_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE INDEX shell_job_session_started ON shell_job(session_id, started_at DESC);
"##;

/// Session-specific interactive shell egress. Scheduled task policy is stored
/// separately and remains authoritative for scheduled turns.
const MIGRATIONS_V11: &str = r##"
CREATE TABLE session_shell_egress (
    session_id TEXT NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    host TEXT NOT NULL,
    port INTEGER NOT NULL CHECK (port BETWEEN 1 AND 65535),
    PRIMARY KEY (session_id, host, port)
);
"##;

/// Exact external instruction file approvals belong to one durable session.
const MIGRATIONS_V12: &str = r##"
CREATE TABLE session_instruction_grant (
    session_id TEXT NOT NULL REFERENCES session(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    created_at INTEGER NOT NULL,
    PRIMARY KEY (session_id, path)
);
"##;

/// Gives the session network boundary a tool-neutral name without dropping
/// existing grants.
const MIGRATIONS_V13: &str = r##"
ALTER TABLE session_shell_egress RENAME TO session_egress_allowlist;
"##;

/// Durable per-capability isolation selections for interactive sessions.
const MIGRATIONS_V14: &str = r##"
CREATE TABLE session_sandbox_modes (
    session_id TEXT PRIMARY KEY REFERENCES session(id) ON DELETE CASCADE,
    modes_json TEXT NOT NULL
);
"##;

/// Adds durable session pinning for user-facing session lists.
const MIGRATIONS_V15: &str = r##"
ALTER TABLE session ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0 CHECK (pinned IN (0, 1));
CREATE INDEX session_project_pinned_updated
    ON session(project_id, pinned DESC, updated_at DESC);
"##;

/// Associates the active claim with its start event and records which
/// execution actually delivered each inbox item.
const MIGRATIONS_V16: &str = r##"
ALTER TABLE execution_claim ADD COLUMN execution_id INTEGER NOT NULL DEFAULT 0;
ALTER TABLE session_inbox ADD COLUMN execution_id INTEGER;
UPDATE execution_claim
SET execution_id = COALESCE((
    SELECT MAX(event.seq) FROM event
    WHERE event.aggregate_id = execution_claim.session_id
      AND event.type = 'session.execution.started'
), 0);
"##;

/// Persists provider cache-write counters alongside the existing usage fields.
const MIGRATIONS_V17: &str = r##"
ALTER TABLE session ADD COLUMN tokens_cache_write INTEGER NOT NULL DEFAULT 0;
ALTER TABLE message ADD COLUMN tokens_cache_write INTEGER NOT NULL DEFAULT 0;
"##;

pub const VERSION: u32 = 17;

/// The initial schema. Frozen at version 1: never edit this again.
const BASE: &str = r#"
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
"#;

const MIGRATIONS_V4: &str = r##"
CREATE TABLE IF NOT EXISTS session_event (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    event_kind TEXT NOT NULL,
    sequence INTEGER NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    FOREIGN KEY (session_id) REFERENCES session(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS session_event_session ON session_event(session_id, sequence ASC);
"##;

const MIGRATIONS_V3: &str = r##"
ALTER TABLE session_inbox ADD COLUMN delivery TEXT NOT NULL DEFAULT 'steer';
"##;

const MIGRATIONS_V2: &str = r##"
CREATE TABLE IF NOT EXISTS execution_claim (
    session_id TEXT PRIMARY KEY,
    claimed_at INTEGER NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (session_id) REFERENCES session(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS execution_claim_session ON execution_claim(session_id);
"##;

/// The durable event log. `event` is the source of truth for replay; the
/// message/part tables are a projection of it.
const MIGRATIONS_V5: &str = r##"
CREATE TABLE IF NOT EXISTS event (
    id TEXT PRIMARY KEY,
    aggregate_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    type TEXT NOT NULL,
    payload TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    UNIQUE(aggregate_id, seq)
);
CREATE INDEX IF NOT EXISTS event_aggregate_seq ON event(aggregate_id, seq);
CREATE INDEX IF NOT EXISTS event_type ON event(type);

-- Per-aggregate high-water mark, so the next sequence number is one read.
CREATE TABLE IF NOT EXISTS event_sequence (
    aggregate_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL
);
"##;

/// Ordered migration list. Index + 1 is the schema version the entry produces,
/// so an entry must never be edited after release; append a new one instead.
const STEPS: &[&str] = &[
    BASE,
    MIGRATIONS_V2,
    MIGRATIONS_V3,
    MIGRATIONS_V4,
    MIGRATIONS_V5,
    MIGRATIONS_V6,
    MIGRATIONS_V7,
    MIGRATIONS_V8,
    MIGRATIONS_V9,
    MIGRATIONS_V10,
    MIGRATIONS_V11,
    MIGRATIONS_V12,
    MIGRATIONS_V13,
    MIGRATIONS_V14,
    MIGRATIONS_V15,
    MIGRATIONS_V16,
    MIGRATIONS_V17,
];

/// Applies every migration that has not run yet, in order, each in its own
/// transaction, then records the resulting version.
pub fn migrate(connection: &Connection) -> rusqlite::Result<u32> {
    let current: u32 = connection
        .query_row("SELECT value FROM meta WHERE key = 'version'", [], |row| {
            row.get::<_, String>(0).map(|value| value.parse().unwrap_or(0))
        })
        .unwrap_or(0);

    let mut applied = current;
    for (index, migration) in STEPS.iter().enumerate() {
        let version = index as u32 + 1;
        if current >= version {
            continue;
        }
        connection.execute_batch("BEGIN IMMEDIATE")?;
        let applied_result = connection.execute_batch(migration).and_then(|_| {
            connection.execute(
                "INSERT INTO meta (key, value) VALUES ('version', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [version.to_string()],
            )
        });
        match applied_result {
            Ok(_) => connection.execute_batch("COMMIT")?,
            Err(err) => {
                connection.execute_batch("ROLLBACK").ok();
                return Err(err);
            }
        }
        applied = version;
    }
    Ok(applied)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn columns(connection: &Connection, table: &str) -> Vec<String> {
        let mut stmt = connection.prepare(&format!("PRAGMA table_info({table})")).expect("prepare");
        let rows = stmt.query_map([], |row| row.get::<_, String>(1)).expect("query");
        rows.map(|row| row.expect("row")).collect()
    }

    /// A fresh database must reach the current version with every table present.
    #[test]
    fn fresh_database_reaches_the_current_version() {
        let connection = Connection::open_in_memory().unwrap();
        assert_eq!(migrate(&connection).unwrap(), VERSION);
        for table in [
            "meta",
            "project",
            "session",
            "message",
            "part",
            "permission",
            "session_inbox",
            "execution_claim",
            "event",
            "event_sequence",
            "instruction_blob",
            "instruction_state",
            "session_context",
            "provider_config",
            "kv",
            "scheduler_config",
            "scheduled_task",
            "scheduled_task_run",
            "session_egress_allowlist",
            "session_instruction_grant",
            "session_sandbox_modes",
        ] {
            let exists: i64 = connection
                .query_row(
                    "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = ?1",
                    [table],
                    |row| row.get(0),
                )
                .unwrap();
            assert_eq!(exists, 1, "missing table {table}");
        }
        assert!(columns(&connection, "session_inbox").contains(&"delivery".to_string()));
        assert!(columns(&connection, "session_inbox").contains(&"execution_id".to_string()));
        assert!(columns(&connection, "execution_claim").contains(&"execution_id".to_string()));
        assert!(
            columns(&connection, "session").contains(&"forked_from".to_string()),
            "a fork must record its origin somewhere other than parent_id"
        );

        // The superseded write-only table must be gone, not merely unused.
        let dropped: i64 = connection
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'session_event'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(dropped, 0, "session_event should have been dropped");

        let old_egress_table: i64 = connection
            .query_row(
                "SELECT count(*) FROM sqlite_master WHERE type = 'table' AND name = 'session_shell_egress'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(old_egress_table, 0, "legacy egress table should be renamed");
    }

    /// Every historical version must upgrade cleanly to the current one. This is
    /// the regression guard against editing a released migration in place.
    #[test]
    fn every_prior_version_upgrades_to_the_current_version() {
        for from in 0..VERSION {
            let connection = Connection::open_in_memory().unwrap();
            for step in STEPS.iter().take(from as usize) {
                connection.execute_batch(step).unwrap();
            }
            if from > 0 {
                // From v1 up, `meta` exists; at v0 the database is empty.
                connection
                    .execute(
                        "INSERT INTO meta (key, value) VALUES ('version', ?1)
                         ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        [from.to_string()],
                    )
                    .unwrap();
            }

            let reached = migrate(&connection).unwrap();
            assert_eq!(reached, VERSION, "upgrade from v{from} stopped early");
            assert!(
                columns(&connection, "session_inbox").contains(&"delivery".to_string()),
                "upgrade from v{from} left the inbox without a delivery column"
            );
            assert!(
                columns(&connection, "session").contains(&"forked_from".to_string()),
                "upgrade from v{from} left session without forked_from"
            );
            assert!(
                columns(&connection, "session").contains(&"pinned".to_string()),
                "upgrade from v{from} left session without pinned"
            );
            assert!(
                columns(&connection, "session_inbox").contains(&"execution_id".to_string()),
                "upgrade from v{from} left inbox without execution identity"
            );
            assert!(
                columns(&connection, "execution_claim").contains(&"execution_id".to_string()),
                "upgrade from v{from} left claim without execution identity"
            );
        }
    }

    #[test]
    fn v12_session_egress_grants_survive_the_tool_neutral_rename() {
        let connection = Connection::open_in_memory().unwrap();
        for step in STEPS.iter().take(12) {
            connection.execute_batch(step).unwrap();
        }
        connection
            .execute(
                "INSERT INTO meta (key, value) VALUES ('version', '12')
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                [],
            )
            .unwrap();
        connection
            .execute(
                "INSERT INTO project (id, directory, created_at) VALUES ('prj_1', '/workspace', 0)",
                [],
            )
            .unwrap();
        connection
            .execute(
                "INSERT INTO session (id, project_id, created_at, updated_at)
                 VALUES ('ses_1', 'prj_1', 0, 0)",
                [],
            )
            .unwrap();
        connection
            .execute(
                "INSERT INTO session_shell_egress (session_id, host, port)
                 VALUES ('ses_1', 'example.test', 443)",
                [],
            )
            .unwrap();

        assert_eq!(migrate(&connection).unwrap(), VERSION);
        let grant: (String, i64) = connection
            .query_row(
                "SELECT host, port FROM session_egress_allowlist WHERE session_id = 'ses_1'",
                [],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .unwrap();
        assert_eq!(grant, ("example.test".into(), 443));
    }

    /// Migrating an already-current database must be a no-op.
    #[test]
    fn migrate_is_idempotent() {
        let connection = Connection::open_in_memory().unwrap();
        migrate(&connection).unwrap();
        assert_eq!(migrate(&connection).unwrap(), VERSION);
    }
}
