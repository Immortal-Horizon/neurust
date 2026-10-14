//! Session and project queries.

use crate::model::{Project, Session, TokenUsage};
use crate::store::{Result, Store, now_ms};
use rusqlite::OptionalExtension;

const SESSION_COLUMNS: &str = "id, parent_id, project_id, title, agent_id, model_ref, created_at, updated_at, archived_at, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, cost";

pub fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    Ok(Session {
        id: row.get("id")?,
        parent_id: row.get("parent_id")?,
        forked_from: read_forked_from(row)?,
        project_id: row.get("project_id")?,
        title: row.get("title")?,
        agent_id: row.get("agent_id")?,
        model_ref: row.get("model_ref")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        archived_at: row.get("archived_at")?,
        tokens: TokenUsage {
            input: row.get("tokens_input")?,
            output: row.get("tokens_output")?,
            reasoning: row.get("tokens_reasoning")?,
            cache_read: row.get("tokens_cache_read")?,
            cache_write: 0,
        },
        cost: row.get("cost")?,
    })
}

/// `forked_from` arrived in v7, so a caller may be reading a row through a
/// column list that predates it. Looking the name up by index rather than by
/// name keeps those callers working; a missing column is `None`, not a failure.
fn read_forked_from(row: &rusqlite::Row<'_>) -> rusqlite::Result<Option<String>> {
    match row.as_ref().column_index("forked_from") {
        Ok(index) => row.get(index),
        Err(_) => Ok(None),
    }
}

impl Store {
    pub fn ensure_project(&self, directory: &str) -> Result<String> {
        let directory = directory.to_string();
        self.transaction(move |connection| {
            let existing: Option<String> = connection
                .query_row("SELECT id FROM project WHERE directory = ?1", [&directory], |row| {
                    row.get(0)
                })
                .optional()?;
            if let Some(id) = existing {
                return Ok(id);
            }
            let id = format!("prj_{}", ulid_ish());
            connection.execute(
                "INSERT INTO project (id, directory, created_at) VALUES (?1, ?2, ?3)",
                rusqlite::params![id, directory, now_ms()],
            )?;
            Ok(id)
        })
    }

    pub fn project(&self, id: &str) -> Result<Option<Project>> {
        let id = id.to_string();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT id, directory, created_at FROM project WHERE id = ?1",
                    [&id],
                    |row| {
                        Ok(Project {
                            id: row.get(0)?,
                            directory: row.get(1)?,
                            created_at: row.get(2)?,
                        })
                    },
                )
                .optional()
        })
    }

    pub fn create_session(&self, session: &Session) -> Result<()> {
        let session = session.clone();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO session (id, parent_id, forked_from, project_id, title, agent_id, model_ref, created_at, updated_at, archived_at, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, cost)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
                rusqlite::params![
                    session.id,
                    session.parent_id,
                    session.forked_from,
                    session.project_id,
                    session.title,
                    session.agent_id,
                    session.model_ref,
                    session.created_at,
                    session.updated_at,
                    session.archived_at,
                    session.tokens.input,
                    session.tokens.output,
                    session.tokens.reasoning,
                    session.tokens.cache_read,
                    session.cost,
                ],
            )?;
            Ok(())
        })
    }

    /// Writes the mutable attributes of a session.
    ///
    /// `forked_from` and the token counters are deliberately absent: provenance
    /// is fixed at creation, and usage belongs to the projector, which
    /// accumulates them from each step's `StepFinished` event.
    ///
    /// This was not what the code did. The `UPDATE` listed
    /// `tokens_input = ?7, … cost = ?11`, writing whatever the caller's in-memory
    /// `Session` happened to hold. Every caller was a rename or a switch carrying
    /// a snapshot, so a stale copy overwrote running totals — and `.ok()` at the
    /// call sites meant the user never learned. The counters now have exactly
    /// one writer.
    pub fn update_session(&self, session: &Session) -> Result<()> {
        let session = session.clone();
        self.exec(move |connection| {
            connection.execute(
                "UPDATE session SET title = ?2, agent_id = ?3, model_ref = ?4, updated_at = ?5, archived_at = ?6
                 WHERE id = ?1",
                rusqlite::params![
                    session.id,
                    session.title,
                    session.agent_id,
                    session.model_ref,
                    session.updated_at,
                    session.archived_at,
                ],
            )?;
            Ok(())
        })
    }

    /// Sessions forked from one session, newest first.
    pub fn forks_of(&self, session_id: &str) -> Result<Vec<Session>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM session WHERE forked_from = ?1 ORDER BY created_at DESC"
        );
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map([&session_id], row_to_session)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Subagent sessions spawned by one session, newest first.
    ///
    /// Separate from `sessions()` and `all_sessions()`, both of which hide
    /// children on purpose. "What did this session delegate, and what did each
    /// of them spend?" is the question a subagent exists to make answerable, and
    /// it is unanswerable while the rows are unreachable.
    pub fn children_of(&self, session_id: &str) -> Result<Vec<Session>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM session WHERE parent_id = ?1 ORDER BY created_at DESC"
        );
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map([&session_id], row_to_session)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// True when a message belongs to this session.
    ///
    /// Used to validate a fork or revert boundary before anything is written: a
    /// projection that declines to delete is the right defence against a bad id,
    /// but a caller that reports "reverted" while nothing changed is lying.
    pub fn message_exists(&self, session_id: &str, message_id: &str) -> Result<bool> {
        let session_id = session_id.to_string();
        let message_id = message_id.to_string();
        self.exec(move |connection| {
            let found: i64 = connection.query_row(
                "SELECT count(*) FROM message WHERE session_id = ?1 AND id = ?2",
                rusqlite::params![session_id, message_id],
                |row| row.get(0),
            )?;
            Ok(found > 0)
        })
    }

    pub fn session(&self, id: &str) -> Result<Option<Session>> {
        let sql = format!("SELECT {SESSION_COLUMNS} FROM session WHERE id = ?1");
        let id = id.to_string();
        self.exec(move |connection| connection.query_row(&sql, [&id], row_to_session).optional())
    }

    /// Most recently updated first.
    pub fn sessions(&self, project_id: &str, limit: usize) -> Result<Vec<Session>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM session WHERE project_id = ?1 AND parent_id IS NULL
             ORDER BY updated_at DESC LIMIT ?2"
        );
        let project_id = project_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows =
                statement.query_map(rusqlite::params![project_id, limit as i64], row_to_session)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    pub fn all_sessions(&self, limit: usize) -> Result<Vec<Session>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM session WHERE parent_id IS NULL
             ORDER BY updated_at DESC LIMIT ?1"
        );
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map(rusqlite::params![limit as i64], row_to_session)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    pub fn delete_session(&self, id: &str) -> Result<()> {
        let id = id.to_string();
        self.exec(move |connection| {
            connection.execute("DELETE FROM session WHERE id = ?1", [&id])?;
            Ok(())
        })
    }

    pub fn add_session_usage(&self, session_id: &str, usage: TokenUsage, cost: f64) -> Result<()> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection.execute(
                "UPDATE session SET tokens_input = tokens_input + ?2, tokens_output = tokens_output + ?3,
                    tokens_reasoning = tokens_reasoning + ?4, tokens_cache_read = tokens_cache_read + ?5,
                    cost = cost + ?6, updated_at = ?7
                 WHERE id = ?1",
                rusqlite::params![
                    session_id,
                    usage.input,
                    usage.output,
                    usage.reasoning,
                    usage.cache_read,
                    cost,
                    now_ms(),
                ],
            )?;
            Ok(())
        })
    }
}

/// Deterministic-enough unique suffix for synthetic ids.
fn ulid_ish() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or_default();
    let random: u32 = rand::random();
    format!("{nanos:x}{random:08x}")
}

#[cfg(test)]
mod usage_tests {
    use super::*;
    use crate::store::Store;

    fn seeded_session(store: &Store) -> String {
        store
            .exec(|connection| {
                connection.execute(
                    "INSERT INTO project (id, directory, created_at) VALUES ('prj_1', '/w', 0)",
                    [],
                )?;
                connection.execute(
                    "INSERT INTO session (id, project_id, created_at, updated_at)
                     VALUES ('ses_1', 'prj_1', 0, 0)",
                    [],
                )?;
                Ok(())
            })
            .unwrap();
        "ses_1".to_string()
    }

    /// Usage totals have exactly one writer.
    ///
    /// `update_session` used to write `tokens_input = ?7, ... cost = ?11` -
    /// whatever the caller's in-memory copy held - while `add_session_usage`
    /// accumulated the same columns additively. A rename or an agent switch
    /// carries a snapshot, so each of those writes overwrote the running total
    /// with a stale one, and `.ok()` at the call sites hid it.
    ///
    /// Its own doc comment said the counters were "deliberately absent" and
    /// warned that "a rename carrying a stale copy of the counters would
    /// overwrite the running totals". The SQL did the opposite of the comment.
    #[test]
    fn a_rename_does_not_overwrite_running_usage_totals() {
        let store = Store::memory().unwrap();
        seeded_session(&store);
        let usage =
            TokenUsage { input: 100, output: 200, reasoning: 50, cache_read: 25, cache_write: 0 };
        store.add_session_usage("ses_1", usage, 1.5).unwrap();

        // A caller holding a stale copy, as a session loaded before any step
        // would have.
        let mut stale = store.session("ses_1").unwrap().unwrap();
        assert_eq!(stale.tokens.input, 100, "the projector accumulates into the row");
        stale.title = Some("renamed".into());
        stale.tokens = TokenUsage::default();
        stale.cost = 0.0;
        store.update_session(&stale).unwrap();

        let after = store.session("ses_1").unwrap().unwrap();
        assert_eq!(after.title.as_deref(), Some("renamed"), "the rename must still land");
        assert_eq!(after.tokens, usage, "a rename carrying a stale copy overwrote the totals");
        assert_eq!(after.cost, 1.5, "a rename must not reset the spend");
    }

    #[test]
    fn usage_still_accumulates_across_many_steps() {
        let store = Store::memory().unwrap();
        seeded_session(&store);
        let usage =
            TokenUsage { input: 10, output: 20, reasoning: 5, cache_read: 1, cache_write: 0 };
        for _ in 0..5 {
            store.add_session_usage("ses_1", usage, 0.25).unwrap();
        }
        let session = store.session("ses_1").unwrap().unwrap();
        assert_eq!(session.tokens.input, 50);
        assert_eq!(session.tokens.output, 100);
        assert_eq!(session.cost, 1.25);
    }
}
