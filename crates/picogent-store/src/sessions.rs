//! Session and project queries.

use crate::model::{Project, Session, TokenUsage};
use crate::store::{now_ms, Result, Store};
use rusqlite::OptionalExtension;

const SESSION_COLUMNS: &str = "id, parent_id, project_id, title, agent_id, model_ref, created_at, updated_at, archived_at, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, cost";

pub fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    Ok(Session {
        id: row.get("id")?,
        parent_id: row.get("parent_id")?,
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

impl Store {
    pub fn ensure_project(&self, directory: &str) -> Result<String> {
        let directory = directory.to_string();
        self.transaction(move |connection| {
            let existing: Option<String> = connection
                .query_row(
                    "SELECT id FROM project WHERE directory = ?1",
                    [&directory],
                    |row| row.get(0),
                )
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
                .map_err(Into::into)
        })
    }

    pub fn create_session(&self, session: &Session) -> Result<()> {
        let session = session.clone();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO session (id, parent_id, project_id, title, agent_id, model_ref, created_at, updated_at, archived_at, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, cost)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                rusqlite::params![
                    session.id,
                    session.parent_id,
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

    pub fn update_session(&self, session: &Session) -> Result<()> {
        let session = session.clone();
        self.exec(move |connection| {
            connection.execute(
                "UPDATE session SET title = ?2, agent_id = ?3, model_ref = ?4, updated_at = ?5, archived_at = ?6,
                    tokens_input = ?7, tokens_output = ?8, tokens_reasoning = ?9, tokens_cache_read = ?10, cost = ?11
                 WHERE id = ?1",
                rusqlite::params![
                    session.id,
                    session.title,
                    session.agent_id,
                    session.model_ref,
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

    pub fn session(&self, id: &str) -> Result<Option<Session>> {
        let sql = format!("SELECT {SESSION_COLUMNS} FROM session WHERE id = ?1");
        let id = id.to_string();
        self.exec(move |connection| {
            connection
                .query_row(&sql, [&id], row_to_session)
                .optional()
                .map_err(Into::into)
        })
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
            let rows = statement.query_map(rusqlite::params![project_id, limit as i64], row_to_session)?;
            rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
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
            rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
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
