//! Session and project queries.

use crate::model::{Project, Session, TokenUsage};
use crate::store::{Result, Store, now_ms};
use rusqlite::OptionalExtension;

const SESSION_COLUMNS: &str = "id, parent_id, project_id, title, agent_id, model_ref, permission_mode, policy_generation, pinned, created_at, updated_at, archived_at, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, tokens_cache_write, cost";

pub fn row_to_session(row: &rusqlite::Row<'_>) -> rusqlite::Result<Session> {
    Ok(Session {
        id: row.get("id")?,
        parent_id: row.get("parent_id")?,
        forked_from: read_forked_from(row)?,
        project_id: row.get("project_id")?,
        title: row.get("title")?,
        agent_id: row.get("agent_id")?,
        model_ref: row.get("model_ref")?,
        permission_mode: row
            .get::<_, String>("permission_mode")?
            .parse()
            .map_err(|_| rusqlite::Error::InvalidQuery)?,
        policy_generation: row.get("policy_generation")?,
        pinned: row.get::<_, i64>("pinned")? != 0,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        archived_at: row.get("archived_at")?,
        tokens: TokenUsage {
            input: row.get("tokens_input")?,
            output: row.get("tokens_output")?,
            reasoning: row.get("tokens_reasoning")?,
            cache_read: row.get("tokens_cache_read")?,
            cache_write: row.get("tokens_cache_write")?,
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
    /// Reads the durable per-capability sandbox selections for a session.
    pub fn session_sandbox_modes(
        &self,
        session_id: &str,
    ) -> Result<std::collections::BTreeMap<String, neurust_core::permission::SandboxSelection>>
    {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let json: Option<String> = connection
                .query_row(
                    "SELECT modes_json FROM session_sandbox_modes WHERE session_id = ?1",
                    [&session_id],
                    |row| row.get(0),
                )
                .optional()?;
            match json {
                Some(json) => serde_json::from_str(&json).map_err(|error| {
                    rusqlite::Error::FromSqlConversionFailure(
                        0,
                        rusqlite::types::Type::Text,
                        Box::new(error),
                    )
                }),
                None => Ok(std::collections::BTreeMap::new()),
            }
        })
    }

    /// Replaces durable per-capability selections and advances the policy
    /// generation atomically so already admitted turns retain their snapshot.
    pub fn set_session_sandbox_modes(
        &self,
        session_id: &str,
        modes: std::collections::BTreeMap<String, neurust_core::permission::SandboxSelection>,
    ) -> Result<u64> {
        use neurust_core::permission::SandboxMode;

        if modes
            .values()
            .any(|selection| selection.mode != SandboxMode::Secure && !selection.acknowledged)
        {
            return Err(crate::Error::Sqlite(rusqlite::Error::InvalidQuery));
        }
        let session_id = session_id.to_string();
        let serialized = serde_json::to_string(&modes).map_err(|error| {
            crate::Error::Sqlite(rusqlite::Error::ToSqlConversionFailure(Box::new(error)))
        })?;
        self.transaction(move |connection| {
            let generation: u64 = connection.query_row(
                "SELECT policy_generation FROM session WHERE id = ?1",
                [&session_id],
                |row| row.get(0),
            )?;
            let current_json: Option<String> = connection
                .query_row(
                    "SELECT modes_json FROM session_sandbox_modes WHERE session_id = ?1",
                    [&session_id],
                    |row| row.get(0),
                )
                .optional()?;
            if current_json.as_deref() == Some(serialized.as_str())
                || (current_json.is_none() && modes.is_empty())
            {
                return Ok(generation);
            }
            let next = generation.checked_add(1).ok_or(rusqlite::Error::QueryReturnedNoRows)?;
            connection.execute(
                "UPDATE session SET policy_generation = ?2, updated_at = ?3 WHERE id = ?1",
                rusqlite::params![session_id, next, now_ms()],
            )?;
            if modes.is_empty() {
                connection.execute(
                    "DELETE FROM session_sandbox_modes WHERE session_id = ?1",
                    [&session_id],
                )?;
            } else {
                connection.execute(
                    "INSERT INTO session_sandbox_modes (session_id, modes_json) VALUES (?1, ?2)
                     ON CONFLICT(session_id) DO UPDATE SET modes_json = excluded.modes_json",
                    rusqlite::params![session_id, serialized],
                )?;
            }
            Ok(next)
        })
    }

    /// Reads the interactive session egress allowlist.
    pub fn session_egress_allowlist(
        &self,
        session_id: &str,
    ) -> Result<Vec<neurust_core::tool::NetworkDestination>> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(
                "SELECT host, port FROM session_egress_allowlist WHERE session_id = ?1 ORDER BY host, port",
            )?;
            let rows = statement.query_map([session_id], |row| {
                Ok(neurust_core::tool::NetworkDestination {
                    host: row.get(0)?,
                    port: row.get(1)?,
                })
            })?;
            rows.collect()
        })
    }

    /// Replaces the interactive session egress allowlist atomically.
    pub fn set_session_egress_allowlist(
        &self,
        session_id: &str,
        destinations: Vec<neurust_core::tool::NetworkDestination>,
    ) -> Result<()> {
        let session_id = session_id.to_string();
        self.transaction(move |connection| {
            connection
                .execute("DELETE FROM session_egress_allowlist WHERE session_id = ?1", [&session_id])?;
            for destination in destinations {
                connection.execute(
                    "INSERT INTO session_egress_allowlist (session_id, host, port) VALUES (?1, ?2, ?3)",
                    rusqlite::params![session_id, destination.host, destination.port],
                )?;
            }
            Ok(())
        })
    }

    /// The id of the project a directory belongs to, created if it does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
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

    /// Reads one project by id.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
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

    /// Writes a new session.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn create_session(&self, session: &Session) -> Result<()> {
        let session = session.clone();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO session (id, parent_id, forked_from, project_id, title, agent_id, model_ref, permission_mode, policy_generation, pinned, created_at, updated_at, archived_at, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, tokens_cache_write, cost)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19)",
                rusqlite::params![
                    session.id,
                    session.parent_id,
                    session.forked_from,
                    session.project_id,
                    session.title,
                    session.agent_id,
                    session.model_ref,
                    session.permission_mode.as_str(),
                    session.policy_generation,
                    session.pinned,
                    session.created_at,
                    session.updated_at,
                    session.archived_at,
                    session.tokens.input,
                    session.tokens.output,
                    session.tokens.reasoning,
                    session.tokens.cache_read,
                    session.tokens.cache_write,
                    session.cost,
                ],
            )?;
            Ok(())
        })
    }

    /// Writes the mutable attributes of a session.
    ///
    /// `forked_from` and the token counters are absent: provenance is fixed at
    /// creation, and usage belongs to the projector, which accumulates it from
    /// each step's `StepFinished` event.
    ///
    /// A caller's in-memory `Session` does not carry the token counters: the
    /// projector is their only writer, so a stale snapshot cannot overwrite them.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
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

    /// Changes the permission mode and increments its durable generation.
    pub fn set_session_mode(&self, id: &str, mode: neurust_core::permission::Mode) -> Result<u64> {
        let id = id.to_string();
        self.exec(move |connection| {
            let current: String = connection.query_row(
                "SELECT permission_mode FROM session WHERE id = ?1",
                [&id],
                |row| row.get(0),
            )?;
            if current == mode.as_str() {
                return connection.query_row(
                    "SELECT policy_generation FROM session WHERE id = ?1",
                    [&id],
                    |row| row.get(0),
                );
            }
            let updated = connection.execute(
                "UPDATE session SET permission_mode = ?2, policy_generation = policy_generation + 1, updated_at = ?3 WHERE id = ?1 AND policy_generation < 9223372036854775807",
                rusqlite::params![id, mode.as_str(), now_ms()],
            )?;
            if updated == 0 {
                return Err(rusqlite::Error::QueryReturnedNoRows);
            }
            connection.query_row(
                "SELECT policy_generation FROM session WHERE id = ?1",
                [&id],
                |row| row.get(0),
            )
        })
    }

    /// Pins or unpins one session without changing its activity timestamp.
    pub fn set_session_pinned(&self, id: &str, pinned: bool) -> Result<()> {
        let id = id.to_string();
        self.exec(move |connection| {
            let changed = connection.execute(
                "UPDATE session SET pinned = ?2 WHERE id = ?1",
                rusqlite::params![id, pinned],
            )?;
            if changed == 0 {
                return Err(rusqlite::Error::QueryReturnedNoRows);
            }
            Ok(())
        })
    }

    /// Sessions forked from one session, newest first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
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
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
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
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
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

    /// Reads one session by id.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn session(&self, id: &str) -> Result<Option<Session>> {
        let sql = format!("SELECT {SESSION_COLUMNS} FROM session WHERE id = ?1");
        let id = id.to_string();
        self.exec(move |connection| connection.query_row(&sql, [&id], row_to_session).optional())
    }

    /// Most recently updated first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn sessions(&self, project_id: &str, limit: usize) -> Result<Vec<Session>> {
        self.sessions_page(project_id, limit, 0)
    }

    /// A page of visible sessions ordered newest first, with pinned sessions
    /// first. Subagent sessions remain hidden as they are in [`Self::sessions`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn sessions_page(
        &self,
        project_id: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Session>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM session WHERE project_id = ?1 AND parent_id IS NULL
             ORDER BY pinned DESC, updated_at DESC, id DESC LIMIT ?2 OFFSET ?3"
        );
        let project_id = project_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map(
                rusqlite::params![project_id, limit as i64, offset as i64],
                row_to_session,
            )?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// The most recently updated sessions across every project.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn all_sessions(&self, limit: usize) -> Result<Vec<Session>> {
        let sql = format!(
            "SELECT {SESSION_COLUMNS} FROM session WHERE parent_id IS NULL
             ORDER BY pinned DESC, updated_at DESC LIMIT ?1"
        );
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map(rusqlite::params![limit as i64], row_to_session)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Deletes one session.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn delete_session(&self, id: &str) -> Result<()> {
        let id = id.to_string();
        self.exec(move |connection| {
            connection.execute("DELETE FROM session WHERE id = ?1", [&id])?;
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

    #[test]
    fn visible_sessions_support_stable_offset_pages() {
        let store = Store::memory().unwrap();
        seeded_session(&store);
        store
            .exec(|connection| {
                for (id, updated_at) in [("ses_2", 2_i64), ("ses_3", 3_i64)] {
                    connection.execute(
                        "INSERT INTO session (id, project_id, created_at, updated_at)
                         VALUES (?1, 'prj_1', ?2, ?2)",
                        rusqlite::params![id, updated_at],
                    )?;
                }
                Ok(())
            })
            .unwrap();

        assert_eq!(
            store
                .sessions_page("prj_1", 2, 0)
                .unwrap()
                .into_iter()
                .map(|session| session.id)
                .collect::<Vec<_>>(),
            ["ses_3", "ses_2"]
        );
        assert_eq!(
            store
                .sessions_page("prj_1", 2, 2)
                .unwrap()
                .into_iter()
                .map(|session| session.id)
                .collect::<Vec<_>>(),
            ["ses_1"]
        );
    }

    #[test]
    fn session_egress_allowlist_round_trips_and_replaces_atomically() {
        let store = Store::memory().unwrap();
        let session_id = seeded_session(&store);
        let first =
            neurust_core::tool::NetworkDestination { host: "example.test".into(), port: 443 };
        store.set_session_egress_allowlist(&session_id, vec![first.clone()]).unwrap();
        assert_eq!(store.session_egress_allowlist(&session_id).unwrap(), vec![first]);
        let second =
            neurust_core::tool::NetworkDestination { host: "api.example.test".into(), port: 8443 };
        store.set_session_egress_allowlist(&session_id, vec![second.clone()]).unwrap();
        assert_eq!(store.session_egress_allowlist(&session_id).unwrap(), vec![second]);
    }

    /// Usage totals have exactly one writer.
    ///
    /// A rename or agent switch carries a snapshot; updating the counters from it
    /// would overwrite the running total with a stale one. Seeds through the event
    /// log, the only path that writes them.
    fn record_usage(
        store: &Store,
        input: u64,
        output: u64,
        reasoning: u64,
        cache_read: u64,
        cost: f64,
    ) {
        let payload = serde_json::json!({
            "sessionID": "ses_1",
            "assistantMessageID": "msg_1",
            "finish": "stop",
            "cost": cost,
            "tokens": {
                "input": input,
                "output": output,
                "reasoning": reasoning,
                "cacheRead": cache_read,
                "cacheWrite": 0,
            },
        });
        store
            .append_event_and_project("ses_1", "session.step.ended", &payload.to_string())
            .unwrap();
    }

    #[test]
    fn a_rename_does_not_overwrite_running_usage_totals() {
        let store = Store::memory().unwrap();
        seeded_session(&store);
        record_usage(&store, 100, 200, 50, 25, 1.5);
        let usage =
            TokenUsage { input: 100, output: 200, reasoning: 50, cache_read: 25, cache_write: 0 };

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
        for _ in 0..5 {
            record_usage(&store, 10, 20, 5, 1, 0.25);
        }
        let session = store.session("ses_1").unwrap().unwrap();
        assert_eq!(session.tokens.input, 50);
        assert_eq!(session.tokens.output, 100);
        assert_eq!(session.cost, 1.25);
    }
}
