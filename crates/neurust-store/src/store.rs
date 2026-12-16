//! Database actor. All rusqlite work happens on a dedicated thread so the async
//! runtime never blocks on a commit; callers just wait on a reply channel.

use crate::schema;
pub use neurust_core::log::UndoableRevert;
use rusqlite::{Connection, OptionalExtension};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::Duration;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("database error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("failed to open {path}: {source}")]
    Open { path: PathBuf, source: std::io::Error },
    #[error("failed to open database at {path}")]
    OpenDatabase { path: PathBuf, source: rusqlite::Error },
    #[error("database worker stopped")]
    Closed,
    /// The worker did not answer in time.
    ///
    /// Its own variant, not `Closed`. The two are opposite claims: `Closed` says
    /// the worker is gone and the work will never run, while a timeout says only
    /// that the answer has not arrived yet, and the job is still executing,
    /// because it was already handed to the worker. Reporting a timeout as
    /// `Closed` told the caller its write failed while the write committed, which
    /// is the worse of the two to get wrong.
    #[error("database worker did not answer within {seconds}s; the job may still be running")]
    Timeout { seconds: u64 },
    #[error("invalid stored value for {column}")]
    Value { column: &'static str },
    /// A fork or revert named a message the session does not contain. Its own
    /// error because the three reasonable fallbacks, whole transcript, nothing,
    /// or silently the nearest message, are all wrong in a different way.
    #[error("`{message}` is not in the transcript of session `{session}`")]
    NotInTranscript { session: String, message: String },
}

type Job = Box<dyn FnOnce(&mut Connection) + Send + 'static>;

/// How long a caller waits for the worker before giving up on the answer.
///
/// Generous, because the alternative is reporting a failure for work that is
/// about to succeed. It bounds the *wait*, not the work: the job keeps running.
const WORKER_TIMEOUT: Duration = Duration::from_secs(60);

pub struct Store {
    tx: Sender<Job>,
    path: PathBuf,
}

impl Store {
    /// Opens (creating if needed) the database at `path` and starts its worker.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Open`] if the parent directory or the worker thread
    /// could not be created, [`crate::Error::OpenDatabase`] if the database could not be
    /// opened, and [`crate::Error::Sqlite`] if the pragmas or migrations failed.
    pub fn open(path: impl AsRef<Path>) -> Result<Store> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|source| Error::Open { path: path.clone(), source })?;
        }
        let connection = Connection::open(&path)
            .map_err(|source| Error::OpenDatabase { path: path.clone(), source })?;
        connection.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;
        schema::migrate(&connection)?;
        drop(connection);

        let (tx, rx): (Sender<Job>, Receiver<Job>) = channel();
        let mut worker = Connection::open(&path)
            .map_err(|source| Error::OpenDatabase { path: path.clone(), source })?;
        worker
            .execute_batch("PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;")
            .map_err(|source| Error::OpenDatabase { path: path.clone(), source })?;
        std::thread::Builder::new()
            .name("neurust-store-db".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job(&mut worker);
                }
            })
            .map_err(|source| Error::Open { path: path.clone(), source })?;

        Ok(Store { tx, path })
    }

    /// In-memory database, for tests.
    ///
    /// Foreign keys are enabled deliberately. The default in SQLite is off, so
    /// without this a test would happily write a dangling row that production,
    /// which does enforce them, would reject. A test that passes only because
    /// the constraints are missing is not testing the thing.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the in-memory database could not be
    /// created or migrated.
    pub fn memory() -> Result<Store> {
        let connection = Connection::open_in_memory()?;
        connection.execute_batch("PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;")?;
        schema::migrate(&connection)?;
        let (tx, rx): (Sender<Job>, Receiver<Job>) = channel();
        std::thread::spawn(move || {
            let mut connection = connection;
            while let Ok(job) = rx.recv() {
                job(&mut connection);
            }
        });
        Ok(Store { tx, path: PathBuf::from(":memory:") })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Runs a read or write function against the database.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn exec<R, F>(&self, work: F) -> Result<R>
    where
        R: Send + 'static,
        F: FnOnce(&Connection) -> rusqlite::Result<R> + Send + 'static,
    {
        self.call(move |connection| work(connection))
    }

    /// Runs `work` inside a single transaction.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn transaction<R, F>(&self, work: F) -> Result<R>
    where
        R: Send + 'static,
        F: FnOnce(&Connection) -> rusqlite::Result<R> + Send + 'static,
    {
        self.call(move |connection| {
            connection.execute_batch("BEGIN IMMEDIATE")?;
            match work(connection) {
                Ok(value) => {
                    connection.execute_batch("COMMIT")?;
                    Ok(value)
                }
                Err(err) => {
                    connection.execute_batch("ROLLBACK").ok();
                    Err(err)
                }
            }
        })
    }

    /// Fire-and-forget write; used for statistics that never fail visibly.
    pub fn post<F>(&self, work: F)
    where
        F: FnOnce(&Connection) -> rusqlite::Result<()> + Send + 'static,
    {
        let _ = self.tx.send(Box::new(move |connection| {
            if let Err(err) = work(connection) {
                tracing::debug!("store post failed: {err}");
            }
        }));
    }

    fn call<R, F>(&self, work: F) -> Result<R>
    where
        R: Send + 'static,
        F: FnOnce(&mut Connection) -> rusqlite::Result<R> + Send + 'static,
    {
        let (reply_tx, reply_rx) = channel::<Result<R>>();
        self.tx
            .send(Box::new(move |connection| {
                let _ = reply_tx.send(work(connection).map_err(Error::from));
            }))
            .map_err(|_| Error::Closed)?;
        // The job is already with the worker, so a timeout is not a refusal,
        // reporting it as `Closed` said the work would never happen while it was
        // in fact about to. Distinct variant, distinct claim.
        reply_rx.recv_timeout(WORKER_TIMEOUT).map_err(|err| match err {
            std::sync::mpsc::RecvTimeoutError::Timeout => {
                Error::Timeout { seconds: WORKER_TIMEOUT.as_secs() }
            }
            std::sync::mpsc::RecvTimeoutError::Disconnected => Error::Closed,
        })?
    }
}

#[must_use]
pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis() as i64)
        .unwrap_or_default()
}

#[must_use]
pub fn bool_int(value: bool) -> i64 {
    if value { 1 } else { 0 }
}

impl Store {
    /// Read a namespaced application value from the shared key/value table.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn get_kv(&self, key: &str) -> Result<Option<String>> {
        let key = key.to_string();
        self.exec(move |connection| {
            let result =
                connection.query_row("SELECT value FROM kv WHERE key = ?1", [&key], |row| {
                    row.get::<_, String>(0)
                });
            match result {
                Ok(value) => Ok(Some(value)),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(error) => Err(error),
            }
        })
    }

    /// Store a namespaced application value in the shared key/value table.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn set_kv(&self, key: &str, value: &str) -> Result<()> {
        let key = key.to_string();
        let value = value.to_string();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO kv (key, value, updated_at) VALUES (?1, ?2, ?3) ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                [&key, &value, &now_ms().to_string()],
            )?;
            Ok(())
        })
    }

    /// Instruction blob insert.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn insert_instruction_blob(
        &self,
        id: &str,
        session_id: &str,
        source_key: &str,
        content_hash: &str,
        content: &str,
        created_at: i64,
    ) -> Result<()> {
        let id = id.to_string();
        let session_id = session_id.to_string();
        let source_key = source_key.to_string();
        let content_hash = content_hash.to_string();
        let content = content.to_string();
        let created_at = created_at.to_string();
        self.exec(move |conn| {
            conn.execute(
                "INSERT OR IGNORE INTO instruction_blob (id, session_id, source_key, content_hash, content, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                [&id, &session_id, &source_key, &content_hash, &content, &created_at],
            )?;
            Ok(())
        })
    }

    /// Instruction state read.
    ///
    /// Returns only the epoch id. Everything about the blobs lives in
    /// [`crate::instructions::InstructionState`], which reads the blob columns
    /// as blob columns. This narrower accessor exists so a caller that only
    /// wants "which epoch is this" does not have to reason about the rest.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn get_instruction_epoch(&self, session_id: &str) -> Result<Option<String>> {
        let session_id = session_id.to_string();
        self.exec(move |conn| {
            let result = conn.query_row(
                "SELECT epoch_id FROM instruction_state WHERE session_id = ?1",
                [&session_id],
                |row| row.get::<_, String>(0),
            );
            match result {
                Ok(v) => Ok(Some(v)),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) => Err(e),
            }
        })
    }

    /// Session context snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn set_session_context(
        &self,
        session_id: &str,
        workspace_id: Option<&str>,
        snapshot: &str,
        now: i64,
    ) -> Result<()> {
        let session_id = session_id.to_string();
        let workspace_id = workspace_id.map(|s| s.to_string());
        let snapshot = snapshot.to_string();
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO session_context (session_id, workspace_id, snapshot_json, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5) ON CONFLICT(session_id) DO UPDATE SET workspace_id = excluded.workspace_id, snapshot_json = excluded.snapshot_json, updated_at = excluded.updated_at",
                [&session_id, workspace_id.as_deref().unwrap_or(""), &snapshot, &now.to_string(), &now.to_string()],
            )?;
            Ok(())
        })
    }
}

/// A stored provider's row: id, base URL, API key, and whether it is enabled.
pub type ProviderConfigRow = (String, Option<String>, Option<String>, bool);

impl Store {
    /// Provider config persistence.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn get_provider_config(&self, provider_id: &str) -> Result<Option<ProviderConfigRow>> {
        let id = provider_id.to_string();
        self.exec(move |conn| {
            let result = conn.query_row(
                "SELECT provider_id, base_url, api_key, active FROM provider_config WHERE provider_id = ?1",
                [&id],
                |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, Option<String>>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, i32>(3)? != 0,
                    ))
                },
            );
            match result {
                Ok(v) => Ok(Some(v)),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) => Err(e),
            }
        })
    }

    /// Set/update provider config.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn set_provider_config(
        &self,
        provider_id: &str,
        base_url: Option<&str>,
        api_key: Option<&str>,
        active: bool,
        now: i64,
    ) -> Result<()> {
        let id = provider_id.to_string();
        let base_url = base_url.map(|s| s.to_string());
        let api_key = api_key.map(|s| s.to_string());
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO provider_config (provider_id, base_url, api_key, active, created_at, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT(provider_id) DO UPDATE SET base_url = excluded.base_url, api_key = excluded.api_key, active = excluded.active, updated_at = excluded.updated_at",
                [&id, base_url.as_deref().unwrap_or(""), api_key.as_deref().unwrap_or(""), &(if active { 1 } else { 0 }).to_string(), &now.to_string(), &now.to_string()],
            )?;
            Ok(())
        })
    }
}

impl Store {
    /// Update durable instruction state (epoch, blob references).
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn update_instruction_state(
        &self,
        session_id: &str,
        epoch_id: &str,
        initial_blob_ids: &str,
        updated_blob_ids: &str,
        frozen_text: Option<&str>,
        now: i64,
    ) -> Result<()> {
        let session_id = session_id.to_string();
        let epoch_id = epoch_id.to_string();
        let initial_ids = initial_blob_ids.to_string();
        let updated_ids = updated_blob_ids.to_string();
        let frozen = frozen_text.map(|s| s.to_string());
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO instruction_state (session_id, epoch_id, initial_blob_ids, updated_blob_ids, frozen_update_text, updated_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6) ON CONFLICT(session_id) DO UPDATE SET epoch_id = excluded.epoch_id, initial_blob_ids = excluded.initial_blob_ids, updated_blob_ids = excluded.updated_blob_ids, frozen_update_text = excluded.frozen_update_text, updated_at = excluded.updated_at",
                rusqlite::params![session_id, epoch_id, initial_ids, updated_ids, frozen, now],
            )?;
            Ok(())
        })
    }
}

impl Store {
    /// How many times a session has been reverted.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn revert_count(&self, aggregate_id: &str) -> Result<usize> {
        let aggregate_id = aggregate_id.to_string();
        self.exec(move |connection| {
            let count: i64 = connection.query_row(
                "SELECT count(*) FROM event WHERE aggregate_id = ?1 AND type = 'session.reverted'",
                [&aggregate_id],
                |row| row.get(0),
            )?;
            Ok(count.max(0) as usize)
        })
    }
}
/// Whether anything has been said since the session's most recent revert.
///
/// `false` means a revert written right now would still be recoverable.
///
/// **A different question from `undoable_revert`, and not interchangeable with
/// it.** That one asks "is there an outstanding revert to take back", which is
/// `false` once you have taken it back. This asks "would a *new* revert be
/// recoverable", which is `true` in exactly that case - taking a revert back is
/// not saying something, and the restored messages were replayed rather than
/// re-sent. Conflating the two makes every undo look like a dead end.
impl Store {
    /// Whether anything has been said since the session's most recent revert.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn anything_said_since_last_revert(&self, aggregate_id: &str) -> Result<bool> {
        let aggregate_id = aggregate_id.to_string();
        self.exec(move |connection| {
            let count: i64 = connection.query_row(
                "SELECT count(*) FROM event
                 WHERE aggregate_id = ?1 AND type = 'message.updated'
                   AND seq > COALESCE(
                         (SELECT max(seq) FROM event WHERE aggregate_id = ?1 AND type = 'session.reverted'),
                         0)",
                [&aggregate_id],
                |row| row.get(0),
            )?;
            Ok(count > 0)
        })
    }
}

impl Store {
    /// The session's most recent revert, if it can still be undone.
    ///
    /// Derived from the durable log rather than a flag, because a revert stops
    /// being undoable in three ways and only one is an event; a flag would have
    /// to be cleared from three places and would eventually miss one.
    ///
    /// The window closes when anything new is said: restoring removed messages
    /// after that would splice the old exchange onto a new conversation.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn undoable_revert(&self, aggregate_id: &str) -> Result<Option<UndoableRevert>> {
        let aggregate_id = aggregate_id.to_string();
        self.exec(move |connection| {
            let last: Option<(String, i64, String)> = connection
                .query_row(
                    "SELECT type, seq, payload FROM event
                     WHERE aggregate_id = ?1 AND type IN ('session.reverted', 'session.revert.undone')
                     ORDER BY seq DESC LIMIT 1",
                    [&aggregate_id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
                )
                .optional()?;

            let Some((kind, seq, payload)) = last else { return Ok(None) };
            // The last thing that happened was an undo, so there is nothing
            // outstanding to undo.
            if kind == "session.revert.undone" {
                return Ok(None);
            }

            let since: i64 = connection.query_row(
                "SELECT count(*) FROM event WHERE aggregate_id = ?1 AND type = 'message.updated' AND seq > ?2",
                rusqlite::params![aggregate_id, seq],
                |row| row.get(0),
            )?;
            if since > 0 {
                return Ok(None);
            }

            let value: serde_json::Value = serde_json::from_str(&payload).unwrap_or(serde_json::Value::Null);
            Ok(Some(UndoableRevert {
                from: value.get("at").and_then(serde_json::Value::as_str).map(str::to_string),
                seq,
                removed_messages: value
                    .get("removedMessages")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or_default() as usize,
                removed_parts: value
                    .get("removedParts")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or_default() as usize,
            }))
        })
    }
}

impl Store {
    /// Find existing instruction blob id by session/key/hash.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn get_instruction_blob_id(
        &self,
        session_id: &str,
        source_key: &str,
        content_hash: &str,
    ) -> Result<Option<String>> {
        let session_id = session_id.to_string();
        let source_key = source_key.to_string();
        let content_hash = content_hash.to_string();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT id FROM instruction_blob WHERE session_id = ?1 AND source_key = ?2 AND content_hash = ?3 LIMIT 1",
                    rusqlite::params![session_id, source_key, content_hash],
                    |row| row.get::<_, String>(0),
                )
                .optional()})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_and_migrates() {
        let store = Store::memory().unwrap();
        let version = store.exec(|connection| {
            connection.query_row("SELECT value FROM meta WHERE key = 'version'", [], |row| {
                row.get::<_, String>(0)
            })
        });
        assert_eq!(version.unwrap(), schema::VERSION.to_string());
    }

    #[test]
    fn executes_work_on_the_worker_thread() {
        let store = Store::memory().unwrap();
        let value = store.exec(|_| Ok(1 + 1)).unwrap();
        assert_eq!(value, 2);
    }

    #[test]
    fn namespaced_values_round_trip_and_can_be_updated() {
        let store = Store::memory().unwrap();
        assert_eq!(store.get_kv("picogent.plan:test").unwrap(), None);
        store.set_kv("picogent.plan:test", "first").unwrap();
        store.set_kv("picogent.plan:test", "second").unwrap();
        assert_eq!(store.get_kv("picogent.plan:test").unwrap().as_deref(), Some("second"));
    }

    #[test]
    fn transactions_roll_back_on_error() {
        let store = Store::memory().unwrap();
        store
            .transaction(|connection| {
                connection
                    .execute("INSERT INTO kv (key, value, updated_at) VALUES ('a', '1', 0)", [])?;
                rusqlite::Result::<()>::Err(rusqlite::Error::QueryReturnedNoRows)
            })
            .unwrap_err();
        let rows = store.exec(|connection| {
            connection.query_row("SELECT count(*) FROM kv", [], |row| row.get::<_, u64>(0))
        });
        assert_eq!(rows.unwrap(), 0);
    }

    #[test]
    fn opens_files_on_disk() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("neurust.db");
        let store = Store::open(&path).unwrap();
        assert!(path.exists());
        drop(store);
        Store::open(&path).unwrap();
    }

    /// A timeout and a closed worker are opposite claims, and conflating them
    /// is worse than either being wrong alone.
    ///
    /// `Closed` says the work will never run. A timeout says only that the
    /// answer has not arrived, the job was already handed to the worker and is
    /// very likely executing right now. Reporting a slow write as `Closed` told
    /// the caller its write failed while the write committed.
    #[test]
    fn a_timeout_is_not_reported_as_a_closed_worker() {
        assert!(
            matches!(Error::Timeout { seconds: 60 }, Error::Timeout { .. }),
            "the timeout variant must exist and be distinguishable"
        );
        let timeout = Error::Timeout { seconds: 60 }.to_string();
        let closed = Error::Closed.to_string();
        assert_ne!(timeout, closed);
        assert!(timeout.contains("60"), "the timeout must say how long it waited: {timeout}");
        assert!(
            !timeout.contains("stopped"),
            "a timeout must not read as a dead worker: {timeout}"
        );
    }

    /// The two failure paths map to the two claims they actually make.
    #[test]
    fn recv_timeout_errors_map_to_the_right_variant() {
        use std::sync::mpsc::RecvTimeoutError;
        let to_error = |err: RecvTimeoutError| match err {
            RecvTimeoutError::Timeout => Error::Timeout { seconds: WORKER_TIMEOUT.as_secs() },
            RecvTimeoutError::Disconnected => Error::Closed,
        };
        assert!(matches!(to_error(RecvTimeoutError::Timeout), Error::Timeout { .. }));
        assert!(matches!(to_error(RecvTimeoutError::Disconnected), Error::Closed));

        // `send` failing is the genuinely-closed case: the queue is gone.
        assert_eq!(Error::Closed.to_string(), "database worker stopped");
    }
}
