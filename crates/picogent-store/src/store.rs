//! Database actor. All rusqlite work happens on a dedicated thread so the async
//! runtime never blocks on a commit; callers just wait on a reply channel.

use crate::schema;
use rusqlite::{Connection, OptionalExtension};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, Sender};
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
    #[error("invalid stored value for {column}")]
    Value { column: &'static str },
}

type Job = Box<dyn FnOnce(&mut Connection) + Send + 'static>;

pub struct Store {
    tx: Sender<Job>,
    path: PathBuf,
}

impl Store {
    /// Opens (creating if needed) the database at `path` and starts its worker.
    pub fn open(path: impl AsRef<Path>) -> Result<Store> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| Error::Open { path: path.clone(), source })?;
        }
        let connection = Connection::open(&path).map_err(|source| Error::OpenDatabase { path: path.clone(), source })?;
        connection.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;
        schema::migrate(&connection)?;
        drop(connection);

        let (tx, rx): (Sender<Job>, Receiver<Job>) = channel();
        let mut worker = Connection::open(&path).map_err(|source| Error::OpenDatabase { path: path.clone(), source })?;
        worker
            .execute_batch("PRAGMA foreign_keys = ON; PRAGMA busy_timeout = 5000;")
            .map_err(|source| Error::OpenDatabase { path: path.clone(), source })?;
        std::thread::Builder::new()
            .name("picogent-db".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    job(&mut worker);
                }
            })
            .map_err(|source| Error::Open { path: path.clone(), source })?;

        Ok(Store { tx, path })
    }

    /// In-memory database, for tests.
    pub fn memory() -> Result<Store> {
        let connection = Connection::open_in_memory()?;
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

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Runs a read or write function against the database.
    pub fn exec<R, F>(&self, work: F) -> Result<R>
    where
        R: Send + 'static,
        F: FnOnce(&Connection) -> rusqlite::Result<R> + Send + 'static,
    {
        self.call(move |connection| work(connection))
    }

    /// Runs `work` inside a single transaction.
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
        reply_rx.recv_timeout(Duration::from_secs(60)).map_err(|_| Error::Closed)?
    }
}

pub fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_millis() as i64)
        .unwrap_or_default()
}

pub fn bool_int(value: bool) -> i64 {
    if value {
        1
    } else {
        0
    }
}

impl Store {
    /// Insert a session inbox item (durable admission).
    pub fn insert_inbox(&self, id: &str, session_id: &str, typ: &str, payload: &str, meta: Option<&str>, enqueued_at: i64) -> Result<()> {
        let id = id.to_string();
        let session_id = session_id.to_string();
        let typ = typ.to_string();
        let payload = payload.to_string();
        let meta = meta.map(|m| m.to_string()).unwrap_or_else(|| "{}".to_string());
        let enqueued_at = enqueued_at.to_string();
        self.exec(move |conn| {
            conn.execute(
                "INSERT INTO session_inbox (id, session_id, type, payload, metadata, enqueued_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                [&id, &session_id, &typ, &payload, &meta, &enqueued_at],
            )?;
            Ok(())
        })
    }

    /// Mark an inbox item delivered.
    pub fn deliver_inbox(&self, id: &str, session_id: &str, delivered_at: i64) -> Result<()> {
        let id = id.to_string();
        let session_id = session_id.to_string();
        let delivered_at = delivered_at.to_string();
        self.exec(move |conn| {
            conn.execute("UPDATE session_inbox SET delivered_at = ?1 WHERE id = ?2 AND session_id = ?3", [&delivered_at, &id, &session_id])?;
            Ok(())
        })
    }

    /// Pending inbox for session.
    pub fn pending_inbox(&self, session_id: &str) -> Result<Vec<(String, String, String)>> {
        let session_id = session_id.to_string();
        self.exec(move |conn| {
            let mut stmt = conn.prepare("SELECT id, type, payload FROM session_inbox WHERE session_id = ?1 AND delivered_at IS NULL AND cancelled_at IS NULL ORDER BY enqueued_at ASC")?;
            let mut result = Vec::new();
            let rows = stmt.query_map([&session_id], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?))
            })?;
            for row in rows {
                result.push(row?);
            }
            Ok(result)
        })
    }

    /// Instruction blob insert.
    pub fn insert_instruction_blob(&self, id: &str, session_id: &str, source_key: &str, content_hash: &str, content: &str, created_at: i64) -> Result<()> {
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
    pub fn get_instruction_state(&self, session_id: &str) -> Result<Option<String>> {
        let session_id = session_id.to_string();
        self.exec(move |conn| {
            let result = conn.query_row("SELECT epoch_id FROM instruction_state WHERE session_id = ?1", [&session_id], |row| row.get::<_, String>(0));
            match result {
                Ok(v) => Ok(Some(v)),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) => Err(e.into()),
            }
        })
    }

    /// Session context snapshot.
    pub fn set_session_context(&self, session_id: &str, workspace_id: Option<&str>, snapshot: &str, now: i64) -> Result<()> {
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

impl Store {
    /// Provider config persistence.
    pub fn get_provider_config(&self, provider_id: &str) -> Result<Option<(String, Option<String>, Option<String>, bool)>> {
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
                Err(e) => Err(e.into()),
            }
        })
    }

    /// Set/update provider config.
    pub fn set_provider_config(&self, provider_id: &str, base_url: Option<&str>, api_key: Option<&str>, active: bool, now: i64) -> Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opens_and_migrates() {
        let store = Store::memory().unwrap();
        let version = store.exec(|connection| {
            connection.query_row("SELECT value FROM meta WHERE key = 'version'", [], |row| row.get::<_, String>(0))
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
    fn transactions_roll_back_on_error() {
        let store = Store::memory().unwrap();
        store
            .transaction(|connection| {
                connection.execute("INSERT INTO kv (key, value, updated_at) VALUES ('a', '1', 0)", [])?;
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
        let path = dir.path().join("picogent.db");
        let store = Store::open(&path).unwrap();
        assert!(path.exists());
        drop(store);
        Store::open(&path).unwrap();
    }
}

impl Store {
    /// Fetch a single inbox item by id and session.
    pub fn get_inbox_item(&self, id: &str, session_id: &str) -> Result<Option<(String, String, String, Option<i64>, Option<i64>)>> {
        let id = id.to_string();
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT id, type, payload, delivered_at, cancelled_at FROM session_inbox WHERE id = ?1 AND session_id = ?2",
                    rusqlite::params![id, session_id],
                    |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?, row.get::<_, Option<i64>>(3)?, row.get::<_, Option<i64>>(4)?)),
                )
                .optional()
                .map_err(Into::into)
        })
    }

    /// List all undelivered inbox items for session.
    pub fn list_inbox_undelivered(&self, session_id: &str) -> Result<Vec<(String, String, String)>> {
        self.pending_inbox(session_id)
    }

    /// Update durable instruction state (epoch, blob references).
    pub fn update_instruction_state(&self, session_id: &str, epoch_id: &str, initial_blob_ids: &str, updated_blob_ids: &str, frozen_text: Option<&str>, now: i64) -> Result<()> {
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

    /// Find existing instruction blob id by session/key/hash.
    pub fn get_instruction_blob_id(&self, session_id: &str, source_key: &str, content_hash: &str) -> Result<Option<String>> {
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
                .optional()
                .map_err(Into::into)
        })
    }

    /// Replay durable inbox events for a session (after optional timestamp).
    pub fn replay_inbox(&self, session_id: &str, after: Option<i64>) -> Result<Vec<(String, String, String, Option<i64>, Option<i64>, i64)>> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            if let Some(t) = after {
                let sql = "SELECT id, type, payload, delivered_at, cancelled_at, enqueued_at FROM session_inbox WHERE session_id = ?1 AND enqueued_at > ?2 ORDER BY enqueued_at ASC";
                let mut stmt = connection.prepare(sql)?;
                let rows = stmt.query_map(rusqlite::params![session_id, t], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?))
                })?;
                rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
            } else {
                let sql = "SELECT id, type, payload, delivered_at, cancelled_at, enqueued_at FROM session_inbox WHERE session_id = ?1 ORDER BY enqueued_at ASC";
                let mut stmt = connection.prepare(sql)?;
                let rows = stmt.query_map([session_id.clone()], |row| {
                    Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?))
                })?;
                rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
            }
        })
    }

    /// Insert a durable session event (replay projection).
    pub fn insert_session_event(&self, session_id: &str, event_kind: &str, payload: &str, sequence: i32) -> Result<()> {
        let session_id = session_id.to_string();
        let event_kind = event_kind.to_string();
        let payload = payload.to_string();
        let created_at = now_ms();
        self.exec(move |connection| {
            let event_id = format!("evt_{}_{}", session_id, created_at);
            connection.execute(
                "INSERT INTO session_event (id, session_id, event_kind, sequence, payload, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                [&event_id, &session_id, &event_kind, &sequence.to_string(), &payload, &created_at.to_string()],
            )?;
            Ok(())
        })
    }

    /// Replay projection: durable session events (execution, inbox, instructions, etc.).
    pub fn replay_project(&self, session_id: &str, after: Option<i64>) -> Result<Vec<(String, String, String, Option<i64>)>> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let sql = if after.is_some() {
                "SELECT id, event_kind, payload, created_at FROM session_event WHERE session_id = ?1 AND created_at > ?2 ORDER BY created_at ASC"
            } else {
                "SELECT id, event_kind, payload, created_at FROM session_event WHERE session_id = ?1 ORDER BY created_at ASC"
            };
            let mut stmt = connection.prepare(sql)?;
            let collect_row = |row: &rusqlite::Row| -> rusqlite::Result<(String, String, String, Option<i64>)> {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?, row.get::<_, Option<i64>>(3)?))
            };
            let result: Vec<_> = if let Some(t) = after {
                let rows = stmt.query_map(rusqlite::params![session_id, t], collect_row)?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            } else {
                let rows = stmt.query_map([session_id.clone()], collect_row)?;
                rows.collect::<rusqlite::Result<Vec<_>>>()?
            };
            Ok(result)
        })
    }
}
