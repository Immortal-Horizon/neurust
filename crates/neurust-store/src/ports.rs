//! The engine's durability ports, implemented on SQLite.
//!
//! The engine names four traits and knows nothing about this crate. This module
//! is where the traits meet the database.
//!
//! ## The projection
//!
//! The engine says what a fact means, in [`neurust_core::log::project`]; this crate
//! says how to write that meaning down. The halves can disagree only one way: this
//! crate can write a projection the engine did not ask for, never the other way
//! round.
//!
//! ## The transaction
//!
//! Appending a fact and applying its projection is one write. Both happen in
//! the same transaction, so a projection that fails takes the fact with it and a
//! fact that fails leaves no half-written row behind.

use crate::store::Store;
use neurust_core::log::{
    Delivery, Event, EventLog, EventPage, ExecutionClaim, Inbox, InboxItem, Projection,
    ProjectionSink, State, Transcript, UndoableRevert,
};
use neurust_core::model::{MessageWithParts, Project, SavedPermission, Session};
#[cfg(feature = "shell-jobs")]
use neurust_shell::{Job, ShellJobStore, StoredJob};
use std::sync::Arc;

/// An engine error, as SQLite's.
///
/// The transaction closure speaks SQLite's error type, so the engine's error
/// is spelled out in it rather than the other way round: the store's error
/// has a `Sqlite` variant, and this is not one of those.
fn json_error(message: String) -> rusqlite::Error {
    rusqlite::Error::ToSqlConversionFailure(Box::new(std::io::Error::other(message)))
}

/// Anything that failed, as the engine's error.
///
/// Generic because the store's own error and SQLite's are different types, and
/// the engine wants neither.
fn engine_error(err: impl std::fmt::Display) -> neurust_core::Error {
    neurust_core::Error::Storage(err.to_string())
}

/// This store, as the engine's log.
#[must_use]
pub fn log(store: &Arc<Store>) -> Arc<dyn EventLog> {
    Arc::clone(store) as Arc<dyn EventLog>
}

/// This store, as the engine's read model.
#[must_use]
pub fn transcript(store: &Arc<Store>) -> Arc<dyn Transcript> {
    Arc::clone(store) as Arc<dyn Transcript>
}

/// This store, as the engine's queue.
#[must_use]
pub fn inbox(store: &Arc<Store>) -> Arc<dyn Inbox> {
    Arc::clone(store) as Arc<dyn Inbox>
}

/// This store, as the engine's state.
#[must_use]
pub fn state(store: &Arc<Store>) -> Arc<dyn State> {
    Arc::clone(store) as Arc<dyn State>
}

/// The engine's handle over this store.
///
/// One handle for all persistence ports, because the engine holds one thing.
/// The ports all read and write the same database, so exposing each as a
/// separate handle would mean multiple connections to one file.
#[must_use]
pub fn storage(store: &Arc<Store>) -> Arc<neurust_core::log::Storage> {
    Arc::new(neurust_core::log::Storage::new(
        Arc::clone(store) as Arc<dyn EventLog>,
        Arc::clone(store) as Arc<dyn Transcript>,
        Arc::clone(store) as Arc<dyn Inbox>,
        Arc::clone(store) as Arc<dyn State>,
        Arc::clone(store) as Arc<dyn neurust_core::log::PermissionStore>,
        Arc::clone(store) as Arc<dyn neurust_core::log::InstructionStore>,
        Arc::clone(store) as Arc<dyn neurust_core::log::SessionPolicyStore>,
    ))
}

#[cfg(feature = "shell-jobs")]
impl ShellJobStore for Store {
    fn load(&self) -> neurust_core::Result<Vec<StoredJob>> {
        let rows = self
            .exec(|connection| {
                let mut statement = connection.prepare(
                    "SELECT job_json, owner_epoch FROM shell_job ORDER BY started_at DESC, id DESC",
                )?;
                let rows = statement.query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                })?;
                rows.collect::<rusqlite::Result<Vec<_>>>()
            })
            .map_err(engine_error)?;
        rows.into_iter()
            .map(|(json, owner_epoch)| {
                let job = serde_json::from_str(&json)
                    .map_err(|error| neurust_core::Error::Storage(error.to_string()))?;
                Ok(StoredJob { job, owner_epoch })
            })
            .collect()
    }

    fn save(&self, job: &Job, owner_epoch: &str) -> neurust_core::Result<()> {
        let json = serde_json::to_string(job)
            .map_err(|error| neurust_core::Error::Storage(error.to_string()))?;
        let id = job.id.clone();
        let session_id = job.session_id.clone();
        let owner_epoch = owner_epoch.to_owned();
        let started_at = i64::try_from(job.started_at).unwrap_or(i64::MAX);
        let updated_at = crate::store::now_ms();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO shell_job (id, session_id, owner_epoch, job_json, started_at, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(id) DO UPDATE SET
                    session_id = excluded.session_id,
                    owner_epoch = excluded.owner_epoch,
                    job_json = excluded.job_json,
                    started_at = excluded.started_at,
                    updated_at = excluded.updated_at",
                rusqlite::params![id, session_id, owner_epoch, json, started_at, updated_at],
            )?;
            Ok(())
        })
        .map_err(engine_error)
    }

    fn remove(&self, id: &str) -> neurust_core::Result<()> {
        let id = id.to_owned();
        self.exec(move |connection| {
            connection.execute("DELETE FROM shell_job WHERE id = ?1", [id])?;
            Ok(())
        })
        .map_err(engine_error)
    }
}

impl EventLog for Store {
    fn append(&self, session_id: &str, kind: &str, payload: &str) -> neurust_core::Result<Event> {
        let session_id = session_id.to_string();
        let kind = kind.to_string();
        let payload = payload.to_string();
        let created_at = crate::store::now_ms();

        self.transaction(move |connection| {
            // Allocate the next sequence. `RETURNING` gives it back without a
            // second round-trip and keeps the counter authoritative.
            let seq: i64 = connection.query_row(
                "INSERT INTO event_sequence (aggregate_id, seq) VALUES (?1, 1)
                 ON CONFLICT(aggregate_id) DO UPDATE SET seq = seq + 1
                 RETURNING seq",
                [&session_id],
                |row| row.get(0),
            )?;

            // The id embeds the sequence, so it is unique by construction and
            // sorts into replay order. A timestamp would collide.
            let id = format!("evt_{session_id}_{seq}");
            connection.execute(
                "INSERT INTO event (id, aggregate_id, seq, type, payload, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![id, session_id, seq, kind, payload, created_at],
            )?;

            // The projection, in the same transaction. A failure here rolls
            // the fact back with it.
            let projection = neurust_core::log::project(&session_id, seq, &kind, &payload)
                .map_err(|err| json_error(err.to_string()))?;
            if let Some(projection) = projection {
                crate::project::write_projection(connection, &projection)?;
            }

            Ok(Event { id, aggregate_id: session_id, seq, kind, payload, created_at })
        })
        .map_err(engine_error)
    }

    fn read_after(
        &self,
        session_id: &str,
        after: i64,
        limit: usize,
    ) -> neurust_core::Result<EventPage> {
        self.events_after(session_id, after, limit).map_err(engine_error)
    }

    fn cursor(&self, session_id: &str) -> neurust_core::Result<i64> {
        self.event_cursor(session_id).map_err(engine_error)
    }

    fn count_of_kind(&self, session_id: &str, kind: &str) -> neurust_core::Result<i64> {
        self.count_events_of_kind(session_id, kind).map_err(engine_error)
    }

    fn count(&self, kind: Option<&str>) -> neurust_core::Result<u64> {
        self.count_events(kind).map_err(engine_error)
    }

    fn rebuild(&self, session_id: &str) -> neurust_core::Result<usize> {
        self.rebuild_projection(session_id).map_err(engine_error)
    }

    fn revert_count(&self, session_id: &str) -> neurust_core::Result<usize> {
        self.revert_count(session_id).map_err(engine_error)
    }

    fn anything_said_since_last_revert(&self, session_id: &str) -> neurust_core::Result<bool> {
        self.anything_said_since_last_revert(session_id).map_err(engine_error)
    }

    fn undoable_revert(&self, session_id: &str) -> neurust_core::Result<Option<UndoableRevert>> {
        self.undoable_revert(session_id).map_err(engine_error)
    }

    fn execution_claims(&self) -> neurust_core::Result<Vec<ExecutionClaim>> {
        self.execution_claims().map_err(engine_error)
    }

    fn resume_execution_claim(
        &self,
        session_id: &str,
        expected_execution_id: i64,
        pending_input_id: &str,
        payload: &str,
    ) -> neurust_core::Result<Option<Event>> {
        self.resume_execution_claim(session_id, expected_execution_id, pending_input_id, payload)
            .map_err(engine_error)
    }

    fn abandon_execution_claim(
        &self,
        session_id: &str,
        expected_execution_id: i64,
        undelivered_payload: &str,
        delivered_payload: &str,
    ) -> neurust_core::Result<Option<Event>> {
        self.abandon_execution_claim(
            session_id,
            expected_execution_id,
            undelivered_payload,
            delivered_payload,
        )
        .map_err(engine_error)
    }
}

impl ProjectionSink for Store {
    type Tx = rusqlite::Connection;

    fn write_projection(
        &self,
        tx: &mut Self::Tx,
        projection: &Projection,
    ) -> neurust_core::Result<()> {
        crate::project::write_projection(tx, projection).map_err(engine_error)
    }
}

impl Transcript for Store {
    fn ensure_project(&self, directory: &str) -> neurust_core::Result<String> {
        self.ensure_project(directory).map_err(engine_error)
    }

    fn project(&self, id: &str) -> neurust_core::Result<Option<Project>> {
        self.project(id).map_err(engine_error)
    }

    fn create_session(&self, session: &Session) -> neurust_core::Result<()> {
        self.create_session(session).map_err(engine_error)
    }

    fn update_session(&self, session: &Session) -> neurust_core::Result<()> {
        self.update_session(session).map_err(engine_error)
    }

    fn set_session_mode(
        &self,
        id: &str,
        mode: neurust_core::permission::Mode,
    ) -> neurust_core::Result<u64> {
        self.set_session_mode(id, mode).map_err(engine_error)
    }

    fn set_session_pinned(&self, id: &str, pinned: bool) -> neurust_core::Result<()> {
        self.set_session_pinned(id, pinned).map_err(engine_error)
    }

    fn delete_session(&self, id: &str) -> neurust_core::Result<()> {
        self.delete_session(id).map_err(engine_error)
    }

    fn session(&self, id: &str) -> neurust_core::Result<Option<Session>> {
        self.session(id).map_err(engine_error)
    }

    fn sessions(&self, project_id: &str, limit: usize) -> neurust_core::Result<Vec<Session>> {
        self.sessions(project_id, limit).map_err(engine_error)
    }

    fn children_of(&self, session_id: &str) -> neurust_core::Result<Vec<Session>> {
        self.children_of(session_id).map_err(engine_error)
    }

    fn message_exists(&self, session_id: &str, message_id: &str) -> neurust_core::Result<bool> {
        self.message_exists(session_id, message_id).map_err(engine_error)
    }

    fn messages_with_parts(
        &self,
        session_id: &str,
        limit: usize,
    ) -> neurust_core::Result<Vec<MessageWithParts>> {
        self.messages_with_parts(session_id, limit).map_err(engine_error)
    }

    fn messages_page_with_parts(
        &self,
        session_id: &str,
        offset: usize,
        limit: usize,
    ) -> neurust_core::Result<Vec<MessageWithParts>> {
        self.messages_page_with_parts(session_id, offset, limit).map_err(engine_error)
    }

    fn transcript(
        &self,
        session_id: &str,
        upto: Option<&str>,
        limit: usize,
    ) -> neurust_core::Result<Vec<MessageWithParts>> {
        self.transcript(session_id, upto, limit).map_err(engine_error)
    }

    fn transcript_counts(&self, session_id: &str) -> neurust_core::Result<(usize, usize)> {
        self.transcript_counts(session_id).map_err(engine_error)
    }

    fn count_from(
        &self,
        session_id: &str,
        from: Option<&str>,
    ) -> neurust_core::Result<(usize, usize)> {
        self.count_from(session_id, from).map_err(engine_error)
    }
}

impl Inbox for Store {
    fn admit(
        &self,
        id: &str,
        session_id: &str,
        kind: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        at: i64,
    ) -> neurust_core::Result<bool> {
        self.admit_inbox(id, session_id, kind, payload, meta, delivery, at).map_err(engine_error)
    }

    fn admit_prompt(
        &self,
        id: &str,
        session_id: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        at: i64,
    ) -> neurust_core::Result<bool> {
        self.admit_prompt_inbox(id, session_id, payload, meta, delivery, at).map_err(engine_error)
    }

    fn admit_prompt_with_mode(
        &self,
        id: &str,
        session_id: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        mode: neurust_core::permission::Mode,
        at: i64,
    ) -> neurust_core::Result<Option<u64>> {
        self.admit_prompt_inbox_with_mode(id, session_id, payload, meta, delivery, mode, at)
            .map_err(engine_error)
    }

    fn items(&self, session_id: &str) -> neurust_core::Result<Vec<InboxItem>> {
        self.inbox_items(session_id).map_err(engine_error)
    }

    fn item(&self, id: &str, session_id: &str) -> neurust_core::Result<Option<InboxItem>> {
        self.inbox_item(id, session_id).map_err(engine_error)
    }

    fn next(&self, session_id: &str, steers_only: bool) -> neurust_core::Result<Option<InboxItem>> {
        self.next_inbox(session_id, steers_only).map_err(engine_error)
    }

    fn deliver(&self, id: &str, session_id: &str, delivered_at: i64) -> neurust_core::Result<bool> {
        self.deliver_inbox(id, session_id, delivered_at).map_err(engine_error)
    }

    fn deliver_for_execution(
        &self,
        id: &str,
        session_id: &str,
        execution_id: i64,
        delivered_at: i64,
    ) -> neurust_core::Result<bool> {
        self.deliver_inbox_for_execution(id, session_id, execution_id, delivered_at)
            .map_err(engine_error)
    }

    fn cancel(&self, id: &str, session_id: &str, cancelled_at: i64) -> neurust_core::Result<bool> {
        self.cancel_inbox(id, session_id, cancelled_at).map_err(engine_error)
    }

    fn release_for_execution(
        &self,
        id: &str,
        session_id: &str,
        execution_id: i64,
    ) -> neurust_core::Result<bool> {
        self.release_inbox_for_execution(id, session_id, execution_id).map_err(engine_error)
    }

    fn set_delivery(
        &self,
        id: &str,
        session_id: &str,
        delivery: Delivery,
    ) -> neurust_core::Result<bool> {
        self.set_inbox_delivery(id, session_id, delivery).map_err(engine_error)
    }

    fn pending_count(&self, session_id: &str) -> neurust_core::Result<usize> {
        self.pending_inbox_count(session_id).map_err(engine_error)
    }
}

impl neurust_core::log::SessionPolicyStore for Store {
    fn session_sandbox_modes(
        &self,
        session_id: &str,
    ) -> neurust_core::Result<
        std::collections::BTreeMap<String, neurust_core::permission::SandboxSelection>,
    > {
        self.session_sandbox_modes(session_id).map_err(engine_error)
    }

    fn set_session_sandbox_modes(
        &self,
        session_id: &str,
        modes: std::collections::BTreeMap<String, neurust_core::permission::SandboxSelection>,
    ) -> neurust_core::Result<u64> {
        self.set_session_sandbox_modes(session_id, modes).map_err(engine_error)
    }
}

impl State for Store {
    fn kv_get(&self, key: &str) -> neurust_core::Result<Option<serde_json::Value>> {
        self.kv_get(key).map_err(engine_error)
    }

    fn kv_set(&self, key: &str, value: &serde_json::Value) -> neurust_core::Result<()> {
        self.kv_set(key, value).map_err(engine_error)
    }

    fn kv_remove(&self, key: &str) -> neurust_core::Result<()> {
        self.kv_remove(key).map_err(engine_error)
    }
}

impl neurust_core::log::PermissionStore for Store {
    fn saved_permissions(&self, project_id: &str) -> neurust_core::Result<Vec<SavedPermission>> {
        self.saved_permissions(project_id).map_err(engine_error)
    }

    fn save_permission(
        &self,
        project_id: &str,
        action: &str,
        resources: &[String],
    ) -> neurust_core::Result<()> {
        self.save_permission(project_id, action, resources).map_err(engine_error)
    }

    fn delete_saved_permission(&self, id: &str) -> neurust_core::Result<()> {
        self.delete_saved_permission(id).map_err(engine_error)
    }
}

impl neurust_core::log::InstructionStore for Store {
    fn session_instruction_grants(&self, session_id: &str) -> neurust_core::Result<Vec<String>> {
        self.session_instruction_grants(session_id).map_err(engine_error)
    }

    fn grant_session_instruction_file(
        &self,
        session_id: &str,
        path: &str,
    ) -> neurust_core::Result<()> {
        self.grant_session_instruction_file(session_id, path).map_err(engine_error)
    }

    fn instruction_state(
        &self,
        session_id: &str,
    ) -> neurust_core::Result<Option<neurust_core::log::InstructionState>> {
        self.instruction_state(session_id).map_err(engine_error)
    }

    fn put_instruction_state(
        &self,
        state: &neurust_core::log::InstructionState,
    ) -> neurust_core::Result<()> {
        self.put_instruction_state(state).map_err(engine_error)
    }

    fn clear_instruction_state(&self, session_id: &str) -> neurust_core::Result<bool> {
        self.clear_instruction_state(session_id).map_err(engine_error)
    }

    fn advance_instruction_epoch(
        &self,
        session_id: &str,
        epoch_id: &str,
        frozen: Option<&str>,
    ) -> neurust_core::Result<neurust_core::log::InstructionState> {
        self.advance_instruction_epoch(session_id, epoch_id, frozen.map(str::to_string))
            .map_err(engine_error)
    }

    fn instruction_blob_id(
        &self,
        session_id: &str,
        key: &str,
        hash: &str,
    ) -> neurust_core::Result<Option<String>> {
        self.get_instruction_blob_id(session_id, key, hash).map_err(engine_error)
    }

    fn insert_instruction_blob(
        &self,
        id: &str,
        session_id: &str,
        key: &str,
        hash: &str,
        content: &str,
        created_at: i64,
    ) -> neurust_core::Result<()> {
        self.insert_instruction_blob(id, session_id, key, hash, content, created_at)
            .map_err(engine_error)
    }
}

#[cfg(all(test, feature = "shell-jobs"))]
mod shell_job_tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn shell_job_records_round_trip_and_can_be_removed() {
        let store = Store::memory().expect("store");
        let job = Job {
            id: "sh_test".into(),
            session_id: "ses_test".into(),
            command: "cargo test".into(),
            workdir: PathBuf::from("/workspace"),
            path: PathBuf::from("/state/shell/ses_test/sh_test.out"),
            started_at: 100,
            sequence: 3,
            elapsed_ms: None,
            outcome: neurust_shell::Outcome::Running,
            bytes: 0,
        };

        store.save(&job, "owner-a").expect("save running job");
        let loaded = store.load().expect("load job");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].job.id, job.id);
        assert_eq!(loaded[0].job.path, job.path);
        assert_eq!(loaded[0].owner_epoch, "owner-a");
        assert_eq!(loaded[0].job.outcome, neurust_shell::Outcome::Running);

        let mut finished = loaded[0].job.clone();
        finished.outcome = neurust_shell::Outcome::Killed;
        finished.elapsed_ms = Some(50);
        finished.bytes = 12;
        store.save(&finished, "owner-b").expect("save terminal job");
        let loaded = store.load().expect("reload terminal job");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].job.outcome, neurust_shell::Outcome::Killed);
        assert_eq!(loaded[0].job.elapsed_ms, Some(50));
        assert_eq!(loaded[0].job.bytes, 12);

        store.remove(&job.id).expect("remove job");
        assert!(store.load().expect("load after removal").is_empty());
    }
}
