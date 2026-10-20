//! The engine's durability ports, implemented on SQLite.
//!
//! The engine names four traits and knows nothing about this crate. This
//! module is where the traits meet the database: the same SQL that was here
//! before, behind an interface the engine can hold.
//!
//! ## The projection
//!
//! The store used to fold an event into the read model with a `match` over
//! nine kinds and raw SQL. That match was the engine's *meaning* wearing the
//! store's *clothes*, and it is now split:
//!
//! - the engine says what a fact means, in [`picogent_engine::log::project`];
//! - this crate says how to write that meaning down.
//!
//! So the two halves can disagree only in one direction: this crate can write
//! a projection the engine did not ask for, never the other way round.
//!
//! ## The transaction
//!
//! Appending a fact and applying its projection is one write. The fact is
//! inserted and the projection applied inside the same transaction, so a
//! projection that fails takes the fact with it and a fact that fails leaves
//! no half-written row behind.

use crate::store::Store;
use picogent_engine::log::{
    Delivery, Event, EventLog, EventPage, ExecutionClaim, Inbox, InboxItem, Projection,
    ProjectionSink, State, Transcript, UndoableRevert,
};
use picogent_engine::model::{MessageWithParts, Project, SavedPermission, Session};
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
fn engine_error(err: impl std::fmt::Display) -> picogent_engine::Error {
    picogent_engine::Error::Storage(err.to_string())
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
/// One handle for four ports, because the engine holds one thing. The
/// projections all read and write the same database, so splitting them into
/// four handles would mean four connections to one file.
#[must_use]
pub fn storage(store: &Arc<Store>) -> Arc<picogent_engine::log::Storage> {
    Arc::new(picogent_engine::log::Storage::new(
        Arc::clone(store) as Arc<dyn EventLog>,
        Arc::clone(store) as Arc<dyn Transcript>,
        Arc::clone(store) as Arc<dyn Inbox>,
        Arc::clone(store) as Arc<dyn State>,
    ))
}

impl EventLog for Store {
    fn append(
        &self,
        session_id: &str,
        kind: &str,
        payload: &str,
    ) -> picogent_engine::Result<Event> {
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
            let projection = picogent_engine::log::project(&session_id, &kind, &payload)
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
    ) -> picogent_engine::Result<EventPage> {
        self.events_after(session_id, after, limit).map_err(engine_error)
    }

    fn cursor(&self, session_id: &str) -> picogent_engine::Result<i64> {
        self.event_cursor(session_id).map_err(engine_error)
    }

    fn count_of_kind(&self, session_id: &str, kind: &str) -> picogent_engine::Result<i64> {
        self.count_events_of_kind(session_id, kind).map_err(engine_error)
    }

    fn count(&self, kind: Option<&str>) -> picogent_engine::Result<u64> {
        self.count_events(kind).map_err(engine_error)
    }

    fn rebuild(&self, session_id: &str) -> picogent_engine::Result<usize> {
        self.rebuild_projection(session_id).map_err(engine_error)
    }

    fn revert_count(&self, session_id: &str) -> picogent_engine::Result<usize> {
        self.revert_count(session_id).map_err(engine_error)
    }

    fn anything_said_since_last_revert(&self, session_id: &str) -> picogent_engine::Result<bool> {
        self.anything_said_since_last_revert(session_id).map_err(engine_error)
    }

    fn undoable_revert(&self, session_id: &str) -> picogent_engine::Result<Option<UndoableRevert>> {
        self.undoable_revert(session_id).map_err(engine_error)
    }

    fn execution_claims(&self) -> picogent_engine::Result<Vec<ExecutionClaim>> {
        self.execution_claims().map_err(engine_error)
    }
}

impl ProjectionSink for Store {
    type Tx = rusqlite::Connection;

    fn write_projection(
        &self,
        tx: &mut Self::Tx,
        projection: &Projection,
    ) -> picogent_engine::Result<()> {
        crate::project::write_projection(tx, projection).map_err(engine_error)
    }
}

impl Transcript for Store {
    fn ensure_project(&self, directory: &str) -> picogent_engine::Result<String> {
        self.ensure_project(directory).map_err(engine_error)
    }

    fn project(&self, id: &str) -> picogent_engine::Result<Option<Project>> {
        self.project(id).map_err(engine_error)
    }

    fn create_session(&self, session: &Session) -> picogent_engine::Result<()> {
        self.create_session(session).map_err(engine_error)
    }

    fn update_session(&self, session: &Session) -> picogent_engine::Result<()> {
        self.update_session(session).map_err(engine_error)
    }

    fn delete_session(&self, id: &str) -> picogent_engine::Result<()> {
        self.delete_session(id).map_err(engine_error)
    }

    fn session(&self, id: &str) -> picogent_engine::Result<Option<Session>> {
        self.session(id).map_err(engine_error)
    }

    fn sessions(&self, project_id: &str, limit: usize) -> picogent_engine::Result<Vec<Session>> {
        self.sessions(project_id, limit).map_err(engine_error)
    }

    fn children_of(&self, session_id: &str) -> picogent_engine::Result<Vec<Session>> {
        self.children_of(session_id).map_err(engine_error)
    }

    fn message_exists(&self, session_id: &str, message_id: &str) -> picogent_engine::Result<bool> {
        self.message_exists(session_id, message_id).map_err(engine_error)
    }

    fn messages_with_parts(
        &self,
        session_id: &str,
        limit: usize,
    ) -> picogent_engine::Result<Vec<MessageWithParts>> {
        self.messages_with_parts(session_id, limit).map_err(engine_error)
    }

    fn transcript(
        &self,
        session_id: &str,
        upto: Option<&str>,
        limit: usize,
    ) -> picogent_engine::Result<Vec<MessageWithParts>> {
        self.transcript(session_id, upto, limit).map_err(engine_error)
    }

    fn transcript_counts(&self, session_id: &str) -> picogent_engine::Result<(usize, usize)> {
        self.transcript_counts(session_id).map_err(engine_error)
    }

    fn count_from(
        &self,
        session_id: &str,
        from: Option<&str>,
    ) -> picogent_engine::Result<(usize, usize)> {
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
    ) -> picogent_engine::Result<bool> {
        self.admit_inbox(id, session_id, kind, payload, meta, delivery, at).map_err(engine_error)
    }

    fn items(&self, session_id: &str) -> picogent_engine::Result<Vec<InboxItem>> {
        self.inbox_items(session_id).map_err(engine_error)
    }

    fn item(&self, id: &str, session_id: &str) -> picogent_engine::Result<Option<InboxItem>> {
        self.inbox_item(id, session_id).map_err(engine_error)
    }

    fn next(
        &self,
        session_id: &str,
        steers_only: bool,
    ) -> picogent_engine::Result<Option<InboxItem>> {
        self.next_inbox(session_id, steers_only).map_err(engine_error)
    }

    fn deliver(
        &self,
        id: &str,
        session_id: &str,
        delivered_at: i64,
    ) -> picogent_engine::Result<bool> {
        self.deliver_inbox(id, session_id, delivered_at).map_err(engine_error)
    }

    fn cancel(
        &self,
        id: &str,
        session_id: &str,
        cancelled_at: i64,
    ) -> picogent_engine::Result<bool> {
        self.cancel_inbox(id, session_id, cancelled_at).map_err(engine_error)
    }

    fn release(&self, id: &str, session_id: &str) -> picogent_engine::Result<bool> {
        self.release_inbox(id, session_id).map_err(engine_error)
    }

    fn set_delivery(
        &self,
        id: &str,
        session_id: &str,
        delivery: Delivery,
    ) -> picogent_engine::Result<bool> {
        self.set_inbox_delivery(id, session_id, delivery).map_err(engine_error)
    }

    fn pending_count(&self, session_id: &str) -> picogent_engine::Result<usize> {
        self.pending_inbox_count(session_id).map_err(engine_error)
    }
}

impl State for Store {
    fn kv_get(&self, key: &str) -> picogent_engine::Result<Option<serde_json::Value>> {
        self.kv_get(key).map_err(engine_error)
    }

    fn kv_set(&self, key: &str, value: &serde_json::Value) -> picogent_engine::Result<()> {
        self.kv_set(key, value).map_err(engine_error)
    }

    fn kv_remove(&self, key: &str) -> picogent_engine::Result<()> {
        self.kv_remove(key).map_err(engine_error)
    }

    fn saved_permissions(&self, project_id: &str) -> picogent_engine::Result<Vec<SavedPermission>> {
        self.saved_permissions(project_id).map_err(engine_error)
    }

    fn save_permission(
        &self,
        project_id: &str,
        action: &str,
        resources: &[String],
    ) -> picogent_engine::Result<()> {
        self.save_permission(project_id, action, resources).map_err(engine_error)
    }

    fn delete_saved_permission(&self, id: &str) -> picogent_engine::Result<()> {
        self.delete_saved_permission(id).map_err(engine_error)
    }

    fn instruction_state(
        &self,
        session_id: &str,
    ) -> picogent_engine::Result<Option<picogent_engine::log::InstructionState>> {
        self.instruction_state(session_id).map_err(engine_error)
    }

    fn put_instruction_state(
        &self,
        state: &picogent_engine::log::InstructionState,
    ) -> picogent_engine::Result<()> {
        self.put_instruction_state(state).map_err(engine_error)
    }

    fn clear_instruction_state(&self, session_id: &str) -> picogent_engine::Result<bool> {
        self.clear_instruction_state(session_id).map_err(engine_error)
    }

    fn advance_instruction_epoch(
        &self,
        session_id: &str,
        epoch_id: &str,
        frozen: Option<&str>,
    ) -> picogent_engine::Result<picogent_engine::log::InstructionState> {
        self.advance_instruction_epoch(session_id, epoch_id, frozen.map(str::to_string))
            .map_err(engine_error)
    }

    fn instruction_blob_id(
        &self,
        session_id: &str,
        key: &str,
        hash: &str,
    ) -> picogent_engine::Result<Option<String>> {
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
    ) -> picogent_engine::Result<()> {
        self.insert_instruction_blob(id, session_id, key, hash, content, created_at)
            .map_err(engine_error)
    }
}
