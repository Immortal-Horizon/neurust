//! Where the engine persists what it knows.
//!
//! ## What this is for
//!
//! The seam is here: four traits, and the engine names none of the
//! implementation's types. A product that wants its own persistence is not handed
//! the store's schema, SQL or database file.
//!
//! ## The four
//!
//! - [`EventLog`], the durable, ordered record of what happened. Everything else
//!   is derived from it.
//! - [`Transcript`], the read model: a projection of the log, reconstructible
//!   from it.
//! - [`Inbox`], the durable prompt queue, the one thing here that is not a
//!   projection.
//! - [`State`], the engine's own small persisted bits: saved permission rules,
//!   search consent, and which instruction blobs have been sent.
//!
//! A host that implements none of them runs the engine with nothing persisted,
//! through the engine's own in-memory implementations.
//!
//! ## Why `EventLog` has an associated transaction type
//!
//! Appending a fact and applying its projection must be one write. Two writes
//! let a failure between them leave a transcript that disagrees with the log,
//! and the transcript looks correct right up until it is not. The `Tx` associated
//! type carries that guarantee across the seam: the engine never names it, but
//! the fact and its projection go through the same one.

use crate::Result;
use crate::model::{MessageWithParts, Project, SavedPermission, Session};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;

/// One durable fact.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Event {
    /// The event's id, unique by construction.
    pub id: String,
    /// The session it belongs to.
    pub aggregate_id: String,
    /// Its position in the session's log.
    pub seq: i64,
    /// What happened.
    #[serde(rename = "type")]
    pub kind: String,
    /// What happened, in detail.
    pub payload: String,
    /// When it happened.
    pub created_at: i64,
}

/// A page of the log, plus the watermark a follower resumes from.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EventPage {
    /// The events, oldest first.
    pub events: Vec<Event>,
    /// Highest sequence present in `events`; the cursor for the next page.
    pub cursor: i64,
}

/// A revert that can still be taken back.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UndoableRevert {
    /// The message the revert started deleting from. `None` emptied the session.
    pub from: Option<String>,
    /// Sequence number of the `session.reverted` event, so undoing it can replay
    /// the log up to exactly that point.
    pub seq: i64,
    /// What the revert reported removing, for the confirmation.
    pub removed_messages: usize,
    pub removed_parts: usize,
}

/// A session that started a turn and did not finish it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionClaim {
    /// The session.
    pub session_id: String,
    /// Sequence of the durable start event that currently owns the claim.
    pub execution_id: i64,
    /// Timestamp of the current start event, used only to classify legacy inbox
    /// deliveries that predate execution-aware delivery records.
    pub started_at: i64,
    /// How many times it has been tried.
    pub attempt: i32,
}

/// How an admitted prompt reaches the turn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Delivery {
    /// The turn stops and starts again with the prompt.
    #[default]
    Steer,
    /// The prompt waits for the turn to finish.
    Queue,
}

impl Delivery {
    /// The name it is stored under.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Delivery::Steer => "steer",
            Delivery::Queue => "queue",
        }
    }

    /// The name it is stored under, read back.
    #[must_use]
    pub fn parse(text: &str) -> Delivery {
        match text {
            "queue" => Delivery::Queue,
            _ => Delivery::Steer,
        }
    }
}

/// One row of the durable inbox.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InboxItem {
    pub id: String,
    /// `prompt`, `compaction`, or anything a future caller admits.
    pub kind: String,
    pub payload: String,
    pub delivery: Delivery,
    pub enqueued_at: i64,
    pub delivered_at: Option<i64>,
    /// Execution that durably claimed delivery, when delivered by an actor.
    /// `None` is retained for admissions written by older hosts or direct
    /// storage operations that do not belong to an execution.
    pub execution_id: Option<i64>,
    pub cancelled_at: Option<i64>,
}

impl InboxItem {
    #[must_use]
    pub fn is_pending(&self) -> bool {
        self.delivered_at.is_none() && self.cancelled_at.is_none()
    }

    /// Terminal state, for display and for assertions.
    #[must_use]
    pub fn state(&self) -> &'static str {
        if self.cancelled_at.is_some() {
            "cancelled"
        } else if self.delivered_at.is_some() {
            "delivered"
        } else {
            "pending"
        }
    }
}

/// What the engine knows about which instruction blobs it has already sent.
///
/// Not a projection of the log: it is bookkeeping about the *model's* side of
/// the conversation rather than a record of what happened.
///
/// The fields cannot be read as the wrong one: an epoch id is not a blob id, so
/// "which blobs changed in this epoch" cannot silently empty itself.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct InstructionState {
    /// The session it belongs to.
    pub session_id: String,
    /// The epoch the current instruction set belongs to.
    pub epoch_id: String,
    /// Blobs the current epoch opened with, in discovery order.
    #[serde(default)]
    pub initial_blob_ids: Vec<String>,
    /// Blobs written since the epoch opened, in discovery order.
    #[serde(default)]
    pub updated_blob_ids: Vec<String>,
    /// The instruction text as the model last received it, once frozen.
    #[serde(default)]
    pub frozen_update_text: Option<String>,
    /// When the state last changed.
    #[serde(default)]
    pub updated_at: i64,
}

impl InstructionState {
    /// Blobs that are new in this epoch, without duplicates and in order.
    #[must_use]
    pub fn changed(&self) -> Vec<&str> {
        let mut out: Vec<&str> = Vec::new();
        for id in &self.updated_blob_ids {
            if !self.initial_blob_ids.contains(id) && !out.contains(&id.as_str()) {
                out.push(id);
            }
        }
        out
    }

    /// True when nothing has been edited since the epoch opened.
    #[must_use]
    pub fn is_unchanged(&self) -> bool {
        self.changed().is_empty()
    }
}

/// The persistence capabilities used by the engine, as one handle.
///
/// Seven ports and one handle: the engine takes one thing rather than seven, and
/// a host supplies an implementation of each. The engine's own in-memory
/// implementations make a host that wants no persistence possible, and a host
/// that wants its own supplies its own.
///
/// The ports are separate by behavioral responsibility. Event appending and
/// transcript projection remain one atomic `EventLog` operation; generic key
/// state, saved permissions, instruction tracking, and session policies are independently
/// replaceable. A host that does not support an optional domain port can
/// provide an implementation that explicitly reports that limitation.
///
/// # Examples
///
/// The engine takes one handle, so a host supplies the persistence capabilities
/// it supports. One implementation can fill all seven, because they are views of
/// the same underlying database.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::log::{EventLog, Inbox, InstructionStore, PermissionStore, SessionPolicyStore, State, Storage, Transcript};
/// use neurust_core::memory::Memory;
/// use std::sync::Arc;
///
/// let memory = Arc::new(Memory::new());
/// let storage = Storage::new(
///     memory.clone() as Arc<dyn EventLog>,
///     memory.clone() as Arc<dyn Transcript>,
///     memory.clone() as Arc<dyn Inbox>,
///     memory.clone() as Arc<dyn State>,
///     memory.clone() as Arc<dyn PermissionStore>,
///     memory.clone() as Arc<dyn InstructionStore>,
///     memory.clone() as Arc<dyn SessionPolicyStore>,
/// );
///
/// assert_eq!(storage.log().cursor("ses_1")?, 0);
/// assert_eq!(storage.transcript().sessions("prj_1", 10)?.len(), 0);
/// # Ok(())
/// # }
/// ```
///
/// A host can implement the seven domain ports independently or expose one
/// database through all seven:
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::log::{EventLog, Inbox, InstructionStore, PermissionStore, SessionPolicyStore, State, Storage, Transcript};
/// use neurust_core::memory::Memory;
/// use std::sync::Arc;
///
/// let memory = Arc::new(Memory::new());
/// let storage = Storage::new(
///     memory.clone() as Arc<dyn EventLog>,
///     memory.clone() as Arc<dyn Transcript>,
///     memory.clone() as Arc<dyn Inbox>,
///     memory.clone() as Arc<dyn State>,
///     memory.clone() as Arc<dyn PermissionStore>,
///     memory.clone() as Arc<dyn InstructionStore>,
///     memory.clone() as Arc<dyn SessionPolicyStore>,
/// );
/// let log = storage.log().clone();
///
/// assert_eq!(log.append("ses_1", "session.created", "{}")?.seq, 1);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Storage {
    log: Arc<dyn EventLog>,
    transcript: Arc<dyn Transcript>,
    inbox: Arc<dyn Inbox>,
    state: Arc<dyn State>,
    permissions: Arc<dyn PermissionStore>,
    instructions: Arc<dyn InstructionStore>,
    session_policy: Arc<dyn SessionPolicyStore>,
}

impl Storage {
    /// A handle over seven persistence capabilities.
    #[must_use]
    pub fn new(
        log: Arc<dyn EventLog>,
        transcript: Arc<dyn Transcript>,
        inbox: Arc<dyn Inbox>,
        state: Arc<dyn State>,
        permissions: Arc<dyn PermissionStore>,
        instructions: Arc<dyn InstructionStore>,
        session_policy: Arc<dyn SessionPolicyStore>,
    ) -> Self {
        Storage { log, transcript, inbox, state, permissions, instructions, session_policy }
    }

    /// The durable record.
    #[must_use]
    pub fn log(&self) -> &Arc<dyn EventLog> {
        &self.log
    }

    /// The read model.
    #[must_use]
    pub fn transcript(&self) -> &Arc<dyn Transcript> {
        &self.transcript
    }

    /// The durable prompt queue.
    #[must_use]
    pub fn inbox(&self) -> &Arc<dyn Inbox> {
        &self.inbox
    }

    /// The engine's own persisted state.
    #[must_use]
    pub fn state(&self) -> &Arc<dyn State> {
        &self.state
    }

    #[must_use]
    pub fn permissions(&self) -> &Arc<dyn PermissionStore> {
        &self.permissions
    }

    #[must_use]
    pub fn instructions(&self) -> &Arc<dyn InstructionStore> {
        &self.instructions
    }

    #[must_use]
    pub fn session_policy(&self) -> &Arc<dyn SessionPolicyStore> {
        &self.session_policy
    }
}

/// The durable, ordered record of what happened.
///
/// Everything the engine knows about a session that has already happened is
/// here, and everything else is derived from it.
///
/// # The contract
///
/// [`EventLog::append`] writes a fact *and* the projection it implies, in one
/// write. Either both are there or neither is: a fact whose projection failed
/// would leave a read model that looks right right up until it is not. An
/// implementation that cannot do both in one transaction must not implement this
/// trait. It should implement the log and the read model separately, and say
/// so.
///
/// [`EventLog::rebuild`] folds a session's log back into its read model, and
/// must produce the same result a live subscriber saw. That is the check that
/// the read model really is a projection.
///
/// # Examples
///
/// The smallest implementation that satisfies the trait. The read model is left
/// to the host's own storage; this shows the shape of the log.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::log::{Event, EventLog, EventPage, ExecutionClaim, UndoableRevert};
/// use neurust_core::Result;
/// use std::sync::{Mutex, MutexGuard};
///
/// #[derive(Default)]
/// struct MyLog {
///     events: Mutex<Vec<Event>>,
/// }
///
/// impl MyLog {
///     fn events(&self) -> MutexGuard<'_, Vec<Event>> {
///         self.events.lock().expect("not poisoned")
///     }
/// }
///
/// impl EventLog for MyLog {
///     fn append(&self, session_id: &str, kind: &str, payload: &str) -> Result<Event> {
///         let mut events = self.events();
///         let seq = events.len() as i64 + 1;
///         let event = Event {
///             id: format!("evt_{session_id}_{seq}"),
///             aggregate_id: session_id.to_string(),
///             seq,
///             kind: kind.to_string(),
///             payload: payload.to_string(),
///             created_at: 0,
///         };
///         events.push(event.clone());
///         Ok(event)
///     }
///
///     fn read_after(&self, session_id: &str, after: i64, limit: usize) -> Result<EventPage> {
///         let events = self.events();
///         let events: Vec<Event> = events
///             .iter()
///             .filter(|event| event.aggregate_id == session_id && event.seq > after)
///             .take(limit)
///             .cloned()
///             .collect();
///         let cursor = events.last().map(|event| event.seq).unwrap_or(after);
///         Ok(EventPage { events, cursor })
///     }
///
///     fn cursor(&self, session_id: &str) -> Result<i64> {
///         let events = self.events();
///         Ok(events
///             .iter()
///             .filter(|event| event.aggregate_id == session_id)
///             .map(|event| event.seq)
///             .max()
///             .unwrap_or(0))
///     }
///
///     fn count_of_kind(&self, session_id: &str, kind: &str) -> Result<i64> {
///         let count = self
///             .events()
///             .iter()
///             .filter(|event| event.aggregate_id == session_id && event.kind == kind)
///             .count();
///         Ok(i64::try_from(count).unwrap_or(i64::MAX))
///     }
///
///     fn count(&self, kind: Option<&str>) -> Result<u64> {
///         let count = self
///             .events()
///             .iter()
///             .filter(|event| kind.is_none_or(|kind| event.kind == kind))
///             .count();
///         Ok(u64::try_from(count).unwrap_or(u64::MAX))
///     }
///
///     fn rebuild(&self, _session_id: &str) -> Result<usize> {
///         Ok(0)
///     }
///
///     fn revert_count(&self, _session_id: &str) -> Result<usize> {
///         Ok(0)
///     }
///
///     fn anything_said_since_last_revert(&self, _session_id: &str) -> Result<bool> {
///         Ok(false)
///     }
///
///     fn undoable_revert(&self, _session_id: &str) -> Result<Option<UndoableRevert>> {
///         Ok(None)
///     }
///
///     fn execution_claims(&self) -> Result<Vec<ExecutionClaim>> {
///         Ok(Vec::new())
///     }
/// }
///
/// let log = MyLog::default();
/// let event = log.append("ses_1", "session.created", "{}")?;
/// assert_eq!(event.seq, 1);
/// assert_eq!(log.count_of_kind("ses_1", "session.created")?, 1);
/// assert_eq!(log.read_after("ses_1", 0, 10)?.events.len(), 1);
/// # Ok(())
/// # }
/// ```
///
/// The engine's own implementation is [`crate::memory::Memory`], and what any
/// implementation owes is checked by [`crate::conformance::event_log`].
pub trait EventLog: Send + Sync {
    /// Appends one fact and applies the projection it implies, atomically.
    ///
    /// Either both are there or neither is: a fact whose projection failed is
    /// not in the log, and a projection whose fact failed is not in the read
    /// model, because the implementation writes them in one transaction.
    ///
    /// The transaction is the implementation's own, see [`ProjectionSink`].
    ///
    /// # Errors
    ///
    /// Returns an error if the fact or its projection could not be written;
    /// neither is written when the other fails.
    fn append(&self, session_id: &str, kind: &str, payload: &str) -> Result<Event>;

    /// Reads the facts for a session after `after`, oldest first.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read.
    fn read_after(&self, session_id: &str, after: i64, limit: usize) -> Result<EventPage>;

    /// The highest sequence written for a session; `0` when it has none.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read.
    fn cursor(&self, session_id: &str) -> Result<i64>;

    /// How many times a kind was published for a session.
    ///
    /// Recovery bounds its own retries with this, and the count has to live in
    /// the log rather than in a claim row, so it survives the claim being
    /// discharged.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read.
    fn count_of_kind(&self, session_id: &str, kind: &str) -> Result<i64>;

    /// How many facts were written, of one kind or of all of them.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read.
    fn count(&self, kind: Option<&str>) -> Result<u64>;

    /// Rebuilds a session's read model from its log alone.
    ///
    /// The proof that the projection is reconstructible: every fact is folded
    /// in sequence order, exactly as a live subscriber would have folded it.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read or the read model could
    /// not be written.
    fn rebuild(&self, session_id: &str) -> Result<usize>;

    /// How many times a session has been reverted.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read.
    fn revert_count(&self, session_id: &str) -> Result<usize>;

    /// Whether anything has been said since the session's most recent revert.
    ///
    /// `false` means a revert written right now would still be recoverable.
    ///
    /// A different question from `undoable_revert`, not interchangeable with it:
    /// that asks whether there is an outstanding revert to take back, which is
    /// `false` once it has been taken back. This asks whether a new revert would
    /// be recoverable, which is `true` in that case, since taking a revert back
    /// is not saying something.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read.
    fn anything_said_since_last_revert(&self, session_id: &str) -> Result<bool>;

    /// The session's most recent revert, if it can still be undone.
    ///
    /// Derived from the durable log rather than kept as state, because there
    /// are two questions, "is there one to take back" and "would a new one be
    /// recoverable", and they answer differently.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read.
    fn undoable_revert(&self, session_id: &str) -> Result<Option<UndoableRevert>>;

    /// The sessions that started a turn and did not finish it.
    ///
    /// # Errors
    ///
    /// Returns an error if the log could not be read.
    fn execution_claims(&self) -> Result<Vec<ExecutionClaim>>;

    /// Returns the last durable lifecycle fact for a session, paging until the
    /// storage implementation explicitly returns an empty page. Page size is
    /// intentionally not assumed: custom stores may cap reads below `limit`.
    fn latest_execution_event(&self, session_id: &str) -> Result<Option<Event>> {
        let mut cursor = 0;
        let mut latest = None;
        loop {
            let page = self.read_after(session_id, cursor, 1000)?;
            if page.events.is_empty() {
                break;
            }
            if page.cursor <= cursor || page.events.iter().any(|event| event.seq > page.cursor) {
                return Err(crate::error::Error::msg(
                    "event log pagination did not make valid forward progress",
                ));
            }
            for event in page.events {
                if matches!(
                    event.kind.as_str(),
                    crate::bus::kind::SESSION_EXECUTION_STARTED
                        | crate::bus::kind::SESSION_EXECUTION_SUCCEEDED
                        | crate::bus::kind::SESSION_EXECUTION_FAILED
                        | crate::bus::kind::SESSION_EXECUTION_INTERRUPTED
                ) {
                    latest = Some(event);
                }
            }
            cursor = page.cursor;
        }
        Ok(latest)
    }

    /// Finds the durable terminal fact for one execution identity, draining
    /// pages without relying on the store's requested page size.
    fn execution_terminal_event(
        &self,
        session_id: &str,
        execution_id: i64,
    ) -> Result<Option<Event>> {
        let mut cursor = execution_id;
        loop {
            let page = self.read_after(session_id, cursor, 1000)?;
            if page.events.is_empty() {
                return Ok(None);
            }
            if page.cursor <= cursor || page.events.iter().any(|event| event.seq > page.cursor) {
                return Err(crate::error::Error::msg(
                    "event log pagination did not make valid forward progress",
                ));
            }
            for event in &page.events {
                if matches!(
                    event.kind.as_str(),
                    crate::bus::kind::SESSION_EXECUTION_SUCCEEDED
                        | crate::bus::kind::SESSION_EXECUTION_FAILED
                        | crate::bus::kind::SESSION_EXECUTION_INTERRUPTED
                ) {
                    let payload: Value = serde_json::from_str(&event.payload)?;
                    if payload.get("execution_id").and_then(Value::as_i64) == Some(execution_id) {
                        return Ok(Some(event.clone()));
                    }
                }
            }
            cursor = page.cursor;
        }
    }

    /// Atomically replace a recoverable execution claim with a new execution
    /// start, but only while the expected claim still owns the session and the
    /// specified inbox item remains pending. Implementations must serialize
    /// this transition with inbox delivery. Returning `None` means the
    /// candidate became stale. Implementations without a shared transactional
    /// log/inbox boundary should return an error and leave recovery pending.
    fn resume_execution_claim(
        &self,
        _session_id: &str,
        _expected_execution_id: i64,
        _pending_input_id: &str,
        _payload: &str,
    ) -> Result<Option<Event>> {
        Err(crate::error::Error::msg("storage does not support atomic execution recovery"))
    }

    /// Atomically abandon the current execution claim only if it still belongs
    /// to `expected_execution_id`.
    fn abandon_execution_claim(
        &self,
        _session_id: &str,
        _expected_execution_id: i64,
        _undelivered_payload: &str,
        _delivered_payload: &str,
    ) -> Result<Option<Event>> {
        Err(crate::error::Error::msg("storage does not support atomic execution recovery"))
    }
}

/// An implementation's own transaction, and the projections written through it.
///
/// ## Why this is a separate trait
///
/// The transaction type is the implementation's: SQLite's connection, a host's
/// handle, a lock. A trait with an associated type cannot be held as
/// `dyn EventLog` without the engine naming that type, which it must not do.
///
/// So the type lives on the trait the implementation writes against, and
/// [`EventLog`] promises the guarantee in words: `append` writes the fact and
/// its projection in one transaction, and the conformance suite checks it.
pub trait ProjectionSink: Send + Sync {
    /// The implementation's transaction context.
    type Tx: Send;

    /// Folds a fact into the read-model change it implies and writes it down.
    ///
    /// The default is what every implementation wants: ask the engine what the
    /// fact means, then write that down with the implementation's own SQL. An
    /// implementation overrides it only when its read model is not a projection
    /// of the log.
    ///
    /// # Errors
    ///
    /// Returns an error if the projection could not be applied.
    fn project_and_write(
        &self,
        tx: &mut Self::Tx,
        session_id: &str,
        event_seq: i64,
        kind: &str,
        payload: &str,
    ) -> Result<()> {
        if let Some(projection) = project(session_id, event_seq, kind, payload)? {
            self.write_projection(tx, &projection)?;
        }
        Ok(())
    }

    /// Writes one projection down. The implementation's own SQL.
    ///
    /// # Errors
    ///
    /// Returns an error if the projection could not be written.
    fn write_projection(&self, tx: &mut Self::Tx, projection: &Projection) -> Result<()>;
}

/// The read model: the transcript, as the engine reads it.
///
/// A projection of the log, and reconstructible from it. A host that does not
/// implement this serves transcripts by folding the log instead, slower, and
/// always correct.
///
/// # Examples
///
/// The engine reads the transcript; the host writes it. The read side is short:
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::log::Transcript;
/// use neurust_core::memory::Memory;
/// use std::sync::Arc;
///
/// let memory = Arc::new(Memory::new());
/// let transcript = memory.clone() as Arc<dyn Transcript>;
///
/// let project = transcript.ensure_project("/w")?;
/// assert_eq!(
///     transcript.ensure_project("/w")?,
///     project,
///     "the same directory is the same project"
/// );
/// assert!(transcript.sessions(&project, 10)?.is_empty());
/// assert!(!transcript.message_exists("ses_1", "msg_1")?);
/// # Ok(())
/// # }
/// ```
///
/// The engine's own implementation is [`crate::memory::Memory`], and what any
/// implementation owes is checked by [`crate::conformance::transcript`].
pub trait Transcript: Send + Sync {
    /// The id of the project a directory belongs to, created if it does not
    /// exist.
    ///
    /// # Errors
    ///
    /// Returns an error if the project could not be resolved.
    fn ensure_project(&self, directory: &str) -> Result<String>;

    /// One project, by id.
    ///
    /// # Errors
    ///
    /// Returns an error if the project could not be read.
    fn project(&self, id: &str) -> Result<Option<Project>>;

    /// Writes a new session.
    ///
    /// # Errors
    ///
    /// Returns an error if the session could not be written.
    fn create_session(&self, session: &Session) -> Result<()>;

    /// Writes a session back.
    ///
    /// # Errors
    ///
    /// Returns an error if the session could not be written.
    fn update_session(&self, session: &Session) -> Result<()>;

    /// Changes the durable permission mode for future turns.
    ///
    /// The generation is advanced with the mode so admitted turns can retain
    /// the exact policy generation they were authorized under.
    fn set_session_mode(&self, id: &str, mode: crate::permission::Mode) -> Result<u64>;

    /// Pins or unpins one session in session-list results.
    fn set_session_pinned(&self, id: &str, pinned: bool) -> Result<()>;

    /// Deletes a session.
    ///
    /// # Errors
    ///
    /// Returns an error if the session could not be deleted.
    fn delete_session(&self, id: &str) -> Result<()>;

    /// One session, by id.
    ///
    /// # Errors
    ///
    /// Returns an error if the session could not be read.
    fn session(&self, id: &str) -> Result<Option<Session>>;

    /// The sessions of a project, most recently updated first.
    ///
    /// # Errors
    ///
    /// Returns an error if the sessions could not be read.
    fn sessions(&self, project_id: &str, limit: usize) -> Result<Vec<Session>>;

    /// The subagent sessions of a session.
    ///
    /// # Errors
    ///
    /// Returns an error if the sessions could not be read.
    fn children_of(&self, session_id: &str) -> Result<Vec<Session>>;

    /// Whether a message is in a session.
    ///
    /// # Errors
    ///
    /// Returns an error if the transcript could not be read.
    fn message_exists(&self, session_id: &str, message_id: &str) -> Result<bool>;

    /// A page of a session's messages, with their parts.
    ///
    /// # Errors
    ///
    /// Returns an error if the transcript could not be read.
    fn messages_with_parts(&self, session_id: &str, limit: usize) -> Result<Vec<MessageWithParts>>;

    /// A stable-order page of a session transcript, oldest first.
    ///
    /// # Errors
    ///
    /// Returns an error if the transcript could not be read.
    fn messages_page_with_parts(
        &self,
        session_id: &str,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<MessageWithParts>>;

    /// The transcript of a session, up to a message.
    ///
    /// # Errors
    ///
    /// Returns an error if the transcript could not be read.
    fn transcript(
        &self,
        session_id: &str,
        upto: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MessageWithParts>>;

    /// How many messages and parts a session's transcript holds.
    ///
    /// # Errors
    ///
    /// Returns an error if the transcript could not be read.
    fn transcript_counts(&self, session_id: &str) -> Result<(usize, usize)>;

    /// How many messages and parts a session holds from a message onward.
    ///
    /// # Errors
    ///
    /// Returns an error if the transcript could not be read.
    fn count_from(&self, session_id: &str, from: Option<&str>) -> Result<(usize, usize)>;
}

/// The durable prompt queue.
///
/// The one thing here that is not a projection: a queue is not a projection, so
/// it cannot be rebuilt from the log and has to be its own port.
///
/// # Examples
///
/// The same id admitted twice is one item. A retried admission must not run
/// the prompt twice, and the transcript then says something the user never
/// said.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::log::{Delivery, Inbox};
/// use neurust_core::memory::Memory;
/// use std::sync::Arc;
///
/// let memory = Arc::new(Memory::new());
/// let inbox = memory.clone() as Arc<dyn Inbox>;
///
/// assert!(inbox.admit("inb_1", "ses_1", "prompt", r#"{"text":"hi"}"#, None, Delivery::Steer, 1)?);
/// assert!(!inbox.admit("inb_1", "ses_1", "prompt", r#"{"text":"hi"}"#, None, Delivery::Steer, 2)?);
///
/// assert_eq!(inbox.pending_count("ses_1")?, 1);
/// assert_eq!(inbox.next("ses_1", false)?.map(|item| item.id), Some("inb_1".to_string()));
///
/// assert!(inbox.deliver("inb_1", "ses_1", 3)?);
/// assert_eq!(inbox.pending_count("ses_1")?, 0);
/// assert!(inbox.next("ses_1", false)?.is_none());
/// # Ok(())
/// # }
/// ```
///
/// The engine's own implementation is [`crate::memory::Memory`], and what any
/// implementation owes is checked by [`crate::conformance::inbox`].
pub trait Inbox: Send + Sync {
    /// Admits a prompt to the queue.
    ///
    /// Returns `false` when the id is already there, the same prompt admitted
    /// twice is one prompt.
    ///
    /// # Errors
    ///
    /// Returns an error if the prompt could not be admitted.
    #[allow(clippy::too_many_arguments)]
    fn admit(
        &self,
        id: &str,
        session_id: &str,
        kind: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        at: i64,
    ) -> Result<bool>;

    /// Admits a prompt while atomically capturing the session's current policy.
    /// Implementations must serialize this with `Transcript::set_session_mode`.
    /// The payload is a serialized [`crate::session::PromptInput`]; implementations
    /// add `permission_mode` and `policy_generation` before storing it.
    #[allow(clippy::too_many_arguments)]
    fn admit_prompt(
        &self,
        id: &str,
        session_id: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        at: i64,
    ) -> Result<bool>;

    /// Changes a session's mode and admits its prompt as one operation.
    ///
    /// Implementations serialize this with other mode changes and prompt
    /// admissions. A duplicate id returns `None` and must not change the
    /// session mode; a newly admitted prompt returns the policy generation
    /// captured in its payload.
    ///
    /// # Errors
    ///
    /// Returns an error if the session mode or prompt could not be persisted.
    #[allow(clippy::too_many_arguments)]
    fn admit_prompt_with_mode(
        &self,
        id: &str,
        session_id: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        mode: crate::permission::Mode,
        at: i64,
    ) -> Result<Option<u64>>;

    /// The queue for a session.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue could not be read.
    fn items(&self, session_id: &str) -> Result<Vec<InboxItem>>;

    /// One item of the queue.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue could not be read.
    fn item(&self, id: &str, session_id: &str) -> Result<Option<InboxItem>>;

    /// The next item to deliver, if there is one.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue could not be read.
    fn next(&self, session_id: &str, steers_only: bool) -> Result<Option<InboxItem>>;

    /// Marks an item delivered.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue could not be written.
    fn deliver(&self, id: &str, session_id: &str, delivered_at: i64) -> Result<bool>;

    /// Marks an inbox item delivered only while `execution_id` still owns the
    /// session's active execution claim. Implementations must serialize this
    /// with `EventLog::resume_execution_claim` so an old actor cannot deliver
    /// input after recovery transfers ownership.
    fn deliver_for_execution(
        &self,
        _id: &str,
        _session_id: &str,
        _execution_id: i64,
        _delivered_at: i64,
    ) -> Result<bool> {
        Err(crate::error::Error::msg("storage does not support execution-fenced inbox delivery"))
    }

    /// Cancels an item.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue could not be written.
    fn cancel(&self, id: &str, session_id: &str, cancelled_at: i64) -> Result<bool>;

    /// Releases a delivered item only while the same execution still owns its
    /// delivery. This prevents a stale actor from making another execution's
    /// item pending again after recovery transfers the session claim.
    fn release_for_execution(
        &self,
        _id: &str,
        _session_id: &str,
        _execution_id: i64,
    ) -> Result<bool> {
        Err(crate::error::Error::msg("storage does not support execution-fenced inbox release"))
    }

    /// Changes how an item reaches the turn.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue could not be written.
    fn set_delivery(&self, id: &str, session_id: &str, delivery: Delivery) -> Result<bool>;

    /// How many items are still waiting for a session.
    ///
    /// # Errors
    ///
    /// Returns an error if the queue could not be read.
    fn pending_count(&self, session_id: &str) -> Result<usize>;
}

/// Durable per-session execution-policy selections.
///
/// The store owns policy-generation updates; prompt admission reads and
/// snapshots that generation through `Inbox::admit_prompt`.
pub trait SessionPolicyStore: Send + Sync {
    fn session_sandbox_modes(
        &self,
        session_id: &str,
    ) -> Result<std::collections::BTreeMap<String, crate::permission::SandboxSelection>>;

    fn set_session_sandbox_modes(
        &self,
        session_id: &str,
        modes: std::collections::BTreeMap<String, crate::permission::SandboxSelection>,
    ) -> Result<u64>;
}

/// The engine's own persisted state.
///
/// Neither the log nor the read model: the permission rules the user saved,
/// whether they consented to a hosted search provider, and which instruction
/// blobs have already been sent.
///
/// # Examples
///
/// Generic key-value state. Permission and instruction persistence have
/// separate ports so an implementation of this trait does not need to support
/// unrelated agent features.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::log::State;
/// use neurust_core::memory::Memory;
/// use std::sync::Arc;
///
/// let memory = Arc::new(Memory::new());
/// let state = memory.clone() as Arc<dyn State>;
///
/// assert!(state.kv_get("answer")?.is_none());
/// state.kv_set("answer", &serde_json::json!({"granted": true}))?;
/// assert_eq!(state.kv_get("answer")?, Some(serde_json::json!({"granted": true})));
/// state.kv_remove("answer")?;
/// assert!(state.kv_get("answer")?.is_none());
///
/// # Ok(())
/// # }
/// ```
///
/// The engine's own implementation is [`crate::memory::Memory`], and what any
/// implementation owes is checked by [`crate::conformance::state`].
pub trait State: Send + Sync {
    fn kv_get(&self, key: &str) -> Result<Option<Value>>;
    fn kv_set(&self, key: &str, value: &Value) -> Result<()>;
    fn kv_remove(&self, key: &str) -> Result<()>;
}

/// Persisted user-approved permission rules, independent of generic runtime state.
pub trait PermissionStore: Send + Sync {
    fn saved_permissions(&self, project_id: &str) -> Result<Vec<SavedPermission>>;
    fn save_permission(&self, project_id: &str, action: &str, resources: &[String]) -> Result<()>;
    fn delete_saved_permission(&self, id: &str) -> Result<()>;
}

/// Durable state used by instruction discovery and change tracking.
pub trait InstructionStore: Send + Sync {
    fn session_instruction_grants(&self, session_id: &str) -> Result<Vec<String>>;
    fn grant_session_instruction_file(&self, session_id: &str, path: &str) -> Result<()>;
    fn instruction_state(&self, session_id: &str) -> Result<Option<InstructionState>>;
    fn put_instruction_state(&self, state: &InstructionState) -> Result<()>;
    fn clear_instruction_state(&self, session_id: &str) -> Result<bool>;
    fn advance_instruction_epoch(
        &self,
        session_id: &str,
        epoch_id: &str,
        frozen: Option<&str>,
    ) -> Result<InstructionState>;
    fn instruction_blob_id(
        &self,
        session_id: &str,
        key: &str,
        hash: &str,
    ) -> Result<Option<String>>;
    fn insert_instruction_blob(
        &self,
        id: &str,
        session_id: &str,
        key: &str,
        hash: &str,
        content: &str,
        created_at: i64,
    ) -> Result<()>;
}

/// What to do with a session's archived state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Archived {
    /// Leave it alone.
    Unchanged,
    /// Archive it, or take it out of the archive.
    ///
    /// A boolean rather than a timestamp, because the clock is the host's and
    /// a replay must not stamp a different time than the original did.
    Set(bool),
}

/// The read-model change a durable fact implies.
///
/// The engine knows what each fact means; the host knows how to write it down.
/// Each variant carries the *decision*, what changed, and where the boundary
/// is, and the host's SQL does the writing.
#[derive(Clone, Debug, PartialEq)]
pub enum Projection {
    /// A message changed, and possibly the parts that came with it.
    MessageUpdated {
        /// The message, as it is stored.
        info: Value,
        /// The parts that came with it, if any.
        parts: Vec<Value>,
    },
    /// One part of a message changed.
    MessagePartUpdated {
        /// The part, as it is stored.
        part: Value,
    },
    /// The session's own attributes changed.
    SessionUpdated {
        /// The session.
        id: String,
        /// Its title, if it changed.
        title: Option<String>,
        /// The agent it runs under, if it changed.
        agent: Option<String>,
        /// The model it runs under, if it changed.
        model: Option<String>,
        /// What to do with its archived state.
        archived: Archived,
    },
    /// The session's transcript was truncated from a message onward.
    SessionReverted {
        /// The session it was truncated in.
        session_id: String,
        /// The first message to delete. `None` empties the session.
        at: Option<String>,
    },
    /// A truncation was taken back.
    SessionRevertUndone {
        /// The session it was taken back in.
        session_id: String,
        /// The sequence of the revert being undone.
        undoing: i64,
    },
    /// A provider attempt was abandoned before any tools ran.
    RetryScheduled {
        /// The aggregate that owns the step.
        session_id: String,
        /// The still-open assistant message reused for the next attempt.
        message_id: String,
    },
    /// A step finished.
    StepEnded {
        /// The message it produced.
        message_id: String,
        /// The session to roll the usage up into, if the payload said.
        session_id: Option<String>,
        /// How the model stopped.
        finish: String,
        /// Money it cost.
        cost: f64,
        /// Tokens it cost.
        tokens: crate::model::TokenUsage,
    },
    /// A step failed.
    StepFailed {
        /// The message it was working on.
        message_id: String,
        /// What went wrong.
        error: String,
    },
    /// A turn started.
    ExecutionStarted {
        /// The session it started in.
        session_id: String,
        /// Sequence of the durable start event that owns the claim.
        execution_id: i64,
        /// Existing claim that an explicit recovery start must replace.
        recovery_from: Option<i64>,
    },
    /// A turn finished, one way or another.
    ExecutionFinished {
        /// The session it finished in.
        session_id: String,
        /// Execution whose terminal event was persisted, when present.
        execution_id: Option<i64>,
    },
    /// A turn was interrupted.
    ExecutionInterrupted {
        /// The session it was interrupted in.
        session_id: String,
        /// Whether the process was shut down rather than the turn finishing.
        ///
        /// A shutdown leaves the claim in place on purpose: it is the only
        /// evidence that something was in flight.
        shutdown: bool,
        /// Execution whose interruption was persisted, when present.
        execution_id: Option<i64>,
    },
}

/// What a durable fact means.
///
/// The engine's half of the projection: given a kind and a payload, the
/// read-model change it implies. The host's half is the SQL that writes it
/// down.
///
/// A fact that implies nothing returns `None`: most of the log is facts that
/// matter for replay and recovery rather than rows anybody queries.
///
/// # Examples
///
/// A fact the read model cares about becomes a typed delta:
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::bus::kind;
/// use neurust_core::log::{project, Projection};
///
/// // A message update carries the message itself, under `info`.
/// let payload = r#"{"info":{"id":"msg_1","sessionId":"ses_1"},"parts":[]}"#;
/// let Some(Projection::MessageUpdated { info, .. }) =
///     project("ses_1", 1, kind::MESSAGE_UPDATED, payload)?
/// else {
///     panic!("a message update projects a message");
/// };
/// assert_eq!(info["id"], "msg_1");
/// # Ok(())
/// # }
/// ```
///
/// A fact nobody queries projects into nothing, and is logged anyway for
/// replay and recovery:
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::bus::kind;
/// use neurust_core::log::project;
///
/// assert!(project("ses_1", 2, kind::TEXT_DELTA, "{}")?.is_none());
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// Returns an error if the payload is not valid JSON.
pub fn project(
    session_id: &str,
    event_seq: i64,
    kind: &str,
    payload: &str,
) -> Result<Option<Projection>> {
    use crate::bus::kind;
    // Only the kinds that are folded are read. The rest are facts for replay.
    if !FOLDED.contains(&kind) {
        return Ok(None);
    }
    let value: Value =
        serde_json::from_str(payload).map_err(|err| crate::Error::msg(format!("{kind}: {err}")))?;
    let projection = match kind {
        kind::MESSAGE_UPDATED => Projection::MessageUpdated {
            info: value.get("info").cloned().unwrap_or(Value::Null),
            parts: value.get("parts").and_then(Value::as_array).cloned().unwrap_or_default(),
        },
        kind::MESSAGE_PART_UPDATED => Projection::MessagePartUpdated { part: value.clone() },
        kind::SESSION_UPDATED => Projection::SessionUpdated {
            id: value
                .get("id")
                .or_else(|| value.get("sessionID"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            title: value.get("title").and_then(Value::as_str).map(str::to_string),
            agent: value
                .get("agent")
                .or_else(|| value.get("agent_id"))
                .and_then(Value::as_str)
                .map(str::to_string),
            model: value
                .get("model")
                .or_else(|| value.get("model_ref"))
                .and_then(Value::as_str)
                .map(str::to_string),
            // `null` for archived means "not archived"; absent means "leave it
            // alone". Collapsing the two would make every rename un-archive a
            // session.
            archived: match value.get("archived_at") {
                Some(Value::Null) => Archived::Set(false),
                Some(Value::Number(number)) => {
                    Archived::Set(number.as_i64().is_some_and(|at| at > 0))
                }
                Some(Value::Bool(flag)) => Archived::Set(*flag),
                _ => Archived::Unchanged,
            },
        },
        kind::SESSION_REVERTED => Projection::SessionReverted {
            session_id: session_id.to_string(),
            at: value.get("at").and_then(Value::as_str).map(str::to_string),
        },
        kind::SESSION_REVERT_UNDONE => Projection::SessionRevertUndone {
            session_id: session_id.to_string(),
            undoing: value.get("undoing").and_then(Value::as_i64).unwrap_or_default(),
        },
        kind::RETRY_SCHEDULED => {
            let Some(id) = value.get("assistantMessageID").and_then(Value::as_str) else {
                return Ok(None);
            };
            if id.is_empty() {
                return Ok(None);
            }
            Projection::RetryScheduled {
                session_id: session_id.to_string(),
                message_id: id.to_string(),
            }
        }
        kind::STEP_ENDED => Projection::StepEnded {
            message_id: value
                .get("assistantMessageID")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            session_id: value.get("sessionID").and_then(Value::as_str).map(str::to_string),
            finish: value.get("finish").and_then(Value::as_str).unwrap_or("stop").to_string(),
            cost: value.get("cost").and_then(Value::as_f64).unwrap_or_default(),
            tokens: token_usage(value.get("tokens")),
        },
        kind::STEP_FAILED => Projection::StepFailed {
            message_id: value
                .get("assistantMessageID")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            error: value.get("error").and_then(Value::as_str).unwrap_or("step failed").to_string(),
        },
        kind::SESSION_EXECUTION_STARTED => Projection::ExecutionStarted {
            session_id: session_id.to_string(),
            execution_id: event_seq,
            recovery_from: value.get("recovered_from").and_then(Value::as_i64),
        },
        kind::SESSION_EXECUTION_SUCCEEDED | kind::SESSION_EXECUTION_FAILED => {
            Projection::ExecutionFinished {
                session_id: session_id.to_string(),
                execution_id: value.get("execution_id").and_then(Value::as_i64),
            }
        }
        kind::SESSION_EXECUTION_INTERRUPTED => Projection::ExecutionInterrupted {
            session_id: session_id.to_string(),
            shutdown: value.get("cause").and_then(Value::as_str) == Some("shutdown"),
            execution_id: value.get("execution_id").and_then(Value::as_i64),
        },
        _ => return Ok(None),
    };
    Ok(Some(projection))
}

/// The kinds that are folded into the read model.
///
/// Other kinds are logged and not projected: they are
/// facts that matter for replay and recovery rather than rows anybody queries.
const FOLDED: &[&str] = &[
    crate::bus::kind::MESSAGE_UPDATED,
    crate::bus::kind::MESSAGE_PART_UPDATED,
    crate::bus::kind::SESSION_UPDATED,
    crate::bus::kind::SESSION_REVERTED,
    crate::bus::kind::SESSION_REVERT_UNDONE,
    crate::bus::kind::RETRY_SCHEDULED,
    crate::bus::kind::STEP_ENDED,
    crate::bus::kind::STEP_FAILED,
    crate::bus::kind::SESSION_EXECUTION_STARTED,
    crate::bus::kind::SESSION_EXECUTION_SUCCEEDED,
    crate::bus::kind::SESSION_EXECUTION_FAILED,
    crate::bus::kind::SESSION_EXECUTION_INTERRUPTED,
];

/// The token usage of a payload.
fn token_usage(value: Option<&Value>) -> crate::model::TokenUsage {
    let Some(value) = value else { return crate::model::TokenUsage::default() };
    crate::model::TokenUsage {
        input: value.get("input").and_then(Value::as_u64).unwrap_or_default(),
        output: value.get("output").and_then(Value::as_u64).unwrap_or_default(),
        reasoning: value.get("reasoning").and_then(Value::as_u64).unwrap_or_default(),
        cache_read: value.get("cacheRead").and_then(Value::as_u64).unwrap_or_default(),
        cache_write: value.get("cacheWrite").and_then(Value::as_u64).unwrap_or_default(),
    }
}
