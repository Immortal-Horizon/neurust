//! In-memory implementations of the durability ports.
//!
//! ## Why the engine carries these
//!
//! A host may want no persistence at all: the engine runs, a turn happens, and
//! nothing survives the process.
//!
//! The engine also cannot depend on any implementation. Its tests need a port to
//! talk to, and reaching for a real database would put the engine and the
//! database in a dependency cycle. Cargo allows that through dev-dependencies,
//! and it produces two copies of the engine, so a trait from one is not a trait
//! from the other. The engine's tests use these; the store's tests use the store.
//!
//! ## The read model is a projection
//!
//! There is one log, and the transcript is folded from it on every read, the
//! same relationship the durable implementation has. It is slower than a table
//! with indexes and always right: there is no second copy to drift.

use crate::Result;
use crate::log::{
    Delivery, Event, EventLog, EventPage, ExecutionClaim, Inbox, InboxItem, InstructionState,
    Projection, ProjectionSink, State, Transcript, UndoableRevert,
};
use crate::model::{Message, MessageWithParts, Part, Project, SavedPermission, Session};
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard};

/// Everything, in memory.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::memory::Memory;
/// use std::sync::Arc;
///
/// let memory = Arc::new(Memory::new());
/// let storage = neurust_core::memory::storage(&memory);
///
/// storage.log().append("ses_1", "session.created", "{}")?;
/// assert_eq!(storage.log().cursor("ses_1")?, 1);
/// # Ok(())
/// # }
/// ```
#[derive(Default)]
pub struct Memory {
    log: Mutex<Vec<Event>>,
    /// Serializes execution-claim transitions with execution-fenced inbox
    /// delivery. The individual data locks remain short-lived.
    recovery_lock: Mutex<()>,
    /// The queue, with the session each item is for.
    ///
    /// The item type does not carry its session, the durable one does not
    /// either, because it filters in SQL. In memory there is no SQL, so the
    /// session is kept beside the item.
    inbox: Mutex<Vec<(String, InboxItem)>>,
    kv: Mutex<HashMap<String, Value>>,
    saved: Mutex<Vec<SavedPermission>>,
    instruction_grants: Mutex<HashMap<String, Vec<String>>>,
    instructions: Mutex<HashMap<String, InstructionState>>,
    sessions: Mutex<Vec<Session>>,
    sandbox_modes: Mutex<
        HashMap<String, std::collections::BTreeMap<String, crate::permission::SandboxSelection>>,
    >,
    projects: Mutex<Vec<Project>>,
    /// The next sequence per session.
    sequences: Mutex<HashMap<String, i64>>,
    /// The instruction blobs already sent: session, key, hash, blob id.
    ///
    /// Content-addressed, so an unchanged file reuses its row. Without that
    /// every instruction file looks new on every turn, and the epoch never
    /// settles.
    blobs: Mutex<Vec<(String, String, String, String)>>,
}

impl Memory {
    fn append_event_locked(&self, session_id: &str, kind: &str, payload: &str) -> Result<Event> {
        let mut sequences = lock(&self.sequences);
        let seq = sequences.entry(session_id.to_string()).or_insert(0);
        *seq += 1;
        let seq = *seq;
        drop(sequences);

        let event = Event {
            id: format!("evt_{session_id}_{seq}"),
            aggregate_id: session_id.to_string(),
            seq,
            kind: kind.to_string(),
            payload: payload.to_string(),
            created_at: crate::time::now_ms_i64(),
        };
        lock(&self.log).push(event.clone());
        Ok(event)
    }
}

/// A lock that recovers from a poisoned mutex.
///
/// A test that panics while holding the lock would otherwise take every other
/// test with it, which is a way of losing one failure to a hundred.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|err| err.into_inner())
}

impl Memory {
    /// A new, empty memory.
    #[must_use]
    pub fn new() -> Self {
        Memory::default()
    }

    /// The events of one session, in order.
    fn events_of(&self, session_id: &str) -> Vec<Event> {
        lock(&self.log).iter().filter(|event| event.aggregate_id == session_id).cloned().collect()
    }

    /// The messages of one session, folded from its log.
    fn messages_of(&self, session_id: &str) -> Vec<MessageWithParts> {
        let mut messages: Vec<Message> = Vec::new();
        let mut parts: HashMap<String, Vec<Part>> = HashMap::new();
        let events = self.events_of(session_id);
        // Walk backwards first: an undo restores the prefix before its revert.
        // Skip that interval, not earlier reverts or subsequent messages. This
        // avoids recursively rebuilding the same prefix for every undo.
        let mut visible = Vec::new();
        let mut end = events.len();
        while end > 0 {
            end -= 1;
            let event = &events[end];
            if event.kind == crate::bus::kind::SESSION_REVERT_UNDONE {
                if let Ok(Some(Projection::SessionRevertUndone { undoing, .. })) =
                    crate::log::project(session_id, event.seq, &event.kind, &event.payload)
                    && let Ok(index) = events[..end].binary_search_by_key(&undoing, |e| e.seq)
                    && events[index].kind == crate::bus::kind::SESSION_REVERTED
                {
                    end = index;
                }
                continue;
            }
            visible.push(event);
        }
        for event in visible.into_iter().rev() {
            let Some(projection) =
                crate::log::project(session_id, event.seq, &event.kind, &event.payload)
                    .ok()
                    .flatten()
            else {
                continue;
            };
            match projection {
                Projection::MessageUpdated { info, parts: new_parts } => {
                    if let Ok(message) = serde_json::from_value(info) {
                        upsert(&mut messages, message);
                    }
                    for value in new_parts {
                        if let Ok(part) = serde_json::from_value::<Part>(value) {
                            parts.entry(part.message_id.clone()).or_default().push(part);
                        }
                    }
                }
                Projection::MessagePartUpdated { part } => {
                    if let Ok(part) = serde_json::from_value::<Part>(part) {
                        let entry = parts.entry(part.message_id.clone()).or_default();
                        if let Some(slot) = entry.iter_mut().find(|existing| existing.id == part.id)
                        {
                            *slot = part;
                        } else {
                            entry.push(part);
                        }
                    }
                }
                Projection::RetryScheduled { session_id, message_id } => {
                    if messages.iter().any(|message| {
                        message.id == message_id
                            && message.session_id == session_id
                            && message.role == crate::model::Role::Assistant
                            && message.completed_at.is_none()
                    }) {
                        parts.remove(&message_id);
                    }
                }
                Projection::StepEnded { message_id, finish, cost, tokens, .. } => {
                    if let Some(message) =
                        messages.iter_mut().find(|message| message.id == message_id)
                    {
                        message.completed_at = Some(crate::time::now_ms_i64());
                        message.finish = Some(finish);
                        message.cost = cost;
                        message.tokens = tokens;
                    }
                }
                Projection::StepFailed { message_id, error } => {
                    if let Some(message) =
                        messages.iter_mut().find(|message| message.id == message_id)
                    {
                        message.completed_at = Some(crate::time::now_ms_i64());
                        message.error = Some(error);
                    }
                }
                Projection::SessionReverted { at, .. } => {
                    // The boundary is the first message to delete.
                    if let Some(at) = at {
                        if let Some(boundary) = messages.iter().find(|message| message.id == at) {
                            let cutoff = boundary.created_at;
                            messages.retain(|message| {
                                let keep = (message.created_at, &message.id) < (cutoff, &at);
                                if !keep {
                                    parts.remove(&message.id);
                                }
                                keep
                            });
                        }
                    } else {
                        messages.clear();
                        parts.clear();
                    }
                }
                Projection::ExecutionStarted { .. }
                | Projection::ExecutionFinished { .. }
                | Projection::ExecutionInterrupted { .. } => {}
                Projection::SessionUpdated { .. } | Projection::SessionRevertUndone { .. } => {}
            }
        }
        messages.sort_by(|a, b| (a.created_at, &a.id).cmp(&(b.created_at, &b.id)));
        messages
            .into_iter()
            .map(|message| {
                let mut parts = parts.remove(&message.id).unwrap_or_default();
                parts.sort_by_key(|part| part.ordinal);
                MessageWithParts { message, parts }
            })
            .collect()
    }
}

/// Inserts a message, or replaces the one with the same id.
fn upsert(messages: &mut Vec<Message>, message: Message) {
    match messages.iter_mut().find(|existing| existing.id == message.id) {
        Some(slot) => *slot = message,
        None => messages.push(message),
    }
}

impl EventLog for Memory {
    fn append(&self, session_id: &str, kind: &str, payload: &str) -> Result<Event> {
        let _recovery_guard = lock(&self.recovery_lock);
        self.append_event_locked(session_id, kind, payload)
    }

    fn read_after(&self, session_id: &str, after: i64, limit: usize) -> Result<EventPage> {
        let events: Vec<Event> = self
            .events_of(session_id)
            .into_iter()
            .filter(|event| event.seq > after)
            .take(limit)
            .collect();
        let cursor = events.last().map(|event| event.seq).unwrap_or(after);
        Ok(EventPage { events, cursor })
    }

    fn cursor(&self, session_id: &str) -> Result<i64> {
        Ok(lock(&self.sequences).get(session_id).copied().unwrap_or(0))
    }

    fn count_of_kind(&self, session_id: &str, kind: &str) -> Result<i64> {
        // Saturating rather than a cast: the count cannot exceed the number of
        // events in memory, but a cast is a promise the compiler cannot check.
        let count = self.events_of(session_id).iter().filter(|event| event.kind == kind).count();
        Ok(i64::try_from(count).unwrap_or(i64::MAX))
    }

    fn count(&self, kind: Option<&str>) -> Result<u64> {
        Ok(
            lock(&self.log)
                .iter()
                .filter(|event| kind.is_none_or(|kind| event.kind == kind))
                .count() as u64,
        )
    }

    fn rebuild(&self, session_id: &str) -> Result<usize> {
        Ok(self.events_of(session_id).len())
    }

    fn revert_count(&self, session_id: &str) -> Result<usize> {
        Ok(self
            .events_of(session_id)
            .iter()
            .filter(|event| event.kind == crate::bus::kind::SESSION_REVERTED)
            .count())
    }

    fn anything_said_since_last_revert(&self, session_id: &str) -> Result<bool> {
        let events = self.events_of(session_id);
        let last_revert =
            events.iter().rposition(|event| event.kind == crate::bus::kind::SESSION_REVERTED);
        let said = match last_revert {
            Some(index) => events[index + 1..]
                .iter()
                .any(|event| event.kind == crate::bus::kind::MESSAGE_UPDATED),
            None => events.iter().any(|event| event.kind == crate::bus::kind::MESSAGE_UPDATED),
        };
        Ok(said)
    }

    fn undoable_revert(&self, session_id: &str) -> Result<Option<UndoableRevert>> {
        use crate::bus::kind;
        let events = self.events_of(session_id);
        let Some(event) = events.iter().rev().find(|event| {
            matches!(
                event.kind.as_str(),
                kind::SESSION_REVERTED | kind::SESSION_REVERT_UNDONE | kind::MESSAGE_UPDATED
            )
        }) else {
            return Ok(None);
        };
        if event.kind != kind::SESSION_REVERTED {
            return Ok(None);
        }
        let payload: Value = serde_json::from_str(&event.payload).unwrap_or(Value::Null);
        let count = |key: &str| {
            payload
                .get(key)
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or_default()
        };
        Ok(Some(UndoableRevert {
            from: payload.get("at").and_then(Value::as_str).map(str::to_string),
            seq: event.seq,
            removed_messages: count("removedMessages"),
            removed_parts: count("removedParts"),
        }))
    }

    fn execution_claims(&self) -> Result<Vec<ExecutionClaim>> {
        let events = lock(&self.log);
        let mut claims: Vec<ExecutionClaim> = Vec::new();
        for event in events.iter() {
            match event.kind.as_str() {
                crate::bus::kind::SESSION_EXECUTION_STARTED => {
                    match claims.iter_mut().find(|claim| claim.session_id == event.aggregate_id) {
                        Some(claim) => {
                            claim.attempt += 1;
                            claim.execution_id = event.seq;
                            claim.started_at = event.created_at;
                        }
                        None => claims.push(ExecutionClaim {
                            session_id: event.aggregate_id.clone(),
                            attempt: 1,
                            execution_id: event.seq,
                            started_at: event.created_at,
                        }),
                    }
                }
                crate::bus::kind::SESSION_EXECUTION_INTERRUPTED => {
                    let payload: Value =
                        serde_json::from_str(&event.payload).unwrap_or(Value::Null);
                    let execution_id = payload.get("execution_id").and_then(Value::as_i64);
                    if payload.get("cause").and_then(Value::as_str) != Some("shutdown")
                        && claims.iter().any(|claim| {
                            claim.session_id == event.aggregate_id
                                && execution_id.is_none_or(|id| id == claim.execution_id)
                        })
                    {
                        claims.retain(|claim| claim.session_id != event.aggregate_id);
                    }
                }
                crate::bus::kind::SESSION_EXECUTION_SUCCEEDED
                | crate::bus::kind::SESSION_EXECUTION_FAILED => {
                    let payload: Value =
                        serde_json::from_str(&event.payload).unwrap_or(Value::Null);
                    let execution_id = payload.get("execution_id").and_then(Value::as_i64);
                    claims.retain(|claim| {
                        claim.session_id != event.aggregate_id
                            || execution_id.is_some_and(|id| id != claim.execution_id)
                    });
                }
                _ => {}
            }
        }
        Ok(claims)
    }

    fn resume_execution_claim(
        &self,
        session_id: &str,
        expected_execution_id: i64,
        pending_input_id: &str,
        payload: &str,
    ) -> Result<Option<Event>> {
        let _recovery_guard = lock(&self.recovery_lock);
        let claims = self.execution_claims()?;
        let Some(claim) = claims.into_iter().find(|claim| {
            claim.session_id == session_id && claim.execution_id == expected_execution_id
        }) else {
            return Ok(None);
        };
        let inbox = lock(&self.inbox);
        if !inbox.iter().any(|(owner, item)| {
            owner == session_id && item.id == pending_input_id && item.is_pending()
        }) {
            return Ok(None);
        }
        if inbox.iter().any(|(owner, item)| {
            owner == session_id
                && (item.execution_id == Some(expected_execution_id)
                    || (item.execution_id.is_none()
                        && item.delivered_at.is_some_and(|at| at >= claim.started_at)))
        }) {
            return Ok(None);
        }
        drop(inbox);
        Ok(Some(self.append_event_locked(
            session_id,
            crate::bus::kind::SESSION_EXECUTION_STARTED,
            payload,
        )?))
    }

    fn abandon_execution_claim(
        &self,
        session_id: &str,
        expected_execution_id: i64,
        undelivered_payload: &str,
        delivered_payload: &str,
    ) -> Result<Option<Event>> {
        let _recovery_guard = lock(&self.recovery_lock);
        let claims = self.execution_claims()?;
        let Some(claim) = claims.into_iter().find(|claim| {
            claim.session_id == session_id && claim.execution_id == expected_execution_id
        }) else {
            return Ok(None);
        };
        let delivered = lock(&self.inbox).iter().any(|(owner, item)| {
            owner == session_id
                && (item.execution_id == Some(expected_execution_id)
                    || (item.execution_id.is_none()
                        && item.delivered_at.is_some_and(|at| at >= claim.started_at)))
        });
        let payload = if delivered { delivered_payload } else { undelivered_payload };
        Ok(Some(self.append_event_locked(
            session_id,
            crate::bus::kind::SESSION_EXECUTION_FAILED,
            payload,
        )?))
    }
}

impl ProjectionSink for Memory {
    /// Nothing to write: the transcript is folded from the log on every read,
    /// so there is no second copy to keep in step.
    type Tx = ();

    fn write_projection(&self, _tx: &mut Self::Tx, _projection: &Projection) -> Result<()> {
        Ok(())
    }
}

impl Transcript for Memory {
    fn ensure_project(&self, directory: &str) -> Result<String> {
        let mut projects = lock(&self.projects);
        if let Some(project) = projects.iter().find(|project| project.directory == directory) {
            return Ok(project.id.clone());
        }
        let id = format!("prj_{}", projects.len() + 1);
        projects.push(Project {
            id: id.clone(),
            directory: directory.to_string(),
            created_at: crate::time::now_ms_i64(),
        });
        Ok(id)
    }

    fn project(&self, id: &str) -> Result<Option<Project>> {
        Ok(lock(&self.projects).iter().find(|project| project.id == id).cloned())
    }

    fn create_session(&self, session: &Session) -> Result<()> {
        let mut sessions = lock(&self.sessions);
        match sessions.iter_mut().find(|existing| existing.id == session.id) {
            Some(slot) => *slot = session.clone(),
            None => sessions.push(session.clone()),
        }
        Ok(())
    }

    fn update_session(&self, session: &Session) -> Result<()> {
        self.create_session(session)
    }

    fn set_session_mode(&self, id: &str, mode: crate::permission::Mode) -> Result<u64> {
        let mut sessions = lock(&self.sessions);
        let session = sessions
            .iter_mut()
            .find(|session| session.id == id)
            .ok_or_else(|| crate::error::Error::SessionNotFound { session: id.to_string() })?;
        if session.permission_mode == mode {
            return Ok(session.policy_generation);
        }
        let generation = session
            .policy_generation
            .checked_add(1)
            .ok_or_else(|| crate::error::Error::msg("session policy generation exhausted"))?;
        session.permission_mode = mode;
        session.policy_generation = generation;
        Ok(session.policy_generation)
    }

    fn set_session_pinned(&self, id: &str, pinned: bool) -> Result<()> {
        let mut sessions = lock(&self.sessions);
        let session = sessions
            .iter_mut()
            .find(|session| session.id == id)
            .ok_or_else(|| crate::error::Error::SessionNotFound { session: id.to_string() })?;
        session.pinned = pinned;
        Ok(())
    }

    fn delete_session(&self, id: &str) -> Result<()> {
        lock(&self.sessions).retain(|session| session.id != id);
        Ok(())
    }

    fn session(&self, id: &str) -> Result<Option<Session>> {
        Ok(lock(&self.sessions).iter().find(|session| session.id == id).cloned())
    }

    fn sessions(&self, project_id: &str, limit: usize) -> Result<Vec<Session>> {
        let mut sessions: Vec<Session> = lock(&self.sessions)
            .iter()
            .filter(|session| session.project_id == project_id && session.parent_id.is_none())
            .cloned()
            .collect();
        sessions.sort_by_key(|session| {
            (std::cmp::Reverse(session.pinned), std::cmp::Reverse(session.updated_at))
        });
        sessions.truncate(limit);
        Ok(sessions)
    }

    fn children_of(&self, session_id: &str) -> Result<Vec<Session>> {
        Ok(lock(&self.sessions)
            .iter()
            .filter(|session| session.parent_id.as_deref() == Some(session_id))
            .cloned()
            .collect())
    }

    fn message_exists(&self, session_id: &str, message_id: &str) -> Result<bool> {
        Ok(self.messages_of(session_id).iter().any(|entry| entry.message.id == message_id))
    }

    fn messages_with_parts(&self, session_id: &str, limit: usize) -> Result<Vec<MessageWithParts>> {
        let mut messages = self.messages_of(session_id);
        if messages.len() > limit {
            messages.drain(..messages.len() - limit);
        }
        Ok(messages)
    }

    fn messages_page_with_parts(
        &self,
        session_id: &str,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<MessageWithParts>> {
        Ok(self.messages_of(session_id).into_iter().skip(offset).take(limit).collect())
    }

    fn transcript(
        &self,
        session_id: &str,
        upto: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MessageWithParts>> {
        let mut messages = self.messages_of(session_id);
        if let Some(upto) = upto
            && let Some(index) = messages.iter().position(|entry| entry.message.id == upto)
        {
            messages.truncate(index + 1);
        }
        if messages.len() > limit {
            messages.drain(..messages.len() - limit);
        }
        Ok(messages)
    }

    fn transcript_counts(&self, session_id: &str) -> Result<(usize, usize)> {
        let messages = self.messages_of(session_id);
        let parts = messages.iter().map(|entry| entry.parts.len()).sum();
        Ok((messages.len(), parts))
    }

    fn count_from(&self, session_id: &str, from: Option<&str>) -> Result<(usize, usize)> {
        let messages = self.messages_of(session_id);
        let kept: Vec<&MessageWithParts> = match from {
            Some(from) => messages.iter().skip_while(|entry| entry.message.id != from).collect(),
            None => messages.iter().collect(),
        };
        let parts = kept.iter().map(|entry| entry.parts.len()).sum();
        Ok((kept.len(), parts))
    }
}

impl Inbox for Memory {
    fn admit(
        &self,
        id: &str,
        session_id: &str,
        kind: &str,
        payload: &str,
        _meta: Option<&str>,
        delivery: Delivery,
        at: i64,
    ) -> Result<bool> {
        let mut items = lock(&self.inbox);
        if items.iter().any(|(_, item)| item.id == id) {
            return Ok(false);
        }
        items.push((
            session_id.to_string(),
            InboxItem {
                id: id.to_string(),
                kind: kind.to_string(),
                payload: payload.to_string(),
                delivery,
                enqueued_at: at,
                delivered_at: None,
                execution_id: None,
                cancelled_at: None,
            },
        ));
        Ok(true)
    }

    fn admit_prompt(
        &self,
        id: &str,
        session_id: &str,
        payload: &str,
        _meta: Option<&str>,
        delivery: Delivery,
        at: i64,
    ) -> Result<bool> {
        let sessions = lock(&self.sessions);
        let session = sessions
            .iter()
            .find(|session| session.id == session_id)
            .ok_or_else(|| crate::error::Error::SessionNotFound { session: session_id.into() })?;
        let mut items = lock(&self.inbox);
        if items.iter().any(|(_, item)| item.id == id) {
            return Ok(false);
        }
        let mut payload: serde_json::Value = serde_json::from_str(payload)?;
        let object = payload
            .as_object_mut()
            .ok_or_else(|| crate::error::Error::msg("prompt payload must be a JSON object"))?;
        object.insert(
            "permission_mode".into(),
            serde_json::Value::String(session.permission_mode.as_str().to_string()),
        );
        object.insert("policy_generation".into(), serde_json::json!(session.policy_generation));
        let sandbox_modes = lock(&self.sandbox_modes).get(session_id).cloned().unwrap_or_default();
        object.insert("sandbox_modes".into(), serde_json::json!(sandbox_modes));
        items.push((
            session_id.to_string(),
            InboxItem {
                id: id.to_string(),
                kind: "prompt".to_string(),
                payload: serde_json::to_string(&payload)?,
                delivery,
                enqueued_at: at,
                delivered_at: None,
                execution_id: None,
                cancelled_at: None,
            },
        ));
        Ok(true)
    }

    fn admit_prompt_with_mode(
        &self,
        id: &str,
        session_id: &str,
        payload: &str,
        _meta: Option<&str>,
        delivery: Delivery,
        mode: crate::permission::Mode,
        at: i64,
    ) -> Result<Option<u64>> {
        let mut payload: serde_json::Value = serde_json::from_str(payload)?;
        let object = payload
            .as_object_mut()
            .ok_or_else(|| crate::error::Error::msg("prompt payload must be a JSON object"))?;
        let mut sessions = lock(&self.sessions);
        let mut items = lock(&self.inbox);
        if items.iter().any(|(_, item)| item.id == id) {
            return Ok(None);
        }
        let session = sessions
            .iter_mut()
            .find(|session| session.id == session_id)
            .ok_or_else(|| crate::error::Error::SessionNotFound { session: session_id.into() })?;
        if session.permission_mode != mode {
            session.policy_generation = session
                .policy_generation
                .checked_add(1)
                .ok_or_else(|| crate::error::Error::msg("session policy generation exhausted"))?;
            session.permission_mode = mode;
        }
        let generation = session.policy_generation;
        object
            .insert("permission_mode".into(), serde_json::Value::String(mode.as_str().to_string()));
        object.insert("policy_generation".into(), serde_json::json!(generation));
        let sandbox_modes = lock(&self.sandbox_modes).get(session_id).cloned().unwrap_or_default();
        object.insert("sandbox_modes".into(), serde_json::json!(sandbox_modes));
        items.push((
            session_id.to_string(),
            InboxItem {
                id: id.to_string(),
                kind: "prompt".into(),
                payload: serde_json::to_string(&payload)?,
                delivery,
                enqueued_at: at,
                delivered_at: None,
                execution_id: None,
                cancelled_at: None,
            },
        ));
        Ok(Some(generation))
    }

    fn items(&self, session_id: &str) -> Result<Vec<InboxItem>> {
        Ok(lock(&self.inbox)
            .iter()
            .filter(|(session, _)| session == session_id)
            .map(|(_, item)| item.clone())
            .collect())
    }

    fn item(&self, id: &str, session_id: &str) -> Result<Option<InboxItem>> {
        Ok(lock(&self.inbox)
            .iter()
            .find(|(session, item)| session == session_id && item.id == id)
            .map(|(_, item)| item.clone()))
    }

    fn next(&self, session_id: &str, steers_only: bool) -> Result<Option<InboxItem>> {
        let items = lock(&self.inbox);
        Ok(items
            .iter()
            .filter(|(session, item)| session == session_id && item.is_pending())
            .filter(|(_, item)| !steers_only || item.delivery == Delivery::Steer)
            .min_by_key(|(_, item)| item.enqueued_at)
            .map(|(_, item)| item.clone()))
    }

    fn deliver(&self, id: &str, session_id: &str, delivered_at: i64) -> Result<bool> {
        let _recovery_guard = lock(&self.recovery_lock);
        if self.execution_claims()?.iter().any(|claim| claim.session_id == session_id) {
            return Ok(false);
        }
        let mut items = lock(&self.inbox);
        match items.iter_mut().find(|(session, item)| session == session_id && item.id == id) {
            Some((_, item)) => {
                item.delivered_at = Some(delivered_at);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn deliver_for_execution(
        &self,
        id: &str,
        session_id: &str,
        execution_id: i64,
        delivered_at: i64,
    ) -> Result<bool> {
        let _recovery_guard = lock(&self.recovery_lock);
        if !self
            .execution_claims()?
            .iter()
            .any(|claim| claim.session_id == session_id && claim.execution_id == execution_id)
        {
            return Ok(false);
        }
        let mut items = lock(&self.inbox);
        match items
            .iter_mut()
            .find(|(owner, item)| owner == session_id && item.id == id && item.is_pending())
        {
            Some((_, item)) => {
                item.delivered_at = Some(delivered_at);
                item.execution_id = Some(execution_id);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn cancel(&self, id: &str, session_id: &str, cancelled_at: i64) -> Result<bool> {
        let mut items = lock(&self.inbox);
        match items.iter_mut().find(|(session, item)| session == session_id && item.id == id) {
            Some((_, item)) => {
                item.cancelled_at = Some(cancelled_at);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn release_for_execution(&self, id: &str, session_id: &str, execution_id: i64) -> Result<bool> {
        let _recovery_guard = lock(&self.recovery_lock);
        if !self
            .execution_claims()?
            .iter()
            .any(|claim| claim.session_id == session_id && claim.execution_id == execution_id)
        {
            return Ok(false);
        }
        let mut items = lock(&self.inbox);
        let Some((_, item)) =
            items.iter_mut().find(|(session, item)| session == session_id && item.id == id)
        else {
            return Ok(false);
        };
        if item.execution_id != Some(execution_id)
            || item.delivered_at.is_none()
            || item.cancelled_at.is_some()
        {
            return Ok(false);
        }
        item.delivered_at = None;
        item.execution_id = None;
        Ok(true)
    }

    fn set_delivery(&self, id: &str, session_id: &str, delivery: Delivery) -> Result<bool> {
        let mut items = lock(&self.inbox);
        match items.iter_mut().find(|(session, item)| session == session_id && item.id == id) {
            Some((_, item)) => {
                item.delivery = delivery;
                Ok(true)
            }
            None => Ok(false),
        }
    }

    fn pending_count(&self, session_id: &str) -> Result<usize> {
        Ok(lock(&self.inbox)
            .iter()
            .filter(|(session, item)| session == session_id && item.is_pending())
            .count())
    }
}

impl crate::log::SessionPolicyStore for Memory {
    fn session_sandbox_modes(
        &self,
        session_id: &str,
    ) -> Result<std::collections::BTreeMap<String, crate::permission::SandboxSelection>> {
        Ok(lock(&self.sandbox_modes).get(session_id).cloned().unwrap_or_default())
    }

    fn set_session_sandbox_modes(
        &self,
        session_id: &str,
        modes: std::collections::BTreeMap<String, crate::permission::SandboxSelection>,
    ) -> Result<u64> {
        if modes.values().any(|selection| {
            selection.mode != crate::permission::SandboxMode::Secure && !selection.acknowledged
        }) {
            return Err(crate::error::Error::msg(
                "weaker sandbox selections require explicit acknowledgement",
            ));
        }
        let mut sessions = lock(&self.sessions);
        let session = sessions
            .iter_mut()
            .find(|session| session.id == session_id)
            .ok_or_else(|| crate::error::Error::SessionNotFound { session: session_id.into() })?;
        let mut stored = lock(&self.sandbox_modes);
        let current = stored.get(session_id).cloned().unwrap_or_default();
        if current == modes {
            return Ok(session.policy_generation);
        }
        session.policy_generation = session
            .policy_generation
            .checked_add(1)
            .ok_or_else(|| crate::error::Error::msg("session policy generation exhausted"))?;
        if modes.is_empty() {
            stored.remove(session_id);
        } else {
            stored.insert(session_id.to_owned(), modes);
        }
        Ok(session.policy_generation)
    }
}

impl State for Memory {
    fn kv_get(&self, key: &str) -> Result<Option<Value>> {
        Ok(lock(&self.kv).get(key).cloned())
    }

    fn kv_set(&self, key: &str, value: &Value) -> Result<()> {
        lock(&self.kv).insert(key.to_string(), value.clone());
        Ok(())
    }

    fn kv_remove(&self, key: &str) -> Result<()> {
        lock(&self.kv).remove(key);
        Ok(())
    }
}

impl crate::log::PermissionStore for Memory {
    fn saved_permissions(&self, project_id: &str) -> Result<Vec<SavedPermission>> {
        Ok(lock(&self.saved).iter().filter(|rule| rule.project_id == project_id).cloned().collect())
    }

    fn save_permission(&self, project_id: &str, action: &str, resources: &[String]) -> Result<()> {
        let mut saved = lock(&self.saved);
        for resource in resources {
            if saved.iter().any(|rule| {
                rule.project_id == project_id && rule.action == action && rule.resource == *resource
            }) {
                continue;
            }
            let id = format!("per_{}", saved.len() + 1);
            saved.push(SavedPermission {
                id,
                project_id: project_id.to_string(),
                action: action.to_string(),
                resource: resource.clone(),
                created_at: crate::time::now_ms_i64(),
            });
        }
        Ok(())
    }

    fn delete_saved_permission(&self, id: &str) -> Result<()> {
        lock(&self.saved).retain(|rule| rule.id != id);
        Ok(())
    }
}

impl crate::log::InstructionStore for Memory {
    fn session_instruction_grants(&self, session_id: &str) -> Result<Vec<String>> {
        Ok(lock(&self.instruction_grants).get(session_id).cloned().unwrap_or_default())
    }

    fn grant_session_instruction_file(&self, session_id: &str, path: &str) -> Result<()> {
        let mut grants = lock(&self.instruction_grants);
        let paths = grants.entry(session_id.to_owned()).or_default();
        if !paths.iter().any(|existing| existing == path) {
            paths.push(path.to_owned());
        }
        Ok(())
    }

    fn instruction_state(&self, session_id: &str) -> Result<Option<InstructionState>> {
        Ok(lock(&self.instructions).get(session_id).cloned())
    }

    fn put_instruction_state(&self, state: &InstructionState) -> Result<()> {
        lock(&self.instructions).insert(state.session_id.clone(), state.clone());
        Ok(())
    }

    fn clear_instruction_state(&self, session_id: &str) -> Result<bool> {
        Ok(lock(&self.instructions).remove(session_id).is_some())
    }

    fn advance_instruction_epoch(
        &self,
        session_id: &str,
        epoch_id: &str,
        frozen: Option<&str>,
    ) -> Result<InstructionState> {
        let previous = lock(&self.instructions).get(session_id).cloned();
        let state = InstructionState {
            session_id: session_id.to_string(),
            epoch_id: epoch_id.to_string(),
            initial_blob_ids: previous
                .as_ref()
                .map(|state| {
                    let mut ids = state.initial_blob_ids.clone();
                    for id in &state.updated_blob_ids {
                        if !ids.contains(id) {
                            ids.push(id.clone());
                        }
                    }
                    ids
                })
                .unwrap_or_default(),
            updated_blob_ids: Vec::new(),
            frozen_update_text: frozen.map(str::to_string),
            updated_at: crate::time::now_ms_i64(),
        };
        lock(&self.instructions).insert(session_id.to_string(), state.clone());
        Ok(state)
    }

    fn instruction_blob_id(
        &self,
        session_id: &str,
        key: &str,
        hash: &str,
    ) -> Result<Option<String>> {
        let blobs = lock(&self.blobs);
        Ok(blobs
            .iter()
            .find(|(session, blob_key, blob_hash, _)| {
                *session == session_id && blob_key == key && blob_hash == hash
            })
            .map(|(_, _, _, id)| id.clone()))
    }

    fn insert_instruction_blob(
        &self,
        id: &str,
        session_id: &str,
        key: &str,
        hash: &str,
        _content: &str,
        _created_at: i64,
    ) -> Result<()> {
        let mut blobs = lock(&self.blobs);
        let entry = (session_id.to_string(), key.to_string(), hash.to_string(), id.to_string());
        if !blobs.contains(&entry) {
            blobs.push(entry);
        }
        Ok(())
    }
}

/// The engine's handle over a memory.
///
/// One handle, seven ports, nothing durable.
#[must_use]
pub fn storage(memory: &std::sync::Arc<Memory>) -> Arc<crate::log::Storage> {
    Arc::new(crate::log::Storage::new(
        Arc::clone(memory) as Arc<dyn EventLog>,
        Arc::clone(memory) as Arc<dyn Transcript>,
        Arc::clone(memory) as Arc<dyn Inbox>,
        Arc::clone(memory) as Arc<dyn State>,
        Arc::clone(memory) as Arc<dyn crate::log::PermissionStore>,
        Arc::clone(memory) as Arc<dyn crate::log::InstructionStore>,
        Arc::clone(memory) as Arc<dyn crate::log::SessionPolicyStore>,
    ))
}

#[cfg(test)]
mod execution_claim_tests {
    use super::Memory;
    use crate::log::{Delivery, EventLog, Inbox};

    #[test]
    fn shutdown_interruption_preserves_a_claim_like_sqlite() {
        let memory = Memory::new();
        memory.append("ses_1", "session.execution.started", "{}").unwrap();
        memory.append("ses_1", "session.execution.interrupted", r#"{"cause":"shutdown"}"#).unwrap();
        assert_eq!(memory.execution_claims().unwrap().len(), 1);

        memory.append("ses_1", "session.execution.interrupted", r#"{"cause":"user"}"#).unwrap();
        assert!(memory.execution_claims().unwrap().is_empty());
    }

    #[test]
    fn inbox_release_requires_a_live_execution_claim() {
        let memory = Memory::new();
        let execution_id = memory.append("ses_1", "session.execution.started", "{}").unwrap().seq;
        memory.admit("inb_1", "ses_1", "prompt", "{}", None, Delivery::Queue, 1).unwrap();
        assert!(memory.deliver_for_execution("inb_1", "ses_1", execution_id, 2).unwrap());
        memory
            .append(
                "ses_1",
                "session.execution.succeeded",
                &serde_json::json!({"execution_id": execution_id}).to_string(),
            )
            .unwrap();

        assert!(!memory.release_for_execution("inb_1", "ses_1", execution_id).unwrap());
        assert!(
            memory.item("inb_1", "ses_1").unwrap().is_some_and(|item| item.delivered_at.is_some())
        );
    }
}
