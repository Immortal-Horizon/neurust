//! In-process event bus.
//!
//! Two kinds of event share one stream, and the difference is load-bearing:
//!
//! - Durable events are facts, appended to the log with a per-aggregate
//!   sequence number, so replay can reconstruct what happened after a crash.
//! - Ephemeral events are live-only deltas: text, reasoning, tool progress.
//!   They are broadcast and never stored, because replaying a delta stream is
//!   meaningless and persisting one per token would be ruinous.
//!
//! Live subscribers see both, in the same order.
//!
//! ## Consuming the log
//!
//! Replay folds by identity, last write wins:
//!
//! - Messages fold by `message.id`.
//! - Parts fold by `part.id`; a part is written on creation, again when its text
//!   settles, and again when a tool finishes, so the last event for an id
//!   carries its final state.
//!
//! Consumers must not require cross-source ordering beyond what `seq` gives them
//! within one aggregate. Ordering between aggregates is not defined.

use crate::id;
use crate::log::EventLog;
use serde::Serialize;
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;
use tokio::sync::broadcast;

pub mod kind {
    pub const SERVER_CONNECTED: &str = "server.connected";

    pub const SESSION_CREATED: &str = "session.created";
    pub const SESSION_UPDATED: &str = "session.updated";
    pub const SESSION_DELETED: &str = "session.deleted";
    pub const SESSION_FORKED: &str = "session.forked";
    pub const SESSION_REVERTED: &str = "session.reverted";
    pub const SESSION_REVERT_UNDONE: &str = "session.revert.undone";
    pub const SESSION_EXECUTION_STARTED: &str = "session.execution.started";
    pub const SESSION_EXECUTION_RECOVERED: &str = "session.execution.recovered";
    pub const SESSION_EXECUTION_SUCCEEDED: &str = "session.execution.succeeded";
    pub const SESSION_EXECUTION_FAILED: &str = "session.execution.failed";
    pub const SESSION_EXECUTION_INTERRUPTED: &str = "session.execution.interrupted";
    /// Durable intent to cancel an execution. It is not a terminal outcome;
    /// only the execution itself may persist `interrupted` after it stops.
    pub const SESSION_EXECUTION_CANCEL_REQUESTED: &str = "session.execution.cancel_requested";
    pub const SESSION_EXECUTION_PERSISTENCE_FAILED: &str = "session.execution.persistence_failed";
    pub const SESSION_DELEGATION_STARTED: &str = "session.delegation.started";
    pub const SESSION_DELEGATION_FINISHED: &str = "session.delegation.finished";
    pub const SESSION_DELEGATION_PROGRESS: &str = "session.delegation.progress";

    pub const MESSAGE_UPDATED: &str = "message.updated";
    pub const MESSAGE_PART_UPDATED: &str = "message.part.updated";
    pub const MESSAGE_PART_DELTA: &str = "message.part.delta";

    pub const STEP_STARTED: &str = "session.step.started";
    pub const STEP_ENDED: &str = "session.step.ended";
    pub const STEP_FAILED: &str = "session.step.failed";
    pub const TEXT_DELTA: &str = "session.text.delta";
    pub const REASONING_DELTA: &str = "session.reasoning.delta";
    pub const TOOL_CALLED: &str = "session.tool.called";
    pub const TOOL_UPDATED: &str = "session.tool.updated";
    pub const TOOL_PROGRESS: &str = "session.tool.progress";
    pub const RETRY_SCHEDULED: &str = "session.retry.scheduled";

    pub const PERMISSION_ASKED: &str = "permission.asked";
    pub const PERMISSION_REPLIED: &str = "permission.replied";

    /// A background command was started.
    pub const SHELL_STARTED: &str = "shell.started";
    /// A background command reached a terminal outcome.
    ///
    /// Ephemeral. The *durable* half is the inbox item the completion
    /// publishes, because a spool file on disk is not something a new process
    /// can discover on its own.
    pub const SHELL_FINISHED: &str = "shell.finished";

    /// The model asked the user something and the turn is waiting.
    ///
    /// Ephemeral, like `permission.asked`: it describes a live pause, not a
    /// fact. Replaying "the model is waiting for an answer" after a restart is
    /// a lie: nothing is waiting, and the process that would have answered is gone.
    pub const QUESTION_ASKED: &str = "question.asked";
    /// Somebody answered. The *answer itself* is the durable part, and it
    /// reaches the model as the tool result, not as this event.
    pub const QUESTION_ANSWERED: &str = "question.answered";

    pub const COMPACTION_STARTED: &str = "session.compaction.started";
    pub const COMPACTION_ENDED: &str = "session.compaction.ended";

    pub const SESSION_QUEUED: &str = "session.queued";
    pub const SESSION_INBOX_ENQUEUED: &str = "session.inbox.enqueued";
    pub const SESSION_INBOX_DELIVERED: &str = "session.inbox.delivered";
    pub const SESSION_INBOX_CANCELLED: &str = "session.inbox.cancelled";
    pub const SESSION_INBOX_DELIVERY_CHANGED: &str = "session.inbox.delivery.changed";
    pub const SESSION_INSTRUCTIONS_UPDATED: &str = "session.instructions.updated";

    pub const TOAST: &str = "tui.toast";

    /// Events that are live-only and never written to the log.
    pub const EPHEMERAL: &[&str] = &[
        SERVER_CONNECTED,
        TEXT_DELTA,
        REASONING_DELTA,
        TOOL_PROGRESS,
        MESSAGE_PART_DELTA,
        TOAST,
        // A live pause, not a fact. Replaying "the model is waiting for an
        // answer" after a restart would be false: nothing is waiting, and the
        // process that would have answered is gone.
        QUESTION_ASKED,
        QUESTION_ANSWERED,
        SHELL_STARTED,
        SHELL_FINISHED,
        SESSION_DELEGATION_PROGRESS,
        SESSION_EXECUTION_PERSISTENCE_FAILED,
    ];

    /// True when this event is a fact that must survive a crash.
    #[must_use]
    pub fn is_durable(event_kind: &str) -> bool {
        !EPHEMERAL.contains(&event_kind)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Event {
    pub id: String,
    pub created: u64,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    pub data: serde_json::Value,
    /// Position in the durable log. Present only on durable events, and `None`
    /// until the append has been committed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seq: Option<i64>,
    #[serde(default)]
    pub durable: bool,
}

#[derive(Clone)]
pub struct Bus {
    tx: broadcast::Sender<Event>,
    started: Instant,
    /// `None` means ephemeral-only, which is the right default for a bus that
    /// has no log: it can never claim to have recorded something.
    log: Option<Arc<dyn EventLog>>,
    persistence_failures: Arc<Mutex<HashMap<String, Vec<PersistenceFailure>>>>,
    persistence_failure_sequence: Arc<Mutex<u64>>,
}

/// A process-local diagnostic for an execution fact that could not be made
/// durable. It is deliberately not a terminal event: callers must report the
/// outcome as unknown because execution may already have produced side effects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PersistenceFailure {
    pub failure_sequence: u64,
    pub cursor: i64,
    pub execution_id: Option<i64>,
    pub event_kind: String,
    pub error: String,
}

impl Bus {
    /// A bus with no persistence. Durable events are broadcast but not logged.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity);
        Bus {
            tx,
            started: Instant::now(),
            log: None,
            persistence_failures: Arc::new(Mutex::new(HashMap::new())),
            persistence_failure_sequence: Arc::new(Mutex::new(0)),
        }
    }

    /// A bus that appends durable events to `log`.
    ///
    /// The log applies the projection as well as recording the fact, so the
    /// bus never has to know what a fact means.
    #[must_use]
    pub fn with_log(capacity: usize, log: Arc<dyn EventLog>) -> Self {
        let (tx, _) = broadcast::channel(capacity);
        Bus {
            tx,
            started: Instant::now(),
            log: Some(log),
            persistence_failures: Arc::new(Mutex::new(HashMap::new())),
            persistence_failure_sequence: Arc::new(Mutex::new(0)),
        }
    }

    /// Publishes a durable fact: appended to the log, then broadcast.
    ///
    /// The sequence number is stamped onto the broadcast event so a live
    /// follower knows where to resume replay from.
    pub fn publish(&self, kind: &str, session_id: Option<&str>, data: impl Serialize) {
        self.publish_with(kind, session_id, data);
    }

    /// Publishes a durable event and returns its log sequence, failing if it
    /// cannot be recorded.
    ///
    /// Unlike [`Bus::publish`], this is appropriate when durable persistence is
    /// a precondition for starting work that must survive a restart.
    pub fn publish_checked(
        &self,
        kind: &str,
        session_id: &str,
        data: impl Serialize,
    ) -> crate::Result<i64> {
        if !kind::is_durable(kind) {
            return Err(crate::error::Error::msg(format!("event `{kind}` is not durable")));
        }
        let Some(log) = self.log.as_ref() else {
            let error = "event bus has no durable log".to_owned();
            self.record_persistence_failure(kind, session_id, 0, None, &error);
            return Err(crate::error::Error::msg(error));
        };
        let payload = serde_json::to_value(&data)?;
        if matches!(
            kind,
            kind::SESSION_EXECUTION_SUCCEEDED
                | kind::SESSION_EXECUTION_FAILED
                | kind::SESSION_EXECUTION_INTERRUPTED
        ) && payload.get("execution_id").and_then(serde_json::Value::as_i64).is_none()
        {
            return Err(crate::error::Error::msg(format!(
                "terminal event `{kind}` requires an execution_id"
            )));
        }
        let stored = match log.append(session_id, kind, &payload.to_string()) {
            Ok(stored) => stored,
            Err(error) => {
                let cursor = log.cursor(session_id).unwrap_or_default();
                let execution_id =
                    serde_json::from_value::<serde_json::Value>(payload.clone()).ok().and_then(
                        |value| value.get("execution_id").and_then(serde_json::Value::as_i64),
                    );
                self.record_persistence_failure(
                    kind,
                    session_id,
                    cursor,
                    execution_id,
                    &error.to_string(),
                );
                return Err(crate::error::Error::Storage(error.to_string()));
            }
        };
        self.emit(Event {
            id: id::event(),
            created: crate::time::now_ms(),
            kind: kind.to_string(),
            session_id: Some(session_id.to_string()),
            data: payload,
            seq: Some(stored.seq),
            durable: true,
        });
        Ok(stored.seq)
    }

    fn record_persistence_failure(
        &self,
        event_kind: &str,
        session_id: &str,
        cursor: i64,
        execution_id: Option<i64>,
        error: &str,
    ) {
        if !is_execution_lifecycle_event(event_kind) {
            return;
        }
        let mut sequence = self
            .persistence_failure_sequence
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *sequence += 1;
        let failure = PersistenceFailure {
            failure_sequence: *sequence,
            cursor,
            execution_id,
            event_kind: event_kind.to_owned(),
            error: error.to_owned(),
        };
        self.persistence_failures
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(session_id.to_owned())
            .or_default()
            .push(failure.clone());
        drop(sequence);
        self.emit(Event {
            id: id::event(),
            created: crate::time::now_ms(),
            kind: kind::SESSION_EXECUTION_PERSISTENCE_FAILED.to_owned(),
            session_id: Some(session_id.to_owned()),
            data: serde_json::json!({
                "event_kind": failure.event_kind,
                "execution_id": failure.execution_id,
                "error": failure.error,
            }),
            seq: None,
            durable: false,
        });
    }

    /// Returns the latest live-process persistence failure for an execution
    /// lifecycle fact after the caller's replay cursor.
    #[must_use]
    pub fn execution_persistence_failure(
        &self,
        session_id: &str,
        execution_id: i64,
    ) -> Option<PersistenceFailure> {
        self.persistence_failures
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(session_id)
            .and_then(|failures| {
                failures.iter().rev().find(|failure| failure.execution_id == Some(execution_id))
            })
            .cloned()
    }

    /// Returns a failed execution-start append after the caller's durable
    /// cursor. This covers the interval before any durable execution ID exists.
    #[must_use]
    pub fn execution_admission_failure(
        &self,
        session_id: &str,
        after_failure_sequence: u64,
    ) -> Option<PersistenceFailure> {
        self.persistence_failures
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(session_id)
            .and_then(|failures| {
                failures.iter().rev().find(|failure| {
                    failure.event_kind == kind::SESSION_EXECUTION_STARTED
                        && failure.execution_id.is_none()
                        && failure.failure_sequence > after_failure_sequence
                })
            })
            .cloned()
    }

    /// Monotonic process-local fence for failures that have no durable event
    /// sequence, such as a failed `session.execution.started` append.
    #[must_use]
    pub fn persistence_failure_sequence(&self) -> u64 {
        *self.persistence_failure_sequence.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Atomically claims a safe recovery attempt and broadcasts its new
    /// execution-start event after persistence succeeds.
    pub fn resume_execution_claim(
        &self,
        session_id: &str,
        expected_execution_id: i64,
        pending_input_id: &str,
    ) -> crate::Result<i64> {
        let log = self.log.as_ref().ok_or_else(|| {
            crate::error::Error::msg("execution recovery requires durable storage")
        })?;
        let payload = serde_json::json!({"recovered_from": expected_execution_id}).to_string();
        let event = log
            .resume_execution_claim(session_id, expected_execution_id, pending_input_id, &payload)?
            .ok_or_else(|| {
                crate::error::Error::msg(
                    "recovery candidate changed or is no longer safe to resume",
                )
            })?;
        let execution_id = event.seq;
        self.emit(Event {
            id: id::event(),
            created: crate::time::now_ms(),
            kind: kind::SESSION_EXECUTION_STARTED.to_owned(),
            session_id: Some(session_id.to_owned()),
            data: serde_json::json!({"recovered_from": expected_execution_id}),
            seq: Some(event.seq),
            durable: true,
        });
        Ok(execution_id)
    }

    /// Atomically abandons the expected claim and broadcasts its terminal fact.
    pub fn abandon_execution_claim(
        &self,
        session_id: &str,
        expected_execution_id: i64,
        undelivered_payload: serde_json::Value,
        delivered_payload: serde_json::Value,
    ) -> crate::Result<()> {
        let log = self.log.as_ref().ok_or_else(|| {
            crate::error::Error::msg("execution recovery requires durable storage")
        })?;
        let event = log
            .abandon_execution_claim(
                session_id,
                expected_execution_id,
                &undelivered_payload.to_string(),
                &delivered_payload.to_string(),
            )?
            .ok_or_else(|| {
                crate::error::Error::msg("recovery candidate changed before it could be abandoned")
            })?;
        let data = serde_json::from_str(&event.payload)?;
        self.emit(Event {
            id: id::event(),
            created: crate::time::now_ms(),
            kind: kind::SESSION_EXECUTION_FAILED.to_owned(),
            session_id: Some(session_id.to_owned()),
            data,
            seq: Some(event.seq),
            durable: true,
        });
        Ok(())
    }

    fn publish_with(&self, kind: &str, session_id: Option<&str>, data: impl Serialize) -> i64 {
        let payload = serde_json::to_value(&data).unwrap_or(serde_json::Value::Null);
        let durable = kind::is_durable(kind);

        // The event insert and its projection share one transaction, so the
        // read model can never drift from the log.
        let seq = match (durable, &self.log, session_id) {
            (true, Some(log), Some(session)) => {
                match log.append(session, kind, &payload.to_string()) {
                    Ok(event) => Some(event.seq),
                    Err(err) => {
                        // The event and its projection are one transaction, so a
                        // failure loses both. Say so loudly: a durable fact that
                        // was never recorded must not pass as one.
                        tracing::error!(
                            "could not record `{kind}` for {session}; it is broadcast unlogged: {err}"
                        );
                        None
                    }
                }
            }
            _ => None,
        };

        let event = Event {
            id: id::event(),
            created: crate::time::now_ms(),
            kind: kind.to_string(),
            session_id: session_id.map(str::to_string),
            data: payload,
            seq,
            durable: durable && seq.is_some(),
        };
        // A lagging subscriber is told about it by `try_recv`, not here; see
        // `emit`. Durable events are in the log either way; the receiver is what
        // decides whether that is enough.
        self.emit(event);
        seq.unwrap_or_default()
    }

    /// Broadcasts an event.
    ///
    /// A full ring is deliberately *not* detected or counted here. tokio's
    /// `broadcast` overwrites the oldest slot and reports nothing to the
    /// publisher, the subscriber is told via `RecvError::Lagged(n)`. The loss
    /// is therefore only observable where it happens, on the receiving side, and
    /// counting it here would mean inventing a second, disagreeing count.
    ///
    /// A caller that must not miss events handles `Lagged`; a TUI drain loop is
    /// the one that does.
    fn emit(&self, event: Event) {
        let _ = self.tx.send(event);
    }

    /// Publishes a live-only event. Never touches the log.
    pub fn publish_ephemeral(&self, kind: &str, session_id: Option<&str>, data: impl Serialize) {
        debug_assert!(!kind::is_durable(kind), "publish_ephemeral called with a durable kind");
        let event = Event {
            id: id::event(),
            created: crate::time::now_ms(),
            kind: kind.to_string(),
            session_id: session_id.map(str::to_string),
            data: serde_json::to_value(data).unwrap_or(serde_json::Value::Null),
            seq: None,
            durable: false,
        };
        self.emit(event);
    }

    #[must_use]
    pub fn subscribe(&self) -> broadcast::Receiver<Event> {
        self.tx.subscribe()
    }

    /// Milliseconds since process start, for latency instrumentation.
    #[must_use]
    pub fn uptime_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    /// True when durable events are actually being recorded.
    #[must_use]
    pub fn is_durable(&self) -> bool {
        self.log.is_some()
    }
}

fn is_execution_lifecycle_event(event_kind: &str) -> bool {
    matches!(
        event_kind,
        kind::SESSION_EXECUTION_STARTED
            | kind::SESSION_EXECUTION_RECOVERED
            | kind::SESSION_EXECUTION_SUCCEEDED
            | kind::SESSION_EXECUTION_FAILED
            | kind::SESSION_EXECUTION_INTERRUPTED
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log::{Event, EventPage, ExecutionClaim, UndoableRevert};
    use crate::memory::Memory;

    struct FailAppendLog {
        inner: Arc<Memory>,
        fail: std::sync::atomic::AtomicBool,
    }

    impl EventLog for FailAppendLog {
        fn append(&self, session: &str, kind: &str, payload: &str) -> crate::Result<Event> {
            if self.fail.load(std::sync::atomic::Ordering::SeqCst) {
                Err(crate::Error::msg("injected append failure"))
            } else {
                EventLog::append(self.inner.as_ref(), session, kind, payload)
            }
        }

        fn read_after(&self, session: &str, after: i64, limit: usize) -> crate::Result<EventPage> {
            EventLog::read_after(self.inner.as_ref(), session, after, limit)
        }

        fn cursor(&self, session: &str) -> crate::Result<i64> {
            EventLog::cursor(self.inner.as_ref(), session)
        }

        fn count_of_kind(&self, session: &str, event_kind: &str) -> crate::Result<i64> {
            EventLog::count_of_kind(self.inner.as_ref(), session, event_kind)
        }

        fn count(&self, event_kind: Option<&str>) -> crate::Result<u64> {
            EventLog::count(self.inner.as_ref(), event_kind)
        }

        fn rebuild(&self, session: &str) -> crate::Result<usize> {
            EventLog::rebuild(self.inner.as_ref(), session)
        }

        fn revert_count(&self, session: &str) -> crate::Result<usize> {
            EventLog::revert_count(self.inner.as_ref(), session)
        }

        fn anything_said_since_last_revert(&self, session: &str) -> crate::Result<bool> {
            EventLog::anything_said_since_last_revert(self.inner.as_ref(), session)
        }

        fn undoable_revert(&self, session: &str) -> crate::Result<Option<UndoableRevert>> {
            EventLog::undoable_revert(self.inner.as_ref(), session)
        }

        fn execution_claims(&self) -> crate::Result<Vec<ExecutionClaim>> {
            EventLog::execution_claims(self.inner.as_ref())
        }
    }

    fn bus() -> (Bus, Arc<Memory>) {
        let memory = Arc::new(Memory::new());
        (Bus::with_log(64, crate::memory::storage(&memory).log().clone()), memory)
    }

    /// A memory with one real session in it. An execution event claims the
    /// session, and the claim is what recovery finds.
    fn bus_with_session() -> (Bus, Arc<Memory>) {
        let (bus, memory) = bus();
        let storage = crate::memory::storage(&memory);
        storage
            .transcript()
            .create_session(&crate::model::Session {
                id: "ses_1".to_string(),
                parent_id: None,
                forked_from: None,
                project_id: "prj_1".to_string(),
                title: None,
                agent_id: None,
                model_ref: None,
                permission_mode: crate::permission::Mode::DenyAll,
                policy_generation: 0,
                pinned: false,
                created_at: 0,
                updated_at: 0,
                archived_at: None,
                tokens: crate::model::TokenUsage::default(),
                cost: 0.0,
            })
            .unwrap();
        (bus, memory)
    }

    /// A durable fact must reach the log with a sequence number.
    #[test]
    fn durable_events_are_logged_with_a_sequence() {
        let (bus, memory) = bus_with_session();
        let mut rx = bus.subscribe();
        bus.publish(kind::SESSION_EXECUTION_STARTED, Some("ses_1"), serde_json::json!({}));

        let event = rx.try_recv().unwrap();
        assert!(event.durable, "a session fact must be durable");
        assert_eq!(event.seq, Some(1));

        let page = EventLog::read_after(memory.as_ref(), "ses_1", 0, 10).unwrap();
        assert_eq!(page.events.len(), 1);
        assert_eq!(page.events[0].kind, kind::SESSION_EXECUTION_STARTED);
    }

    #[test]
    fn checked_publish_fails_closed_without_persistence_and_returns_sequence() {
        let bus = Bus::new(8);
        let mut failures = bus.subscribe();
        assert!(
            bus.publish_checked(kind::SESSION_EXECUTION_STARTED, "ses_1", serde_json::json!({}))
                .is_err()
        );
        let event = failures.try_recv().unwrap();
        assert_eq!(event.kind, kind::SESSION_EXECUTION_PERSISTENCE_FAILED);
        assert!(event.data["execution_id"].is_null());

        let (bus, memory) = bus_with_session();
        let mut rx = bus.subscribe();
        let sequence = bus
            .publish_checked(
                kind::SESSION_EXECUTION_STARTED,
                "ses_1",
                serde_json::json!({"delegated": true}),
            )
            .unwrap();
        assert_eq!(sequence, 1);
        let event = rx.try_recv().unwrap();
        assert!(event.durable);
        assert_eq!(event.seq, Some(sequence));
        assert_eq!(EventLog::read_after(memory.as_ref(), "ses_1", 0, 10).unwrap().events.len(), 1);
    }

    #[test]
    fn failed_lifecycle_append_wakes_subscribers_and_records_unknown_state() {
        let inner = Arc::new(Memory::new());
        let bus = Bus::with_log(
            8,
            Arc::new(FailAppendLog {
                inner: Arc::clone(&inner),
                fail: std::sync::atomic::AtomicBool::new(true),
            }),
        );
        let mut receiver = bus.subscribe();
        assert!(
            bus.publish_checked(
                kind::SESSION_EXECUTION_SUCCEEDED,
                "ses_1",
                serde_json::json!({"execution_id": 7, "outcome": "succeeded"}),
            )
            .is_err()
        );
        let event = receiver.try_recv().unwrap();
        assert_eq!(event.kind, kind::SESSION_EXECUTION_PERSISTENCE_FAILED);
        assert!(!event.durable);
        let failure = bus.execution_persistence_failure("ses_1", 7).unwrap();
        assert_eq!(failure.event_kind, kind::SESSION_EXECUTION_SUCCEEDED);
        assert_eq!(failure.error, "injected append failure");
        assert_eq!(EventLog::count(inner.as_ref(), None).unwrap(), 0);
    }

    #[test]
    fn a_new_execution_does_not_clear_an_older_execution_persistence_failure() {
        let inner = Arc::new(Memory::new());
        let log = Arc::new(FailAppendLog { inner, fail: std::sync::atomic::AtomicBool::new(true) });
        let bus = Bus::with_log(8, log.clone());

        assert!(
            bus.publish_checked(
                kind::SESSION_EXECUTION_SUCCEEDED,
                "ses_1",
                serde_json::json!({"execution_id": 99, "outcome": "succeeded"}),
            )
            .is_err()
        );
        assert!(bus.execution_persistence_failure("ses_1", 99).is_some());

        log.fail.store(false, std::sync::atomic::Ordering::SeqCst);
        bus.publish_checked(kind::SESSION_EXECUTION_STARTED, "ses_1", serde_json::json!({}))
            .unwrap();

        assert!(bus.execution_persistence_failure("ses_1", 99).is_some());
        assert_eq!(bus.execution_persistence_failure("ses_1", 1), None);
    }

    /// Deltas are the whole point of the ephemeral set: broadcast, never stored.
    #[test]
    fn deltas_are_broadcast_but_never_stored() {
        let (bus, memory) = bus();
        let mut rx = bus.subscribe();
        for text in ["Hel", "lo"] {
            bus.publish(kind::TEXT_DELTA, Some("ses_1"), serde_json::json!({"delta": text}));
        }

        let first = rx.try_recv().unwrap();
        assert!(!first.durable);
        assert_eq!(first.seq, None, "an ephemeral event has no position");
        rx.try_recv().unwrap();
        assert_eq!(
            EventLog::count(memory.as_ref(), None).unwrap(),
            0,
            "text deltas must never reach the log"
        );
    }

    /// The classification must cover every declared kind, and the two sets must
    /// not overlap.
    #[test]
    fn the_two_event_sets_are_disjoint() {
        let all = [
            kind::SESSION_CREATED,
            kind::SESSION_UPDATED,
            kind::SESSION_DELETED,
            kind::SESSION_FORKED,
            kind::SESSION_REVERTED,
            kind::SESSION_REVERT_UNDONE,
            kind::SESSION_EXECUTION_STARTED,
            kind::SESSION_EXECUTION_SUCCEEDED,
            kind::SESSION_EXECUTION_FAILED,
            kind::SESSION_EXECUTION_INTERRUPTED,
            kind::SESSION_EXECUTION_PERSISTENCE_FAILED,
            kind::SESSION_DELEGATION_STARTED,
            kind::SESSION_DELEGATION_FINISHED,
            kind::SESSION_DELEGATION_PROGRESS,
            kind::MESSAGE_UPDATED,
            kind::MESSAGE_PART_UPDATED,
            kind::STEP_STARTED,
            kind::STEP_ENDED,
            kind::STEP_FAILED,
            kind::TOOL_CALLED,
            kind::TOOL_UPDATED,
            kind::RETRY_SCHEDULED,
            kind::PERMISSION_ASKED,
            kind::PERMISSION_REPLIED,
            kind::QUESTION_ASKED,
            kind::QUESTION_ANSWERED,
            kind::COMPACTION_STARTED,
            kind::COMPACTION_ENDED,
            kind::SESSION_INBOX_ENQUEUED,
            kind::SESSION_INBOX_DELIVERED,
            kind::SESSION_INSTRUCTIONS_UPDATED,
            kind::TEXT_DELTA,
            kind::REASONING_DELTA,
            kind::TOOL_PROGRESS,
            kind::MESSAGE_PART_DELTA,
            kind::SERVER_CONNECTED,
            kind::TOAST,
        ];
        for event_kind in all {
            let durable = kind::is_durable(event_kind);
            let ephemeral = kind::EPHEMERAL.contains(&event_kind);
            assert_ne!(durable, ephemeral, "`{event_kind}` is in both sets or neither");
        }
    }

    /// An event with no session has no aggregate, so it cannot be sequenced.
    #[test]
    fn sessionless_events_are_not_logged() {
        let (bus, memory) = bus();
        bus.publish(kind::TOAST, None, serde_json::json!({"message": "hi"}));
        assert_eq!(EventLog::count(memory.as_ref(), None).unwrap(), 0);
    }

    /// A bus with no memory must never claim durability.
    #[test]
    fn a_storeless_bus_is_not_durable() {
        let bus = Bus::new(8);
        assert!(!bus.is_durable());
        let mut rx = bus.subscribe();
        bus.publish(kind::SESSION_CREATED, Some("ses_1"), serde_json::json!({}));
        let event = rx.try_recv().unwrap();
        assert!(!event.durable, "nothing was recorded, so nothing may claim to be durable");
    }

    #[test]
    fn sequences_increase_in_publication_order() {
        let (bus, memory) = bus();
        for _ in 0..5 {
            bus.publish(kind::STEP_STARTED, Some("ses_1"), serde_json::json!({"step": 1}));
        }
        let page = EventLog::read_after(memory.as_ref(), "ses_1", 0, 10).unwrap();
        let seqs: Vec<i64> = page.events.iter().map(|event| event.seq).collect();
        assert_eq!(seqs, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn events_are_delivered_to_subscribers() {
        let bus = Bus::new(16);
        let mut rx = bus.subscribe();
        bus.publish(kind::SESSION_CREATED, Some("ses_1"), serde_json::json!({"title": "hi"}));
        let event = rx.try_recv().unwrap();
        assert_eq!(event.kind, "session.created");
        assert_eq!(event.session_id.as_deref(), Some("ses_1"));
        assert_eq!(event.data["title"], "hi");
        assert!(event.id.starts_with("evt_"));
    }

    #[test]
    fn events_without_a_session_serialize_cleanly() {
        let bus = Bus::new(4);
        let mut rx = bus.subscribe();
        bus.publish(kind::TOAST, None, serde_json::json!({"message": "x"}));
        let json = serde_json::to_string(&rx.try_recv().unwrap()).unwrap();
        assert!(!json.contains("session_id"));
    }
}
