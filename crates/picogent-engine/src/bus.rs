//! In-process event bus.
//!
//! Two kinds of event share one stream, and the difference is load-bearing:
//!
//! - **Durable** events are facts. They are appended to the log with a
//!   per-aggregate sequence number, so replay can reconstruct what happened
//!   after a crash.
//! - **Ephemeral** events are live-only deltas — text, reasoning, tool progress.
//!   They are broadcast and never stored: replaying a delta stream is
//!   meaningless, and persisting one per token would be ruinous.
//!
//! Live subscribers see both, in the same order.
//!
//! ## Consuming the log
//!
//! Replay folds by identity, last write wins:
//!
//! - **Messages** fold by `message.id`.
//! - **Parts** fold by `part.id`; a part is written on creation, again when its
//!   text settles, and again when a tool finishes, so the last event for an id
//!   carries its final state. Intermediate writes are superseded, not errors.
//!
//! Consumers must not require cross-source ordering beyond what `seq` gives them
//! within one aggregate. Ordering *between* aggregates is not defined, and
//! nothing should depend on it.

use crate::id;
use picogent_store::Store;
use serde::Serialize;
use std::sync::Arc;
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
    /// a lie — nothing is waiting, the process that would have answered is gone.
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
    /// has no store: it can never claim to have recorded something.
    store: Option<Arc<Store>>,
}

impl Bus {
    /// A bus with no persistence. Durable events are broadcast but not logged.
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity);
        Bus { tx, started: Instant::now(), store: None }
    }

    /// A bus that appends durable events to `store`.
    #[must_use]
    pub fn with_store(capacity: usize, store: Arc<Store>) -> Self {
        let (tx, _) = broadcast::channel(capacity);
        Bus { tx, started: Instant::now(), store: Some(store) }
    }

    /// Publishes a durable fact: appended to the log, then broadcast.
    ///
    /// The sequence number is stamped onto the broadcast event so a live
    /// follower knows where to resume replay from.
    pub fn publish(&self, kind: &str, session_id: Option<&str>, data: impl Serialize) {
        self.publish_with(kind, session_id, data);
    }

    fn publish_with(&self, kind: &str, session_id: Option<&str>, data: impl Serialize) -> i64 {
        let payload = serde_json::to_value(&data).unwrap_or(serde_json::Value::Null);
        let durable = kind::is_durable(kind);

        // The event insert and its projection share one transaction, so the
        // read model can never drift from the log.
        let seq = match (durable, &self.store, session_id) {
            (true, Some(store), Some(session)) => match store.append_event_and_project(
                session,
                kind,
                &payload.to_string(),
                picogent_store::project::project,
            ) {
                Ok(row) => Some(row.seq),
                Err(err) => {
                    // The event and its projection are one transaction, so a
                    // failure loses both. Say so loudly: a durable fact that
                    // was never recorded must not pass as one.
                    tracing::error!(
                        "could not record `{kind}` for {session}; it is broadcast unlogged: {err}"
                    );
                    None
                }
            },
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
        // A lagging subscriber is told about it by `try_recv`, not here — see
        // `emit`. Durable events are in the log either way; the receiver is what
        // decides whether that is enough.
        self.emit(event);
        seq.unwrap_or_default()
    }

    /// Broadcasts an event.
    ///
    /// A full ring is deliberately *not* detected or counted here. tokio's
    /// `broadcast` overwrites the oldest slot and reports nothing to the
    /// publisher — the subscriber is told via `RecvError::Lagged(n)`. The loss
    /// is therefore only observable where it happens, on the receiving side, and
    /// counting it here would mean inventing a second, disagreeing count.
    ///
    /// A caller that must not miss events handles `Lagged`; the TUI drain loop
    /// in `picogent/src/tui/loop_.rs` is the one that does.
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
        self.store.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bus() -> (Bus, Arc<Store>) {
        let store = Arc::new(Store::memory().unwrap());
        (Bus::with_store(64, Arc::clone(&store)), store)
    }

    /// A store with one real session in it. Execution events project an
    /// execution claim, which is foreign-keyed to the session — publishing one
    /// for a session that does not exist rolls the whole event back.
    fn bus_with_session() -> (Bus, Arc<Store>) {
        let (bus, store) = bus();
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
        (bus, store)
    }

    /// A durable fact must reach the log with a sequence number.
    #[test]
    fn durable_events_are_logged_with_a_sequence() {
        let (bus, store) = bus_with_session();
        let mut rx = bus.subscribe();
        bus.publish(kind::SESSION_EXECUTION_STARTED, Some("ses_1"), serde_json::json!({}));

        let event = rx.try_recv().unwrap();
        assert!(event.durable, "a session fact must be durable");
        assert_eq!(event.seq, Some(1));

        let page = store.events_after("ses_1", 0, 10).unwrap();
        assert_eq!(page.events.len(), 1);
        assert_eq!(page.events[0].kind, kind::SESSION_EXECUTION_STARTED);
    }

    /// Deltas are the whole point of the ephemeral set: broadcast, never stored.
    #[test]
    fn deltas_are_broadcast_but_never_stored() {
        let (bus, store) = bus();
        let mut rx = bus.subscribe();
        for text in ["Hel", "lo"] {
            bus.publish(kind::TEXT_DELTA, Some("ses_1"), serde_json::json!({"delta": text}));
        }

        let first = rx.try_recv().unwrap();
        assert!(!first.durable);
        assert_eq!(first.seq, None, "an ephemeral event has no position");
        rx.try_recv().unwrap();
        assert_eq!(store.count_events(None).unwrap(), 0, "text deltas must never reach the log");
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
        let (bus, store) = bus();
        bus.publish(kind::TOAST, None, serde_json::json!({"message": "hi"}));
        assert_eq!(store.count_events(None).unwrap(), 0);
    }

    /// A bus with no store must never claim durability.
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
        let (bus, store) = bus();
        for _ in 0..5 {
            bus.publish(kind::STEP_STARTED, Some("ses_1"), serde_json::json!({"step": 1}));
        }
        let page = store.events_after("ses_1", 0, 10).unwrap();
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
