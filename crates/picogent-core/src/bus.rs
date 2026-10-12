//! In-process event bus. Every observable state change in Picogent is
//! published here; the TUI, the JSON event stream and the HTTP API all read
//! from the same stream.

use crate::id;
use serde::Serialize;
use std::time::Instant;
use tokio::sync::broadcast;

pub mod kind {
    pub const SERVER_CONNECTED: &str = "server.connected";

    pub const SESSION_CREATED: &str = "session.created";
    pub const SESSION_UPDATED: &str = "session.updated";
    pub const SESSION_DELETED: &str = "session.deleted";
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

    pub const COMPACTION_STARTED: &str = "session.compaction.started";
    pub const COMPACTION_ENDED: &str = "session.compaction.ended";

    pub const SESSION_QUEUED: &str = "session.queued";
    pub const SESSION_INBOX_ENQUEUED: &str = "session.inbox.enqueued";
    pub const SESSION_INBOX_DELIVERED: &str = "session.inbox.delivered";
    pub const SESSION_INBOX_CANCELLED: &str = "session.inbox.cancelled";
    pub const SESSION_INBOX_DELIVERY_CHANGED: &str = "session.inbox.delivery.changed";
    pub const SESSION_INSTRUCTIONS_UPDATED: &str = "session.instructions.updated";

    pub const TOAST: &str = "tui.toast";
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
}

#[derive(Clone)]
pub struct Bus {
    tx: broadcast::Sender<Event>,
    started: Instant,
}

impl Bus {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(capacity);
        Bus { tx, started: Instant::now() }
    }

    pub fn publish(&self, kind: &str, session_id: Option<&str>, data: impl Serialize) {
        let event = Event {
            id: id::event(),
            created: crate::time::now_ms(),
            kind: kind.to_string(),
            session_id: session_id.map(str::to_string),
            data: serde_json::to_value(data).unwrap_or(serde_json::Value::Null),
        };
        // A lagging subscriber only loses UI smoothness, never correctness.
        let _ = self.tx.send(event);
    }

    pub fn subscribe(&self) -> broadcast::Receiver<Event> {
        self.tx.subscribe()
    }

    /// Milliseconds since process start, for latency instrumentation.
    pub fn uptime_ms(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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