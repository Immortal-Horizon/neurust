//! Streaming state for one assistant step.

use crate::bus::{Bus, kind};
use crate::model::{Part, PartKind, ToolStatus};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Parsed input after strict validation.
    pub input: Value,
    pub raw_input: String,
    /// Opaque provider continuation metadata. Providers that do not need it
    /// leave this unset; the core preserves it without interpreting it.
    pub metadata: Option<Value>,
}

#[derive(Clone, Debug)]
struct ToolCallState {
    call: ToolCall,
    completed: bool,
}

/// Accumulates text, reasoning and tool-call fragments as they stream.
///
/// Nothing here persists. Deltas go out as ephemeral events; the final state of
/// each part is published, and the bus projects it into the read model inside
/// the transaction that records it.
#[derive(Clone)]
pub struct StreamCollector {
    pub message_id: String,
    pub session_id: String,
    bus: Bus,
    text: String,
    text_part_id: Option<String>,
    /// Whether the text part has been announced for the current attempt.
    text_announced: bool,
    reasoning: String,
    reasoning_part_id: Option<String>,
    reasoning_announced: bool,
    ordinal: u32,
    tools: Vec<ToolCallState>,
    // Wire call IDs are local to a provider response, not durable primary keys.
    // Keep one storage ID per full call ID across retries and execution clones.
    tool_part_ids: Arc<Mutex<HashMap<String, String>>>,
    /// Maps a provider block index to the position of that tool in `tools`.
    /// The two differ whenever a step streams text alongside tool calls, which
    /// is the common case (Anthropic emits `tool_use` at index 1 after text at 0).
    positions: HashMap<usize, usize>,
    /// Deltas that arrived before their block was announced.
    buffered: HashMap<usize, String>,
    protocol_error: Option<String>,
    last_publish: std::time::Instant,
    completed_tools: Arc<Mutex<HashMap<String, crate::model::Part>>>,
}

impl StreamCollector {
    #[must_use]
    pub fn new(message_id: String, session_id: String, bus: Bus) -> Self {
        StreamCollector {
            message_id,
            session_id,
            bus,
            text: String::new(),
            text_part_id: None,
            text_announced: false,
            reasoning: String::new(),
            reasoning_part_id: None,
            reasoning_announced: false,
            ordinal: 0,
            tools: Vec::new(),
            tool_part_ids: Arc::new(Mutex::new(HashMap::new())),
            positions: HashMap::new(),
            buffered: HashMap::new(),
            protocol_error: None,
            last_publish: std::time::Instant::now(),
            completed_tools: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn text_delta(&mut self, text: &str) {
        let first_of_attempt = !self.text_announced;
        self.text.push_str(text);
        if self.text_part_id.is_none() {
            self.text_part_id = Some(crate::id::part());
        }
        if first_of_attempt {
            self.text_announced = true;
            let part = self.text_part();
            self.publish_part(&part);
        }
        self.throttled_publish(kind::TEXT_DELTA, json!({"messageID": self.message_id, "partID": self.text_part_id, "delta": text, "text": self.text}));
    }

    pub fn reasoning_delta(&mut self, text: &str) {
        let first_of_attempt = !self.reasoning_announced;
        self.reasoning.push_str(text);
        if self.reasoning_part_id.is_none() {
            self.reasoning_part_id = Some(crate::id::part());
        }
        if first_of_attempt {
            self.reasoning_announced = true;
            let part = self.reasoning_part();
            self.publish_part(&part);
        }
        self.throttled_publish(
            kind::REASONING_DELTA,
            json!({"messageID": self.message_id, "partID": self.reasoning_part_id, "delta": text, "text": self.reasoning}),
        );
    }

    pub fn tool_start(&mut self, index: usize, id: String, name: String) {
        self.tool_start_with_metadata(index, id, name, None);
    }

    pub fn tool_start_with_metadata(
        &mut self,
        index: usize,
        id: String,
        name: String,
        metadata: Option<Value>,
    ) {
        if id.trim().is_empty() || name.trim().is_empty() {
            self.violate("tool call identity is incomplete");
            return;
        }
        if let Some(existing) = self.positions.get(&index).copied() {
            let state = &self.tools[existing];
            if state.call.id != id || state.call.name != name || state.completed {
                self.violate("tool block was reassigned or re-announced after completion");
            }
            return;
        }
        if self.tools.iter().any(|tool| tool.call.id == id) {
            self.violate("provider call id was assigned to multiple blocks");
            return;
        }
        self.positions.insert(index, self.tools.len());
        self.tools.push(ToolCallState {
            call: ToolCall { id, name, input: Value::Null, raw_input: String::new(), metadata },
            completed: false,
        });
        self.drain_buffered(index);
        // Tool ordinals follow the order they were announced.
        let part = self.tool_part(
            &self.tools[self.tools.len() - 1].call,
            self.ordinal,
            ToolStatus::Pending,
            None,
            None,
            None,
        );
        self.ordinal += 1;
        self.publish_part(&part);
    }

    pub fn tool_delta(&mut self, index: usize, json: &str) {
        match self.positions.get(&index) {
            Some(&position) => {
                if self.tools[position].completed {
                    self.violate("tool arguments arrived after completion");
                } else {
                    self.tools[position].call.raw_input.push_str(json);
                }
            }
            // A delta before its `tool_use` block: buffer under the provider index
            // so it is picked up when the block opens.
            None => self.buffered.entry(index).or_default().push_str(json),
        }
    }

    /// Drains any deltas that arrived before their block was announced.
    fn drain_buffered(&mut self, index: usize) {
        if let Some(buffered) = self.buffered.remove(&index)
            && let Some(&position) = self.positions.get(&index)
        {
            self.tools[position].call.raw_input.push_str(&buffered);
        }
    }

    pub fn tool_end(&mut self, index: usize) {
        let Some(position) = self.positions.get(&index).copied() else {
            self.violate("tool completion referenced an unknown block");
            return;
        };
        if self.tools[position].completed {
            self.violate("tool block completed more than once");
        } else {
            self.tools[position].completed = true;
        }
    }

    fn violate(&mut self, message: &str) {
        if self.protocol_error.is_none() {
            self.protocol_error = Some(message.to_owned());
        }
    }

    /// Discards everything accumulated so far, for a fresh physical attempt.
    ///
    /// A retry re-streams the same logical step into the same parts. Without
    /// this the second attempt's text is appended to the first attempt's
    /// half-finished text, and the transcript records the model saying every
    /// word twice.
    ///
    /// Part ids deliberately survive for stable identity. The retry event
    /// clears the old rows; only parts announced again may be flushed.
    pub fn reset_attempt(&mut self) {
        self.text.clear();
        self.reasoning.clear();
        self.text_announced = false;
        self.reasoning_announced = false;
        self.tools.clear();
        self.positions.clear();
        self.buffered.clear();
        self.protocol_error = None;
        self.ordinal = 0;
        self.last_publish = std::time::Instant::now();
    }

    /// Tool calls in announcement order, with their inputs parsed.
    #[must_use]
    pub fn tool_calls(&self) -> Vec<ToolCall> {
        self.checked_tool_calls().unwrap_or_default()
    }

    /// Returns only complete, unambiguous tool calls. Invalid provider output
    /// is rejected before the runner schedules any tool future.
    pub fn checked_tool_calls(&self) -> crate::error::Result<Vec<ToolCall>> {
        if let Some(error) = &self.protocol_error {
            return Err(crate::error::Error::provider("stream", error.clone()));
        }
        if !self.buffered.is_empty() {
            return Err(crate::error::Error::provider(
                "stream",
                "tool arguments arrived without a corresponding tool block",
            ));
        }
        let mut calls = Vec::with_capacity(self.tools.len());
        for state in &self.tools {
            if !state.completed {
                return Err(crate::error::Error::provider(
                    "stream",
                    "provider ended before completing a tool call",
                ));
            }
            if state.call.raw_input.trim().is_empty() {
                return Err(crate::error::Error::provider(
                    "stream",
                    "tool call arguments were empty",
                ));
            }
            let input: Value = serde_json::from_str(&state.call.raw_input).map_err(|_| {
                crate::error::Error::provider("stream", "tool call arguments were malformed")
            })?;
            if !input.is_object() {
                return Err(crate::error::Error::provider(
                    "stream",
                    "tool call arguments must be a JSON object",
                ));
            }
            let mut call = state.call.clone();
            call.input = input;
            calls.push(call);
        }
        Ok(calls)
    }

    /// Writes the final text and reasoning parts.
    pub fn flush(&self) {
        if self.text_announced {
            let part = self.text_part();
            self.publish_part(&part);
        }
        if self.reasoning_announced {
            let part = self.reasoning_part();
            self.publish_part(&part);
        }
    }

    fn text_part(&self) -> Part {
        Part {
            id: self.text_part_id.clone().unwrap_or_else(crate::id::part),
            message_id: self.message_id.clone(),
            session_id: self.session_id.clone(),
            ordinal: 0,
            kind: PartKind::Text,
            text: Some(self.text.clone()),
            tool_call_id: None,
            tool_name: None,
            tool_input: None,
            tool_output: None,
            tool_error: None,
            tool_status: None,
            tool_metadata: None,
            created_at: crate::time::now_ms_i64(),
            completed_at: Some(crate::time::now_ms_i64()),
        }
    }

    fn reasoning_part(&self) -> Part {
        Part {
            id: self.reasoning_part_id.clone().unwrap_or_else(crate::id::part),
            message_id: self.message_id.clone(),
            session_id: self.session_id.clone(),
            ordinal: 1,
            kind: PartKind::Reasoning,
            text: Some(self.reasoning.clone()),
            tool_call_id: None,
            tool_name: None,
            tool_input: None,
            tool_output: None,
            tool_error: None,
            tool_status: None,
            tool_metadata: None,
            created_at: crate::time::now_ms_i64(),
            completed_at: None,
        }
    }

    #[must_use]
    pub fn tool_part(
        &self,
        call: &ToolCall,
        ordinal: u32,
        status: ToolStatus,
        output: Option<String>,
        error: Option<String>,
        metadata: Option<Value>,
    ) -> Part {
        let now = crate::time::now_ms_i64();
        let id = self
            .tool_part_ids
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .entry(call.id.clone())
            .or_insert_with(crate::id::part)
            .clone();
        Part {
            id,
            message_id: self.message_id.clone(),
            session_id: self.session_id.clone(),
            ordinal: 2 + ordinal,
            kind: PartKind::Tool,
            text: None,
            tool_call_id: Some(call.id.clone()),
            tool_name: Some(call.name.clone()),
            tool_input: if call.raw_input.is_empty() { None } else { Some(call.raw_input.clone()) },
            tool_output: output,
            tool_error: error,
            tool_status: Some(status),
            tool_metadata: metadata.or_else(|| call.metadata.clone()),
            created_at: now,
            completed_at: match status {
                ToolStatus::Pending | ToolStatus::Running => None,
                ToolStatus::Completed | ToolStatus::Error => Some(now),
            },
        }
    }

    fn throttled_publish(&mut self, event: &str, data: Value) {
        if self.last_publish.elapsed() < std::time::Duration::from_millis(40) {
            return;
        }
        self.last_publish = std::time::Instant::now();
        self.bus.publish(event, Some(&self.session_id), data);
    }

    /// Announces that a tool is running, before any output exists.
    pub fn tool_started(&self, call: &ToolCall, ordinal: u32) {
        self.bus.publish(
            kind::TOOL_CALLED,
            Some(&self.session_id),
            json!({
                "messageID": self.message_id,
                "id": call.id,
                "name": call.name,
                "input": call.input,
                "state": "running",
            }),
        );
        let part = self.tool_part(call, ordinal, ToolStatus::Running, None, None, None);
        self.publish_part(&part);
    }

    /// Publishes the final tool part. The bus projects it; nothing writes here.
    ///
    /// No `Result`: publishing to the bus cannot fail, and a signature that
    /// says it might teaches every caller to write a `?` for a branch that
    /// cannot be taken.
    pub fn finish_tool(
        &self,
        call: &ToolCall,
        ordinal: u32,
        status: ToolStatus,
        output: Option<String>,
        error: Option<String>,
        metadata: Option<Value>,
    ) {
        let part = self.tool_part(call, ordinal, status, output, error, metadata);
        self.completed_tools
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .insert(call.id.clone(), part.clone());
        self.publish_part(&part);
    }

    /// The final part for a completed call. Shared collector clones expose the
    /// result to host-side preflight callers without scraping the event stream.
    #[must_use]
    pub fn completed_tool(&self, call_id: &str) -> Option<Part> {
        self.completed_tools.lock().unwrap_or_else(|error| error.into_inner()).get(call_id).cloned()
    }

    /// Resolves provider-announced calls that never reached execution after a
    /// terminal stream failure. They remain visibly terminal and are never
    /// serialized as successful tool results.
    pub fn abandon_pending_tools(&self, reason: &str) {
        for (ordinal, state) in self.tools.iter().enumerate() {
            let part = self.tool_part(
                &state.call,
                ordinal as u32,
                ToolStatus::Error,
                None,
                Some(reason.to_owned()),
                Some(json!({"abandoned": true})),
            );
            self.publish_part(&part);
        }
    }

    fn publish_part(&self, part: &Part) {
        self.bus.publish(kind::MESSAGE_PART_UPDATED, Some(&self.session_id), part);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collector() -> StreamCollector {
        StreamCollector::new("msg_1".into(), "ses_1".into(), Bus::new(16))
    }

    /// A step that streams text at block 0 and a tool call at block 1 must still
    /// recover the tool's arguments. Providers index blocks, not tool calls.
    #[test]
    fn tool_arguments_survive_a_nonzero_block_index() {
        let mut c = collector();
        c.text_delta("thinking out loud");
        c.tool_start(1, "toolu_1".into(), "read".into());
        c.tool_delta(1, "{\"pa");
        c.tool_delta(1, "th\":\"a.rs\"}");
        c.tool_end(1);

        let calls = c.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].input["path"], serde_json::json!("a.rs"));
    }

    /// Several tool calls interleaved with text must each keep their own input.
    #[test]
    fn parallel_tool_calls_keep_separate_inputs() {
        let mut c = collector();
        c.tool_start(2, "toolu_1".into(), "read".into());
        c.tool_delta(2, "{\"path\":\"a.rs\"}");
        c.tool_end(2);
        c.tool_start(5, "toolu_2".into(), "write".into());
        c.tool_delta(5, "{\"path\":\"b.rs\"}");
        c.tool_end(5);

        let calls = c.tool_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "toolu_1");
        assert_eq!(calls[0].input["path"], serde_json::json!("a.rs"));
        assert_eq!(calls[1].id, "toolu_2");
        assert_eq!(calls[1].input["path"], serde_json::json!("b.rs"));
    }

    /// A delta that arrives before its `tool_use` block is not dropped.
    #[test]
    fn out_of_order_deltas_are_recovered() {
        let mut c = collector();
        c.tool_delta(3, "{\"pa");
        c.tool_start(3, "toolu_1".into(), "read".into());
        c.tool_delta(3, "th\":\"a.rs\"}");
        c.tool_end(3);

        let calls = c.tool_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].input["path"], serde_json::json!("a.rs"));
    }

    #[test]
    fn retry_reset_prevents_flush_from_recreating_abandoned_parts() {
        let mut c = collector();
        c.text_delta("abandoned");
        c.reasoning_delta("old thought");
        c.tool_start(0, "old".into(), "lookup".into());
        c.reset_attempt();
        let mut events = c.bus.subscribe();
        c.flush();
        assert!(c.tool_calls().is_empty());
        assert!(matches!(
            events.try_recv(),
            Err(tokio::sync::broadcast::error::TryRecvError::Empty)
        ));
    }

    #[test]
    fn tool_part_identity_survives_retry_without_stripping_provider_prefixes() {
        let mut c = collector();
        c.tool_start(0, "gemini_0".into(), "read".into());
        let first = c.tool_part(&c.tools[0].call, 0, ToolStatus::Pending, None, None, None);
        c.reset_attempt();
        c.tool_start(0, "gemini_0".into(), "read".into());
        c.tool_start(1, "call_0".into(), "read".into());
        let retry = c.tool_part(&c.tools[0].call, 0, ToolStatus::Running, None, None, None);
        let other = c.tool_part(&c.tools[1].call, 1, ToolStatus::Running, None, None, None);
        assert_eq!(first.id, retry.id);
        assert_ne!(first.id, other.id);
    }

    /// Malformed argument JSON is rejected before execution.
    #[test]
    fn malformed_arguments_are_rejected() {
        let mut c = collector();
        c.tool_start(0, "toolu_1".into(), "read".into());
        c.tool_delta(0, "{\"path\": ");
        c.tool_end(0);
        assert!(c.checked_tool_calls().is_err());
    }

    #[test]
    fn explicit_empty_object_is_valid_zero_argument_input() {
        let mut c = collector();
        c.tool_start(0, "toolu_1".into(), "ping".into());
        c.tool_delta(0, "{}");
        c.tool_end(0);
        let calls = c.checked_tool_calls().unwrap();
        assert_eq!(calls[0].input, serde_json::json!({}));
    }

    #[test]
    fn incomplete_and_conflicting_calls_are_rejected() {
        let mut c = collector();
        c.tool_start(0, "call_1".into(), "read".into());
        c.tool_delta(0, "{}");
        assert!(c.checked_tool_calls().is_err());

        c.tool_end(0);
        c.tool_start(0, "call_2".into(), "write".into());
        assert!(c.checked_tool_calls().is_err());
    }

    #[test]
    fn duplicate_call_id_at_another_index_is_rejected() {
        let mut c = collector();
        c.tool_start(0, "call_1".into(), "read".into());
        c.tool_start(1, "call_1".into(), "read".into());
        assert!(c.checked_tool_calls().is_err());
    }

    #[test]
    fn pending_and_running_parts_have_no_completion_timestamp() {
        let mut c = collector();
        c.tool_start(0, "call_1".into(), "read".into());
        let pending = c.tool_part(&c.tools[0].call, 0, ToolStatus::Pending, None, None, None);
        let running = c.tool_part(&c.tools[0].call, 0, ToolStatus::Running, None, None, None);
        assert!(pending.completed_at.is_none());
        assert!(running.completed_at.is_none());
    }
}
