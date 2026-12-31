//! Anthropic Messages API dialect.

use crate::provider::Result;
use crate::provider::{
    ChatRequest, FinishReason, ProviderStream, SseEvent, StreamEvent, ToolChoice, Usage,
    WireContent, build_request, error_from_status, sse_events,
};
use futures_util::StreamExt;
use futures_util::stream::Stream;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::pin::Pin;
use std::task::{Context, Poll};

pub const BASE_URL: &str = "https://api.anthropic.com/v1";
pub const VERSION: &str = "2023-06-01";

pub struct Request {
    pub client: reqwest::Client,
    pub base_url: String,
    pub api_key: Option<String>,
    pub headers: HashMap<String, String>,
    pub timeout: std::time::Duration,
}

impl Request {
    #[must_use]
    pub fn url(&self) -> String {
        format!("{}/messages", self.base_url.trim_end_matches('/'))
    }

    #[must_use]
    pub fn body(&self, request: &ChatRequest) -> Value {
        let mut body = Map::new();
        body.insert("model".into(), json!(request.model));
        body.insert("max_tokens".into(), json!(request.max_tokens));
        body.insert("stream".into(), json!(true));

        if !request.system.is_empty() {
            let system: Vec<Value> = request
                .system
                .iter()
                .map(|block| {
                    let mut entry = Map::new();
                    entry.insert("type".into(), json!("text"));
                    entry.insert("text".into(), json!(block.text));
                    if block.cache {
                        entry.insert("cache_control".into(), json!({"type": "ephemeral"}));
                    }
                    Value::Object(entry)
                })
                .collect();
            body.insert("system".into(), Value::Array(system));
        }

        let mut messages = Vec::new();
        for message in &request.messages {
            let mut content: Vec<Value> =
                message.content.iter().filter_map(content_block).collect();
            if content.is_empty() {
                continue;
            }
            // On the *last emitted* block, not the last of `message.content`:
            // `content_block` filters, so the two are not always the same block.
            if message.cache_last
                && let Some(last) = content.last_mut().and_then(Value::as_object_mut)
            {
                last.insert("cache_control".into(), json!({"type": "ephemeral"}));
            }
            messages.push(json!({
                "role": match message.role {
                    crate::provider::Role::User => "user",
                    crate::provider::Role::Assistant => "assistant",
                },
                "content": content,
            }));
        }
        body.insert("messages".into(), Value::Array(messages));

        if !request.tools.is_empty() {
            let tools: Vec<Value> = request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": tool.schema,
                    })
                })
                .collect();
            body.insert("tools".into(), Value::Array(tools));
            body.insert("tool_choice".into(), tool_choice(&request.tool_choice));
        }

        if let Some(temperature) = request.temperature {
            body.insert("temperature".into(), json!(temperature));
        }
        if let Some(top_p) = request.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if let Some(reasoning) = &request.reasoning {
            let block = reasoning_block(reasoning);
            if !block.is_null() {
                body.insert("thinking".into(), block);
            }
        }
        for (key, value) in &request.extra_body {
            body.insert(key.clone(), value.clone());
        }
        Value::Object(body)
    }

    /// Opens a streaming completion against the Anthropic Messages API.
    ///
    /// # Errors
    ///
    /// Returns a provider error if the request could not be made or the response was not usable.
    pub async fn stream(&self, request: &ChatRequest) -> Result<ProviderStream> {
        let credentials = crate::provider::ProviderCredentials {
            api_key: self.api_key.clone(),
            headers: self.headers.clone(),
            ..Default::default()
        };
        self.stream_with_credentials(request, &credentials).await
    }

    /// Opens a stream using credentials resolved for this request.
    pub async fn stream_with_credentials(
        &self,
        request: &ChatRequest,
        credentials: &crate::provider::ProviderCredentials,
    ) -> Result<ProviderStream> {
        let url = self.url();
        let mut builder = build_request(
            &self.client,
            &url,
            &credentials.headers,
            &self.body(request),
            request.session_id.as_deref(),
        )?;
        if let Some(key) = &credentials.api_key {
            builder = builder.header("x-api-key", key);
        }
        let response = builder
            .header("anthropic-version", VERSION)
            .timeout(self.timeout)
            .send()
            .await
            .map_err(|error| crate::provider::ProviderError::new("anthropic", error.to_string()))?;
        if !response.status().is_success() {
            let status = response.status();
            let retry_after = response.headers().get(reqwest::header::RETRY_AFTER).cloned();
            let body = super::error_body(response).await;
            return Err(error_from_status(status, retry_after.as_ref(), &body));
        }
        Ok(Translator::new(sse_events(response)).boxed())
    }
}

#[must_use]
pub fn content_block(content: &WireContent) -> Option<Value> {
    match content {
        WireContent::Text(text) => Some(json!({"type": "text", "text": text})),
        WireContent::Image { media_type, data } => Some(json!({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        })),
        WireContent::ToolUse { id, name, input, .. } => Some(json!({
            "type": "tool_use",
            "id": id,
            "name": name,
            "input": input,
        })),
        WireContent::ToolResult { tool_use_id, content, is_error } => Some(json!({
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": content,
            "is_error": is_error,
        })),
    }
}

#[must_use]
pub fn tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!({"type": "auto"}),
        ToolChoice::None => json!({"type": "none"}),
        ToolChoice::Required => json!({"type": "any"}),
        ToolChoice::Tool(name) => json!({"type": "tool", "name": name}),
    }
}

fn reasoning_block(reasoning: &crate::provider::ReasoningOptions) -> Value {
    use crate::provider::ReasoningOptions;
    match reasoning {
        ReasoningOptions::BudgetTokens(budget) => {
            json!({"type": "enabled", "budget_tokens": (*budget).max(1024)})
        }
        ReasoningOptions::Effort(effort) => {
            let budget = match effort.as_str() {
                "low" => 2048,
                "high" | "max" => 24576,
                _ => 8192,
            };
            json!({"type": "enabled", "budget_tokens": budget})
        }
        ReasoningOptions::Toggle(false) => Value::Null,
        ReasoningOptions::Toggle(true) => json!({"type": "enabled", "budget_tokens": 8192}),
    }
}

#[must_use]
pub fn map_finish(reason: &str) -> FinishReason {
    match reason {
        "end_turn" | "stop_sequence" | "pause_turn" | "refusal" => FinishReason::Stop,
        "max_tokens" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        _ => FinishReason::Other,
    }
}

pub fn usage_from(value: Option<&Value>) -> Option<Usage> {
    let value = value?;
    Some(Usage {
        input: value.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
        output: value.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
        cache_read: value.get("cache_read_input_tokens").and_then(Value::as_u64).unwrap_or(0),
        cache_write: value.get("cache_creation_input_tokens").and_then(Value::as_u64).unwrap_or(0),
        reasoning: 0,
        input_includes_cache: false,
    })
}

/// Translates Anthropic SSE frames into normalized stream events.
///
/// Anthropic streams content blocks; tool calls occupy whole blocks, so the
/// block index doubles as the tool call index.
pub struct Translator<S> {
    inner: S,
    pending: Vec<Result<StreamEvent>>,
    usage: Usage,
    open_tools: Vec<usize>,
    initial_inputs: HashMap<usize, Value>,
    streamed_inputs: std::collections::HashSet<usize>,
}

impl<S> Translator<S> {
    pub fn new(inner: S) -> Self {
        Translator {
            inner,
            pending: Vec::new(),
            usage: Usage::default(),
            open_tools: Vec::new(),
            initial_inputs: HashMap::new(),
            streamed_inputs: std::collections::HashSet::new(),
        }
    }

    fn translate(&mut self, event: Result<SseEvent>) {
        let event = match event {
            Ok(event) => event,
            Err(err) => {
                self.pending.push(Err(err));
                return;
            }
        };
        let Ok(value) = serde_json::from_str::<Value>(&event.data) else { return };
        let kind = value.get("type").and_then(Value::as_str).unwrap_or("");

        match kind {
            "message_start" => {
                if let Some(usage) = usage_from(value.pointer("/message/usage")) {
                    self.usage = usage;
                }
            }
            "content_block_start" => {
                if value.pointer("/content_block/type").and_then(Value::as_str) == Some("tool_use")
                {
                    let Some(block) = value.pointer("/content_block") else { return };
                    let Some(id) = block.get("id").and_then(Value::as_str) else { return };
                    let Some(name) = block.get("name").and_then(Value::as_str) else { return };
                    let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    self.open_tools.push(index);
                    if let Some(input) = block.get("input") {
                        self.initial_inputs.insert(index, input.clone());
                    }
                    self.pending.push(Ok(StreamEvent::ToolCallStart {
                        index,
                        id: id.to_string(),
                        name: name.to_string(),
                        metadata: None,
                    }));
                }
            }
            "content_block_delta" => {
                let Some(delta) = value.pointer("/delta") else { return };
                match delta.get("type").and_then(Value::as_str).unwrap_or("") {
                    "text_delta" => {
                        if let Some(text) = delta.get("text").and_then(Value::as_str) {
                            self.pending.push(Ok(StreamEvent::TextDelta(text.to_string())));
                        }
                    }
                    "thinking_delta" | "reasoning_delta" => {
                        if let Some(text) = delta
                            .get("thinking")
                            .or_else(|| delta.get("reasoning"))
                            .and_then(Value::as_str)
                        {
                            self.pending.push(Ok(StreamEvent::ReasoningDelta(text.to_string())));
                        }
                    }
                    "input_json_delta" => {
                        if let Some(json) = delta.get("partial_json").and_then(Value::as_str) {
                            let index =
                                value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                            if let Some(initial) = self.initial_inputs.get(&index)
                                && !initial.as_object().is_some_and(|object| object.is_empty())
                            {
                                self.pending.push(Err(crate::provider::ProviderError::new(
                                    "anthropic",
                                    "tool input contained both initial and streamed arguments",
                                )));
                                return;
                            }
                            self.streamed_inputs.insert(index);
                            self.pending.push(Ok(StreamEvent::ToolCallDelta {
                                index,
                                json: json.to_string(),
                            }));
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                if let Some(index) = value.get("index").and_then(Value::as_u64).map(|v| v as usize)
                    && self.open_tools.contains(&index)
                {
                    self.open_tools.retain(|open| *open != index);
                    if !self.streamed_inputs.contains(&index)
                        && let Some(input) = self.initial_inputs.remove(&index)
                    {
                        if !input.is_object() {
                            self.pending.push(Err(crate::provider::ProviderError::new(
                                "anthropic",
                                "initial tool input must be a JSON object",
                            )));
                            return;
                        }
                        self.pending.push(Ok(StreamEvent::ToolCallDelta {
                            index,
                            json: input.to_string(),
                        }));
                    }
                    self.pending.push(Ok(StreamEvent::ToolCallEnd { index }));
                }
            }
            "message_delta" => {
                let finish =
                    value.pointer("/delta/stop_reason").and_then(Value::as_str).map(map_finish);
                let mut usage = self.usage;
                if let Some(delta_usage) = usage_from(value.pointer("/usage")) {
                    usage.output = delta_usage.output.max(usage.output);
                    usage.cache_read = delta_usage.cache_read.max(usage.cache_read);
                    usage.cache_write = delta_usage.cache_write.max(usage.cache_write);
                }
                self.pending.push(Ok(StreamEvent::StepFinish {
                    usage: if usage.total() > 0 || usage.output > 0 { Some(usage) } else { None },
                    finish,
                }));
            }
            "error" => {
                let message = value
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("anthropic stream error")
                    .to_string();
                self.pending.push(Err(crate::provider::ProviderError::new("anthropic", message)));
            }
            _ => {}
        }
    }
}

impl<S> Stream for Translator<S>
where
    S: Stream<Item = Result<SseEvent>> + Unpin + Send,
{
    type Item = Result<StreamEvent>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if !self.pending.is_empty() {
                return Poll::Ready(Some(self.pending.remove(0)));
            }
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Ready(Some(event)) => self.translate(event),
                Poll::Ready(None) => return Poll::Ready(None),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::{WireMessage, parse_fixture};

    fn events(fixture: &str) -> Vec<Result<StreamEvent>> {
        let translator =
            Translator::new(futures_util::stream::iter(parse_fixture(fixture).into_iter().map(Ok)));
        crate::provider::drain_translator(translator)
    }

    fn ok(event: Result<StreamEvent>) -> StreamEvent {
        event.expect("stream event")
    }

    #[test]
    fn translates_text_deltas() {
        let fixture = concat!(
            "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":12,\"output_tokens\":1}}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":9}}\n\n",
            "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
        );
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        assert_eq!(events[0], StreamEvent::TextDelta("Hel".into()));
        assert_eq!(events[1], StreamEvent::TextDelta("lo".into()));
        match events.last().unwrap() {
            StreamEvent::StepFinish { usage, finish } => {
                assert_eq!(usage.map(|u| u.input), Some(12));
                assert_eq!(usage.map(|u| u.output), Some(9));
                assert_eq!(*finish, Some(FinishReason::Stop));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn translates_tool_calls() {
        let fixture = concat!(
            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"read\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"pa\"}}\n\n",
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"th\\\":\\\"a.rs\\\"}\"}}\n\n",
            "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
            "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"}}\n\n",
        );
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        assert_eq!(
            events[0],
            StreamEvent::ToolCallStart {
                index: 1,
                id: "toolu_1".into(),
                name: "read".into(),
                metadata: None,
            }
        );
        assert_eq!(events[1], StreamEvent::ToolCallDelta { index: 1, json: "{\"pa".into() });
        assert_eq!(
            events[2],
            StreamEvent::ToolCallDelta { index: 1, json: "th\":\"a.rs\"}".into() }
        );
        assert_eq!(events[3], StreamEvent::ToolCallEnd { index: 1 });
        match events.last().unwrap() {
            StreamEvent::StepFinish { finish, .. } => {
                assert_eq!(*finish, Some(FinishReason::ToolCalls))
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn translates_thinking_deltas() {
        let fixture = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"hmm\"}}\n\n";
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        assert_eq!(events[0], StreamEvent::ReasoningDelta("hmm".into()));
    }

    #[test]
    fn surfaces_stream_errors() {
        let fixture =
            "event: error\ndata: {\"type\":\"error\",\"error\":{\"message\":\"overloaded\"}}\n\n";
        let mut results = events(fixture);
        let error = results.remove(0);
        assert!(error.is_err());
        assert!(error.unwrap_err().to_string().contains("overloaded"));
    }

    #[test]
    fn body_serializes_system_tools_and_messages() {
        let request = ChatRequest {
            model: "claude-sonnet-4-6".into(),
            system: vec![crate::provider::SystemBlock { text: "be nice".into(), cache: true }],
            messages: vec![WireMessage {
                role: crate::provider::Role::User,
                cache_last: false,
                content: vec![WireContent::Text("hi".into())],
            }],
            tools: vec![crate::provider::ToolDefinition {
                name: "read".into(),
                description: "read a file".into(),
                schema: serde_json::json!({"type": "object"}),
            }],
            tool_choice: ToolChoice::Auto,
            max_tokens: 4096,
            ..Default::default()
        };
        let http = Request {
            client: reqwest::Client::new(),
            base_url: BASE_URL.into(),
            api_key: Some("key".into()),
            headers: Default::default(),
            timeout: std::time::Duration::from_secs(10),
        };
        let body = http.body(&request);
        assert_eq!(body["model"], "claude-sonnet-4-6");
        assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["tools"][0]["name"], "read");
        assert_eq!(body["tool_choice"]["type"], "auto");
        assert_eq!(body["max_tokens"], 4096);
    }

    fn request_with(
        system: Vec<crate::provider::SystemBlock>,
        messages: Vec<WireMessage>,
    ) -> ChatRequest {
        ChatRequest {
            model: "claude-sonnet-4-6".into(),
            system,
            messages,
            max_tokens: 4096,
            ..Default::default()
        }
    }

    fn http() -> Request {
        Request {
            client: reqwest::Client::new(),
            base_url: BASE_URL.into(),
            api_key: Some("key".into()),
            headers: Default::default(),
            timeout: std::time::Duration::from_secs(10),
        }
    }

    /// The marker is the whole mechanism. Without it a cached prefix is paid for
    /// at full input price on every request.
    #[test]
    fn a_marked_message_carries_cache_control() {
        let request = request_with(
            vec![crate::provider::SystemBlock { text: "stable".into(), cache: false }],
            vec![WireMessage {
                role: crate::provider::Role::User,
                content: vec![WireContent::Text("the tail".into())],
                cache_last: true,
            }],
        );
        let body = http().body(&request);
        assert_eq!(
            body["messages"][0]["content"][0]["cache_control"]["type"], "ephemeral",
            "the marker did not reach the wire: {body}"
        );
    }

    /// An unmarked message must carry nothing. A marker on every message caches
    /// the whole conversation as one prefix, which is useless and, once the
    /// conversation stops matching, pure cost.
    #[test]
    fn an_unmarked_message_carries_nothing() {
        let request = request_with(
            vec![crate::provider::SystemBlock { text: "stable".into(), cache: false }],
            vec![WireMessage {
                role: crate::provider::Role::User,
                content: vec![WireContent::Text("ordinary".into())],
                cache_last: false,
            }],
        );
        let body = http().body(&request);
        assert!(
            body["messages"][0]["content"][0].get("cache_control").is_none(),
            "an unmarked block was cached: {body}"
        );
    }

    /// The marker goes on the *last emitted* block, not the last of the source
    /// vector, `content_block` filters, so for a message whose tail is a tool
    /// use they can differ, and marking the wrong one caches a prefix that ends
    /// mid-turn.
    #[test]
    fn the_marker_lands_on_the_last_block_that_is_actually_sent() {
        let request = request_with(
            vec![crate::provider::SystemBlock { text: "stable".into(), cache: false }],
            vec![WireMessage {
                role: crate::provider::Role::Assistant,
                content: vec![
                    WireContent::Text("thinking".into()),
                    WireContent::ToolUse {
                        id: "call_1".into(),
                        name: "read".into(),
                        input: serde_json::json!({}),
                        metadata: None,
                    },
                ],
                cache_last: true,
            }],
        );
        let body = http().body(&request);
        let blocks = body["messages"][0]["content"].as_array().expect("two blocks");
        assert_eq!(blocks.len(), 2);
        assert!(
            blocks[0].get("cache_control").is_none(),
            "the marker moved to the first block: {body}"
        );
        assert_eq!(blocks[1]["cache_control"]["type"], "ephemeral", "{body}");
    }

    /// Two system blocks: one marked, one not. This is the shape the stable /
    /// volatile split produces, and it is only worth anything if the marker lands
    /// on the first and leaves the second alone.
    #[test]
    fn a_split_system_prompt_marks_only_the_stable_half() {
        let request = request_with(
            vec![
                crate::provider::SystemBlock { text: "stable".into(), cache: true },
                crate::provider::SystemBlock {
                    text: "on branch main, 1 changed file".into(),
                    cache: false,
                },
            ],
            vec![WireMessage::user("hello")],
        );
        let body = http().body(&request);
        assert_eq!(body["system"].as_array().expect("two blocks").len(), 2);
        assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
        assert!(
            body["system"][1].get("cache_control").is_none(),
            "the volatile half was cached, so a branch change would invalidate the prefix: {body}"
        );
    }
}
