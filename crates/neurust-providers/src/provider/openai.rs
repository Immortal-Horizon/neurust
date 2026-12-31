//! OpenAI Chat Completions dialect. Also used for every OpenAI-compatible
//! gateway (OpenRouter, Groq, DeepSeek, Mistral, Ollama, vLLM, LM Studio...).

use crate::provider::Result;
use crate::provider::{
    ChatRequest, FinishReason, ProviderStream, Role, SseEvent, StreamEvent, ToolChoice, Usage,
    WireContent, WireMessage, build_request, error_from_status, extract_error_message, sse_events,
};
use futures_util::stream::Stream;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::pin::Pin;
use std::task::{Context, Poll};

pub const BASE_URL: &str = "https://api.openai.com/v1";

pub struct Request {
    pub client: reqwest::Client,
    pub base_url: String,
    pub api_key: Option<String>,
    pub headers: HashMap<String, String>,
    pub timeout: std::time::Duration,
    /// Newer reasoning models require `max_completion_tokens` instead of `max_tokens`.
    pub max_completion_tokens: bool,
    /// Some gateways reject the stream usage option.
    pub stream_usage: bool,
}

impl Request {
    #[must_use]
    pub fn url(&self) -> String {
        format!("{}/chat/completions", self.base_url.trim_end_matches('/'))
    }

    #[must_use]
    pub fn body(&self, request: &ChatRequest) -> Value {
        let mut body = Map::new();
        body.insert("model".into(), json!(request.model));
        body.insert("stream".into(), json!(true));
        if self.stream_usage {
            body.insert("stream_options".into(), json!({"include_usage": true}));
        }

        let mut messages = Vec::new();
        for block in &request.system {
            messages.push(json!({"role": "system", "content": block.text}));
        }
        for message in &request.messages {
            messages.extend(message_payload(message));
        }
        body.insert("messages".into(), Value::Array(messages));

        if !request.tools.is_empty() {
            let tools: Vec<Value> = request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.schema,
                        }
                    })
                })
                .collect();
            body.insert("tools".into(), Value::Array(tools));
            body.insert("tool_choice".into(), tool_choice(&request.tool_choice));
        } else if request.tool_choice == ToolChoice::None {
            body.insert("tool_choice".into(), json!("none"));
        }

        let token_field =
            if self.max_completion_tokens { "max_completion_tokens" } else { "max_tokens" };
        body.insert(token_field.into(), json!(request.max_tokens));
        if let Some(temperature) = request.temperature {
            body.insert("temperature".into(), json!(temperature));
        }
        if let Some(top_p) = request.top_p {
            body.insert("top_p".into(), json!(top_p));
        }
        if let Some(reasoning) = &request.reasoning
            && let Some(effort) = reasoning_effort(reasoning)
        {
            body.insert("reasoning_effort".into(), json!(effort));
        }
        for (key, value) in &request.extra_body {
            body.insert(key.clone(), value.clone());
        }
        Value::Object(body)
    }

    /// Opens a streaming completion against the OpenAI Chat Completions API.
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
            builder = builder.header("authorization", format!("Bearer {key}"));
        }
        let response =
            builder.timeout(self.timeout).send().await.map_err(|error| {
                crate::provider::ProviderError::new("openai", error.to_string())
            })?;
        if !response.status().is_success() {
            let status = response.status();
            let retry_after = response.headers().get(reqwest::header::RETRY_AFTER).cloned();
            let body = super::error_body(response).await;
            return Err(error_from_status(status, retry_after.as_ref(), &body));
        }
        Ok(Translator::new(sse_events(response)).boxed())
    }
}

fn message_payload(message: &WireMessage) -> Vec<Value> {
    match message.role {
        Role::Assistant => {
            let text: String = message
                .content
                .iter()
                .filter_map(|content| match content {
                    WireContent::Text(text) => Some(text.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("");
            let calls: Vec<Value> = message
                .content
                .iter()
                .filter_map(|content| match content {
                    WireContent::ToolUse { id, name, input, .. } => Some(json!({
                        "id": id,
                        "type": "function",
                        "function": {"name": name, "arguments": input.to_string()},
                    })),
                    _ => None,
                })
                .collect();
            let mut payload = Map::new();
            payload.insert("role".into(), json!("assistant"));
            if !text.is_empty() || calls.is_empty() {
                payload.insert("content".into(), json!(text));
            } else {
                payload.insert("content".into(), Value::Null);
            }
            if !calls.is_empty() {
                payload.insert("tool_calls".into(), Value::Array(calls));
            }
            vec![Value::Object(payload)]
        }
        Role::User => {
            // Tool results become standalone `tool` messages.
            let results: Vec<Value> = message
                .content
                .iter()
                .filter_map(|content| match content {
                    WireContent::ToolResult { tool_use_id, content, is_error } => Some(json!({
                        "role": "tool",
                        "tool_call_id": tool_use_id,
                        "content": if *is_error { format!("Error: {content}") } else { content.clone() },
                    })),
                    _ => None,
                })
                .collect();
            let parts: Vec<Value> = message
                .content
                .iter()
                .filter_map(|content| match content {
                    WireContent::Text(text) => Some(json!({"type": "text", "text": text})),
                    WireContent::Image { media_type, data } => {
                        Some(json!({"type": "image_url", "image_url": {"url": format!("data:{media_type};base64,{data}")}}))
                    }
                    _ => None,
                })
                .collect();

            let mut payloads = results;
            if parts.len() == 1 {
                if let Some(text) = parts[0].get("text").and_then(Value::as_str) {
                    payloads.push(json!({"role": "user", "content": text}));
                }
            } else if !parts.is_empty() {
                payloads.push(json!({"role": "user", "content": parts}));
            }
            payloads
        }
    }
}

#[must_use]
pub fn tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Tool(name) => json!({"type": "function", "function": {"name": name}}),
    }
}

fn reasoning_effort(reasoning: &crate::provider::ReasoningOptions) -> Option<String> {
    use crate::provider::ReasoningOptions;
    match reasoning {
        ReasoningOptions::Effort(effort) => Some(effort.clone()),
        ReasoningOptions::Toggle(true) => Some("medium".to_string()),
        ReasoningOptions::BudgetTokens(budget) => Some(
            match *budget {
                0..=2048 => "low",
                2049..=16384 => "medium",
                _ => "high",
            }
            .to_string(),
        ),
        ReasoningOptions::Toggle(false) => None,
    }
}

#[must_use]
pub fn map_finish(reason: &str) -> FinishReason {
    match reason {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        "error" => FinishReason::Error,
        _ => FinishReason::Other,
    }
}

pub struct Translator<S> {
    inner: S,
    pending: Vec<Result<StreamEvent>>,
    usage: Option<Usage>,
    finish: Option<FinishReason>,
    started: bool,
    done: bool,
    failed: bool,
    tool_indices: std::collections::BTreeSet<usize>,
    tool_argument_indices: std::collections::BTreeSet<usize>,
    tool_ids: std::collections::BTreeMap<usize, String>,
    tool_names: std::collections::BTreeMap<usize, String>,
    started_tool_indices: std::collections::BTreeSet<usize>,
}

impl<S> Translator<S> {
    pub fn new(inner: S) -> Self {
        Translator {
            inner,
            pending: Vec::new(),
            usage: None,
            finish: None,
            started: false,
            done: false,
            failed: false,
            tool_indices: std::collections::BTreeSet::new(),
            tool_argument_indices: std::collections::BTreeSet::new(),
            tool_ids: std::collections::BTreeMap::new(),
            tool_names: std::collections::BTreeMap::new(),
            started_tool_indices: std::collections::BTreeSet::new(),
        }
    }

    fn translate(&mut self, event: Result<SseEvent>) {
        if self.failed {
            return;
        }
        let event = match event {
            Ok(event) => event,
            Err(err) => {
                self.pending.push(Err(err));
                return;
            }
        };
        if event.data.trim() == "[DONE]" {
            self.flush();
            return;
        }
        let Ok(value) = serde_json::from_str::<Value>(&event.data) else { return };

        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| extract_error_message(&event.data))
                .unwrap_or_else(|| "provider stream error".to_string());
            self.pending.push(Err(crate::provider::ProviderError::new("openai", message)));
            return;
        }

        if let Some(usage) = value.get("usage").and_then(openai_usage) {
            self.usage = Some(usage);
        }

        for choice in value.get("choices").and_then(Value::as_array).into_iter().flatten() {
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str)
                && !reason.is_empty()
            {
                self.finish = Some(map_finish(reason));
            }
            let Some(delta) = choice.get("delta") else { continue };
            if !self.started {
                self.started = true;
                self.pending.push(Ok(StreamEvent::StepStart));
            }
            if let Some(text) = delta.get("content").and_then(Value::as_str) {
                self.pending.push(Ok(StreamEvent::TextDelta(text.to_string())));
            }
            let reasoning = delta
                .get("reasoning_content")
                .or_else(|| delta.get("reasoning"))
                .and_then(Value::as_str);
            if let Some(reasoning) = reasoning {
                self.pending.push(Ok(StreamEvent::ReasoningDelta(reasoning.to_string())));
            }
            for call in delta.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                let index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let id = call.get("id").and_then(Value::as_str).unwrap_or_default();
                let function = call.get("function");
                let name = function
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                if !id.is_empty()
                    && self.tool_ids.get(&index).is_some_and(|existing| existing != id)
                {
                    self.failed = true;
                    self.pending.push(Err(crate::provider::ProviderError::new(
                        "openai",
                        "Chat Completions changed a tool call id for one stream index",
                    )));
                    return;
                }
                if !name.is_empty()
                    && self.tool_names.get(&index).is_some_and(|existing| existing != name)
                {
                    self.failed = true;
                    self.pending.push(Err(crate::provider::ProviderError::new(
                        "openai",
                        "Chat Completions changed a tool name for one stream index",
                    )));
                    return;
                }
                if !id.is_empty() {
                    self.tool_ids.insert(index, id.to_string());
                }
                if !name.is_empty() {
                    self.tool_names.insert(index, name.to_string());
                }
                if !self.started_tool_indices.contains(&index)
                    && self.tool_ids.contains_key(&index)
                    && self.tool_names.contains_key(&index)
                {
                    self.pending.push(Ok(StreamEvent::ToolCallStart {
                        index,
                        id: self.tool_ids.get(&index).cloned().unwrap_or_default(),
                        name: self.tool_names.get(&index).cloned().unwrap_or_default(),
                        metadata: None,
                    }));
                    self.started_tool_indices.insert(index);
                    self.tool_indices.insert(index);
                }
                if let Some(arguments) = function
                    .and_then(|function| function.get("arguments"))
                    .and_then(Value::as_str)
                    .filter(|arguments| !arguments.is_empty())
                {
                    self.pending.push(Ok(StreamEvent::ToolCallDelta {
                        index,
                        json: arguments.to_string(),
                    }));
                    self.tool_argument_indices.insert(index);
                }
            }
        }
        // OpenAI Chat Completions may send usage in a separate empty-choice
        // chunk after the finish reason. Finalize only on [DONE] or clean EOF.
    }

    fn flush(&mut self) {
        if self.done || self.failed {
            return;
        }
        self.done = true;
        if self.tool_ids.keys().any(|index| !self.tool_names.contains_key(index))
            || self.tool_names.keys().any(|index| !self.tool_ids.contains_key(index))
        {
            self.failed = true;
            self.pending.push(Err(crate::provider::ProviderError::new(
                "openai",
                "Chat Completions ended with an incomplete tool identity",
            )));
            return;
        }
        // OpenAI only signals tool-call completion implicitly, so close every
        // call that was started before reporting the finish.
        for index in self.tool_indices.iter() {
            if !self.tool_argument_indices.contains(index) {
                self.pending
                    .push(Ok(StreamEvent::ToolCallDelta { index: *index, json: "{}".to_string() }));
            }
            self.pending.push(Ok(StreamEvent::ToolCallEnd { index: *index }));
        }
        for (index, name) in &self.tool_names {
            if !self.started_tool_indices.contains(index) {
                let Some(id) = self.tool_ids.get(index) else { continue };
                self.pending.push(Ok(StreamEvent::ToolCallStart {
                    index: *index,
                    id: id.clone(),
                    name: name.clone(),
                    metadata: None,
                }));
                self.started_tool_indices.insert(*index);
                self.tool_indices.insert(*index);
                if !self.tool_argument_indices.contains(index) {
                    self.pending.push(Ok(StreamEvent::ToolCallDelta {
                        index: *index,
                        json: "{}".to_string(),
                    }));
                }
                self.pending.push(Ok(StreamEvent::ToolCallEnd { index: *index }));
            }
        }
        self.pending.push(Ok(StreamEvent::StepFinish { usage: self.usage, finish: self.finish }));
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
                Poll::Ready(None) => {
                    self.flush();
                    if self.pending.is_empty() {
                        return Poll::Ready(None);
                    }
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

pub fn openai_usage(value: &Value) -> Option<Usage> {
    Some(Usage {
        input: value.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
        output: value.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
        reasoning: value
            .get("completion_tokens_details")
            .and_then(|details| details.get("reasoning_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read: value
            .get("prompt_tokens_details")
            .and_then(|details| details.get("cached_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_write: 0,
        input_includes_cache: true,
    })
}

use futures_util::StreamExt;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provider::parse_fixture;

    fn events(fixture: &str) -> Vec<Result<StreamEvent>> {
        let translator =
            Translator::new(futures_util::stream::iter(parse_fixture(fixture).into_iter().map(Ok)));
        crate::provider::drain_translator(translator)
    }

    fn ok(event: Result<StreamEvent>) -> StreamEvent {
        event.expect("stream event")
    }

    #[test]
    fn translates_text_and_usage() {
        let fixture = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hel\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"lo\"}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":11,\"completion_tokens\":2,\"total_tokens\":13}}\n\n",
            "data: [DONE]\n\n",
        );
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        assert_eq!(events[0], StreamEvent::StepStart);
        assert_eq!(events[1], StreamEvent::TextDelta("Hel".into()));
        assert_eq!(events[2], StreamEvent::TextDelta("lo".into()));
        match events.last().unwrap() {
            StreamEvent::StepFinish { usage, finish } => {
                assert_eq!(usage.map(|u| u.input), Some(11));
                assert_eq!(usage.map(|u| u.output), Some(2));
                assert_eq!(*finish, Some(FinishReason::Stop));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn translates_streamed_tool_calls() {
        let fixture = concat!(
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"read\",\"arguments\":\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"path\\\"\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\":\\\"a.rs\\\"}\"}}]}}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n",
        );
        let events: Vec<StreamEvent> = events(fixture)
            .into_iter()
            .map(ok)
            .filter(|event| !matches!(event, StreamEvent::StepStart))
            .collect();
        assert_eq!(
            events[0],
            StreamEvent::ToolCallStart {
                index: 0,
                id: "call_1".into(),
                name: "read".into(),
                metadata: None,
            }
        );
        assert_eq!(events[1], StreamEvent::ToolCallDelta { index: 0, json: "{\"path\"".into() });
        assert_eq!(events[2], StreamEvent::ToolCallDelta { index: 0, json: ":\"a.rs\"}".into() });
        assert_eq!(events[3], StreamEvent::ToolCallEnd { index: 0 });
    }

    #[test]
    fn translates_reasoning_content() {
        let fixture = "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"weighing options\"}}]}\n\n";
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        assert_eq!(events[1], StreamEvent::ReasoningDelta("weighing options".into()));
    }

    #[test]
    fn surfaces_mid_stream_errors() {
        let fixture =
            "data: {\"error\":{\"message\":\"rate limited\",\"type\":\"rate_limit\"}}\n\n";
        let mut results = events(fixture);
        let error = results.remove(0);
        assert!(error.is_err());
    }

    #[test]
    fn tool_choice_maps_to_wire_values() {
        assert_eq!(tool_choice(&ToolChoice::Auto), json!("auto"));
        assert_eq!(tool_choice(&ToolChoice::None), json!("none"));
        assert_eq!(tool_choice(&ToolChoice::Required), json!("required"));
        assert_eq!(tool_choice(&ToolChoice::Tool("read".into()))["function"]["name"], "read");
    }

    #[test]
    fn user_tool_results_become_tool_messages() {
        let message = WireMessage {
            role: Role::User,
            cache_last: false,
            content: vec![WireContent::ToolResult {
                tool_use_id: "call_1".into(),
                content: "file contents".into(),
                is_error: false,
            }],
        };
        let payload = message_payload(&message);
        assert_eq!(payload[0]["role"], "tool");
        assert_eq!(payload[0]["tool_call_id"], "call_1");
        assert_eq!(payload[0]["content"], "file contents");
    }

    #[test]
    fn assistant_tool_use_becomes_tool_calls() {
        let message = WireMessage {
            role: Role::Assistant,
            cache_last: false,
            content: vec![
                WireContent::Text("checking".into()),
                WireContent::ToolUse {
                    id: "call_1".into(),
                    name: "read".into(),
                    input: serde_json::json!({"path": "a.rs"}),
                    metadata: None,
                },
            ],
        };
        let payload = message_payload(&message);
        assert_eq!(payload[0]["role"], "assistant");
        assert_eq!(payload[0]["content"], "checking");
        assert_eq!(payload[0]["tool_calls"][0]["id"], "call_1");
        assert_eq!(payload[0]["tool_calls"][0]["function"]["name"], "read");
    }

    #[test]
    fn finish_reasons_map() {
        assert_eq!(map_finish("stop"), FinishReason::Stop);
        assert_eq!(map_finish("tool_calls"), FinishReason::ToolCalls);
        assert_eq!(map_finish("weird"), FinishReason::Other);
    }
}
