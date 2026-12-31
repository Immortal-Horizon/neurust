//! Google Gemini dialect (`generateContent` / `streamGenerateContent`).

use crate::provider::Result;
use crate::provider::{
    ChatRequest, FinishReason, ProviderStream, SseEvent, StreamEvent, ToolChoice, Usage,
    WireContent, WireMessage, build_request, error_from_status, sse_events,
};
use futures_util::stream::Stream;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::pin::Pin;
use std::task::{Context, Poll};

pub const BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

pub struct Request {
    pub client: reqwest::Client,
    pub base_url: String,
    pub api_key: Option<String>,
    pub headers: HashMap<String, String>,
    pub timeout: std::time::Duration,
}

impl Request {
    #[must_use]
    pub fn url(&self, model: &str) -> String {
        format!(
            "{}/models/{}:streamGenerateContent?alt=sse",
            self.base_url.trim_end_matches('/'),
            model
        )
    }

    #[must_use]
    pub fn body(&self, request: &ChatRequest) -> Value {
        let mut body = Map::new();

        if !request.system.is_empty() {
            let parts: Vec<Value> =
                request.system.iter().map(|block| json!({"text": block.text})).collect();
            body.insert("systemInstruction".into(), json!({"parts": parts}));
        }

        let contents: Vec<Value> = contents_entries(&request.messages);
        body.insert("contents".into(), Value::Array(contents));

        if !request.tools.is_empty() {
            let declarations: Vec<Value> = request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.schema,
                    })
                })
                .collect();
            body.insert("tools".into(), json!([{"functionDeclarations": declarations}]));
            let mode = match request.tool_choice {
                ToolChoice::None => "NONE",
                ToolChoice::Required => "ANY",
                ToolChoice::Tool(_) => "ANY",
                ToolChoice::Auto => "AUTO",
            };
            let mut calling = json!({"mode": mode});
            if let ToolChoice::Tool(name) = &request.tool_choice
                && request.tools.iter().any(|tool| tool.name == *name)
            {
                calling["allowedFunctionNames"] = json!([name]);
            }
            body.insert("toolConfig".into(), json!({"functionCallingConfig": calling}));
        }

        let mut config = Map::new();
        config.insert("maxOutputTokens".into(), json!(request.max_tokens));
        if let Some(temperature) = request.temperature {
            config.insert("temperature".into(), json!(temperature));
        }
        if let Some(top_p) = request.top_p {
            config.insert("topP".into(), json!(top_p));
        }
        if let Some(reasoning) = &request.reasoning {
            use crate::provider::ReasoningOptions;
            let budget = match reasoning {
                ReasoningOptions::BudgetTokens(budget) => *budget,
                ReasoningOptions::Effort(effort) => match effort.as_str() {
                    "low" => 1024,
                    "high" | "max" => 16384,
                    _ => 4096,
                },
                ReasoningOptions::Toggle(true) => 4096,
                ReasoningOptions::Toggle(false) => 0,
            };
            if budget > 0 {
                config.insert(
                    "thinkingConfig".into(),
                    json!({"thinkingBudget": budget, "includeThoughts": true}),
                );
            }
        }
        body.insert("generationConfig".into(), Value::Object(config));

        for (key, value) in &request.extra_body {
            body.insert(key.clone(), value.clone());
        }
        Value::Object(body)
    }

    /// Opens a streaming completion against the Gemini API.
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
        let url = self.url(&request.model);
        let mut builder = build_request(
            &self.client,
            &url,
            &credentials.headers,
            &self.body(request),
            request.session_id.as_deref(),
        )?;
        if let Some(key) = &credentials.api_key {
            builder = builder.header("x-goog-api-key", key);
        }
        let response =
            builder.timeout(self.timeout).send().await.map_err(|error| {
                crate::provider::ProviderError::new("google", error.to_string())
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

fn contents_entries(messages: &[WireMessage]) -> Vec<Value> {
    let mut function_names = HashMap::new();
    let mut entries = Vec::new();
    for message in messages {
        for content in &message.content {
            if let WireContent::ToolUse { id, name, .. } = content {
                function_names.insert(id.as_str(), name.as_str());
            }
        }
        if let Some(entry) = contents_entry(message, &function_names) {
            entries.push(entry);
        }
    }
    entries
}

fn contents_entry(message: &WireMessage, function_names: &HashMap<&str, &str>) -> Option<Value> {
    let role = match message.role {
        crate::provider::Role::User => "user",
        crate::provider::Role::Assistant => "model",
    };
    let mut parts = Vec::new();
    for content in &message.content {
        match content {
            WireContent::Text(text) => parts.push(json!({"text": text})),
            WireContent::Image { media_type, data } => {
                parts.push(json!({"inlineData": {"mimeType": media_type, "data": data}}));
            }
            WireContent::ToolUse { id: _, name, input, metadata } => {
                let mut function_call = json!({"name": name, "args": input});
                if let Some(signature) =
                    metadata.as_ref().and_then(|value| value.get("thoughtSignature"))
                {
                    function_call["thoughtSignature"] = signature.clone();
                }
                parts.push(json!({"functionCall": function_call}));
            }
            WireContent::ToolResult { tool_use_id, content, is_error } => {
                let name = function_names.get(tool_use_id.as_str())?;
                // Gemini function responses carry a structured response object.
                let response =
                    if *is_error { json!({"error": content}) } else { json!({"result": content}) };
                parts.push(json!({"functionResponse": {"name": name, "response": response}}));
            }
        }
    }
    if parts.is_empty() {
        return None;
    }
    let mut entry = Map::new();
    entry.insert("role".into(), json!(role));
    entry.insert("parts".into(), Value::Array(parts));
    Some(Value::Object(entry))
}

#[must_use]
pub fn map_finish(reason: &str) -> FinishReason {
    match reason {
        "STOP" => FinishReason::Stop,
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY" | "RECITATION" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "SPII" => {
            FinishReason::ContentFilter
        }
        "MALFORMED_FUNCTION_CALL" => FinishReason::Error,
        _ => FinishReason::Other,
    }
}

pub struct Translator<S> {
    inner: S,
    pending: Vec<Result<StreamEvent>>,
    usage: Option<Usage>,
    finish: Option<FinishReason>,
    started: bool,
    active_calls: Vec<usize>,
    next_index: usize,
    done: bool,
}

impl<S> Translator<S> {
    pub fn new(inner: S) -> Self {
        Translator {
            inner,
            pending: Vec::new(),
            usage: None,
            finish: None,
            started: false,
            active_calls: Vec::new(),
            next_index: 0,
            done: false,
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

        if let Some(error) = value.get("error") {
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .unwrap_or_else(|| "gemini stream error".to_string());
            self.pending.push(Err(crate::provider::ProviderError::new("google", message)));
            return;
        }

        if let Some(usage) = value.get("usageMetadata").and_then(gemini_usage) {
            self.usage = Some(usage);
        }

        for candidate in value.get("candidates").and_then(Value::as_array).into_iter().flatten() {
            if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str)
                && !reason.is_empty()
            {
                self.finish = Some(map_finish(reason));
            }
            for part in
                candidate.pointer("/content/parts").and_then(Value::as_array).into_iter().flatten()
            {
                if !self.started {
                    self.started = true;
                    self.pending.push(Ok(StreamEvent::StepStart));
                }
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    let thought = part.get("thought").and_then(Value::as_bool).unwrap_or(false);
                    if thought {
                        self.pending.push(Ok(StreamEvent::ReasoningDelta(text.to_string())));
                    } else {
                        self.pending.push(Ok(StreamEvent::TextDelta(text.to_string())));
                    }
                }
                if let Some(call) = part.get("functionCall") {
                    let name =
                        call.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
                    let args = call.get("args").cloned().unwrap_or_else(|| json!({}));
                    let index = self.next_index;
                    self.next_index += 1;
                    self.active_calls.push(index);
                    self.pending.push(Ok(StreamEvent::ToolCallStart {
                        index,
                        id: format!("gemini_{index}"),
                        name,
                        metadata: call
                            .get("thoughtSignature")
                            .cloned()
                            .map(|signature| json!({"thoughtSignature": signature})),
                    }));
                    let json = serde_json::to_string(&args).unwrap_or_else(|_| "{}".to_string());
                    self.pending.push(Ok(StreamEvent::ToolCallDelta { index, json }));
                    self.pending.push(Ok(StreamEvent::ToolCallEnd { index }));
                }
            }
        }
        // Usage metadata can trail the candidate carrying the finish reason;
        // normalize the terminal event only at clean EOF.
    }

    fn flush(&mut self) {
        if self.done {
            return;
        }
        self.done = true;
        if self.finish == Some(FinishReason::Stop) && !self.active_calls.is_empty() {
            self.finish = Some(FinishReason::ToolCalls);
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

pub fn gemini_usage(value: &Value) -> Option<Usage> {
    Some(Usage {
        input: value.get("promptTokenCount").and_then(Value::as_u64).unwrap_or(0),
        output: value.get("candidatesTokenCount").and_then(Value::as_u64).unwrap_or(0),
        reasoning: value.get("thoughtsTokenCount").and_then(Value::as_u64).unwrap_or(0),
        cache_read: value.get("cachedContentTokenCount").and_then(Value::as_u64).unwrap_or(0),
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
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hi\"}]}}],\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":1}}\n\n",
            "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\" there\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":7,\"candidatesTokenCount\":3}}\n\n",
        );
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        assert_eq!(events[0], StreamEvent::StepStart);
        assert_eq!(events[1], StreamEvent::TextDelta("Hi".into()));
        assert_eq!(events[2], StreamEvent::TextDelta(" there".into()));
        match events.last().unwrap() {
            StreamEvent::StepFinish { usage, finish } => {
                assert_eq!(usage.map(|u| u.input), Some(7));
                assert_eq!(usage.map(|u| u.output), Some(3));
                assert_eq!(*finish, Some(FinishReason::Stop));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn translates_function_calls() {
        let fixture = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"read\",\"args\":{\"path\":\"a.rs\"}}}]},\"finishReason\":\"STOP\"}]}\n\n";
        let events: Vec<StreamEvent> = events(fixture)
            .into_iter()
            .map(ok)
            .filter(|event| !matches!(event, StreamEvent::StepStart))
            .collect();
        assert_eq!(
            events[0],
            StreamEvent::ToolCallStart {
                index: 0,
                id: "gemini_0".into(),
                name: "read".into(),
                metadata: None,
            }
        );
        assert_eq!(
            events[1],
            StreamEvent::ToolCallDelta { index: 0, json: "{\"path\":\"a.rs\"}".into() }
        );
        assert_eq!(events[2], StreamEvent::ToolCallEnd { index: 0 });
        assert!(matches!(
            events.last(),
            Some(StreamEvent::StepFinish { finish: Some(FinishReason::ToolCalls), .. })
        ));
    }

    #[test]
    fn serializes_function_responses_with_the_matching_name_and_error() {
        let request = ChatRequest {
            messages: vec![
                WireMessage {
                    role: crate::provider::Role::Assistant,
                    content: vec![
                        WireContent::ToolUse {
                            id: "call_a".into(),
                            name: "lookup".into(),
                            input: json!({"key":"a"}),
                            metadata: None,
                        },
                        WireContent::ToolUse {
                            id: "call_b".into(),
                            name: "lookup".into(),
                            input: json!({"key":"b"}),
                            metadata: None,
                        },
                    ],
                    cache_last: false,
                },
                WireMessage {
                    role: crate::provider::Role::User,
                    content: vec![
                        WireContent::ToolResult {
                            tool_use_id: "call_a".into(),
                            content: "value-a".into(),
                            is_error: false,
                        },
                        WireContent::ToolResult {
                            tool_use_id: "call_b".into(),
                            content: "missing".into(),
                            is_error: true,
                        },
                    ],
                    cache_last: false,
                },
            ],
            ..ChatRequest::default()
        };
        let body = Request {
            client: reqwest::Client::new(),
            base_url: BASE_URL.into(),
            api_key: None,
            headers: HashMap::new(),
            timeout: std::time::Duration::from_secs(1),
        }
        .body(&request);
        let parts = body.pointer("/contents/1/parts").unwrap().as_array().unwrap();
        assert_eq!(parts[0]["functionResponse"]["name"], "lookup");
        assert_eq!(parts[0]["functionResponse"]["response"]["result"], "value-a");
        assert_eq!(parts[1]["functionResponse"]["name"], "lookup");
        assert_eq!(parts[1]["functionResponse"]["response"]["error"], "missing");
        assert!(body.pointer("/contents/0/toolName").is_none());
    }

    #[test]
    fn translates_thoughts_as_reasoning() {
        let fixture = "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"considering\",\"thought\":true}]}}]}\n\n";
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        assert_eq!(events[1], StreamEvent::ReasoningDelta("considering".into()));
    }

    #[test]
    fn maps_finish_reasons() {
        assert_eq!(map_finish("STOP"), FinishReason::Stop);
        assert_eq!(map_finish("MAX_TOKENS"), FinishReason::Length);
        assert_eq!(map_finish("SAFETY"), FinishReason::ContentFilter);
    }
}
