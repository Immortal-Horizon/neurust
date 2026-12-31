//! OpenAI Responses dialect. Select it with `provider.openai.api = "responses"`.

use crate::provider::Result;
use crate::provider::{
    ChatRequest, FinishReason, ProviderRequestProfile, ProviderStream, Role, SseEvent, StreamEvent,
    ToolChoice, Usage, WireContent, WireMessage, build_request, error_from_status, sse_events,
};
use futures_util::stream::Stream;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::pin::Pin;
use std::task::{Context, Poll};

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
        format!("{}/responses", self.base_url.trim_end_matches('/'))
    }

    #[must_use]
    pub fn body(&self, request: &ChatRequest) -> Value {
        self.body_for_profile(request, ProviderRequestProfile::Standard)
    }

    #[must_use]
    pub fn body_for_profile(
        &self,
        request: &ChatRequest,
        profile: ProviderRequestProfile,
    ) -> Value {
        let mut body = Map::new();
        body.insert("model".into(), json!(request.model));
        body.insert("stream".into(), json!(true));
        if profile == ProviderRequestProfile::ChatGptPlan {
            body.insert("store".into(), json!(false));
        }

        let instructions: String =
            request.system.iter().map(|block| block.text.clone()).collect::<Vec<_>>().join("\n\n");
        if !instructions.is_empty() {
            body.insert("instructions".into(), json!(instructions));
        }

        let mut input: Vec<Value> = Vec::new();
        if profile == ProviderRequestProfile::ChatGptPlan
            && !request.tools.is_empty()
            && request.tool_choice != ToolChoice::None
        {
            let tools = request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.schema,
                    })
                })
                .collect::<Vec<_>>();
            input.push(json!({
                "type": "additional_tools",
                "role": "developer",
                "tools": tools,
            }));
        }
        for message in &request.messages {
            for (kind, payload) in input_items(message) {
                let mut item = Map::new();
                item.insert("type".into(), json!(kind));
                for (key, value) in payload {
                    item.insert(key, value);
                }
                input.push(Value::Object(item));
            }
        }
        body.insert("input".into(), Value::Array(input));

        if profile == ProviderRequestProfile::Standard && !request.tools.is_empty() {
            let tools: Vec<Value> = request
                .tools
                .iter()
                .map(|tool| {
                    json!({
                        "type": "function",
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.schema,
                    })
                })
                .collect();
            body.insert("tools".into(), Value::Array(tools));
            body.insert("tool_choice".into(), tool_choice(&request.tool_choice));
        }

        if profile == ProviderRequestProfile::Standard {
            body.insert("max_output_tokens".into(), json!(request.max_tokens));
            if let Some(temperature) = request.temperature {
                body.insert("temperature".into(), json!(temperature));
            }
            if let Some(top_p) = request.top_p {
                body.insert("top_p".into(), json!(top_p));
            }
            for (key, value) in &request.extra_body {
                body.insert(key.clone(), value.clone());
            }
        }
        if let Some(reasoning) = &request.reasoning
            && let Some(effort) = reasoning_effort(reasoning)
        {
            body.insert("reasoning".into(), json!({"effort": effort, "summary": "auto"}));
        }
        Value::Object(body)
    }

    /// Opens a streaming completion against the OpenAI Responses API.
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
        if credentials.request_profile == ProviderRequestProfile::ChatGptPlan
            && (!self
                .base_url
                .trim_end_matches('/')
                .eq_ignore_ascii_case("https://api.openai.com/v1")
                || !credentials.headers.is_empty())
        {
            return Err(crate::provider::ProviderError::new(
                "openai",
                "ChatGPT Plan requests require the OpenAI Responses endpoint and no custom headers",
            ));
        }
        if credentials.request_profile == ProviderRequestProfile::ChatGptPlan
            && credentials.oauth_access_token.as_deref().is_none_or(str::is_empty)
        {
            return Err(crate::provider::ProviderError::new(
                "openai",
                "ChatGPT Plan access token is unavailable",
            ));
        }
        if credentials.request_profile == ProviderRequestProfile::ChatGptPlan
            && credentials.api_key.is_some()
        {
            return Err(crate::provider::ProviderError::new(
                "openai",
                "ChatGPT Plan requests cannot use an API key",
            ));
        }
        let session_id = (credentials.request_profile == ProviderRequestProfile::Standard)
            .then_some(request.session_id.as_deref())
            .flatten();
        let mut builder = build_request(
            &self.client,
            &self.url(),
            &credentials.headers,
            &self.body_for_profile(request, credentials.request_profile),
            session_id,
        )?;
        let bearer = match credentials.request_profile {
            ProviderRequestProfile::Standard => credentials.api_key.as_deref(),
            ProviderRequestProfile::ChatGptPlan => credentials.oauth_access_token.as_deref(),
        };
        if let Some(token) = bearer {
            builder = builder.header("authorization", format!("Bearer {token}"));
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

fn input_items(message: &WireMessage) -> Vec<(&'static str, Vec<(String, Value)>)> {
    let mut items = Vec::new();
    for content in &message.content {
        match content {
            WireContent::Text(text) => items.push((
                // The role decides the *content* type below, not the item type; this used
                // to be a two-armed `if` whose arms were the same string.
                "message",
                vec![
                    ("role".to_string(), json!(if message.role == Role::User { "user" } else { "assistant" })),
                    (
                        "content".to_string(),
                        Value::Array(vec![json!({
                            "type": if message.role == Role::User { "input_text" } else { "output_text" },
                            "text": text,
                        })]),
                    ),
                ],
            )),
            WireContent::Image { media_type, data } => {
                items.push((
                    "message",
                    vec![
                        ("role".to_string(), json!("user")),
                        (
                            "content".to_string(),
                            Value::Array(vec![json!({
                                "type": "input_image",
                                "image_url": format!("data:{media_type};base64,{data}"),
                            })]),
                        ),
                    ],
                ));
            }
            WireContent::ToolUse { id, name, input, .. } => items.push((
                "function_call",
                vec![
                    ("call_id".to_string(), json!(id)),
                    ("name".to_string(), json!(name)),
                    ("arguments".to_string(), json!(input.to_string())),
                ],
            )),
            WireContent::ToolResult { tool_use_id, content, is_error } => items.push((
                "function_call_output",
                vec![
                    ("call_id".to_string(), json!(tool_use_id)),
                    (
                        "output".to_string(),
                        json!(if *is_error { format!("Error: {content}") } else { content.clone() }),
                    ),
                ],
            )),
        }
    }
    items
}

#[must_use]
pub fn tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Tool(name) => json!({"type": "function", "name": name}),
    }
}

fn reasoning_effort(reasoning: &crate::provider::ReasoningOptions) -> Option<String> {
    match reasoning {
        crate::provider::ReasoningOptions::Effort(effort) => Some(effort.clone()),
        crate::provider::ReasoningOptions::Toggle(true) => Some("medium".to_string()),
        crate::provider::ReasoningOptions::BudgetTokens(budget) => Some(
            match *budget {
                0..=2048 => "low",
                2049..=16384 => "medium",
                _ => "high",
            }
            .to_string(),
        ),
        crate::provider::ReasoningOptions::Toggle(false) => None,
    }
}

pub struct Translator<S> {
    inner: S,
    pending: Vec<Result<StreamEvent>>,
    usage: Option<Usage>,
    finish: Option<FinishReason>,
    by_call_id: HashMap<String, usize>,
    by_item_id: HashMap<String, usize>,
    by_output_index: HashMap<u64, usize>,
    arguments: HashMap<usize, String>,
    next_index: usize,
    done: bool,
    started: bool,
}

impl<S> Translator<S> {
    pub fn new(inner: S) -> Self {
        Translator {
            inner,
            pending: Vec::new(),
            usage: None,
            finish: None,
            by_call_id: HashMap::new(),
            by_item_id: HashMap::new(),
            by_output_index: HashMap::new(),
            arguments: HashMap::new(),
            next_index: 0,
            done: false,
            started: false,
        }
    }

    fn tool_index(&mut self, call_id: &str, output_index: Option<u64>) -> usize {
        let call_index = self.by_call_id.get(call_id).copied();
        let item_index = self.by_item_id.get(call_id).copied();
        let output = output_index.and_then(|value| self.by_output_index.get(&value).copied());
        if let Some(index) = call_index.or(item_index).or(output) {
            if call_index.zip(output).is_some_and(|(left, right)| left != right)
                || item_index.zip(output).is_some_and(|(left, right)| left != right)
                || call_index.zip(item_index).is_some_and(|(left, right)| left != right)
            {
                self.pending.push(Err(crate::provider::ProviderError::new(
                    "openai",
                    "Responses stream used contradictory tool identities",
                )));
            }
            return index;
        }
        let index = self.next_index;
        self.next_index += 1;
        if !call_id.is_empty() {
            self.by_call_id.insert(call_id.to_string(), index);
        }
        if let Some(output_index) = output_index {
            self.by_output_index.insert(output_index, index);
        }
        index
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
        let kind = event.name.as_deref().unwrap_or("");

        if kind == "error" || value.get("type").and_then(Value::as_str) == Some("error") {
            let message = value
                .pointer("/message")
                .or_else(|| value.pointer("/error/message"))
                .and_then(Value::as_str)
                .unwrap_or("responses stream error");
            self.pending
                .push(Err(crate::provider::ProviderError::new("openai", message.to_string())));
            return;
        }

        match kind {
            "response.output_text.delta" => {
                if let Some(text) = value.pointer("/delta").and_then(Value::as_str) {
                    self.ensure_started();
                    self.pending.push(Ok(StreamEvent::TextDelta(text.to_string())));
                }
            }
            "response.reasoning_summary_text.delta" | "response.reasoning_text.delta" => {
                if let Some(text) = value.pointer("/delta").and_then(Value::as_str) {
                    self.ensure_started();
                    self.pending.push(Ok(StreamEvent::ReasoningDelta(text.to_string())));
                }
            }
            "response.output_item.added" => {
                let Some(item) = value.pointer("/item") else { return };
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    self.ensure_started();
                    let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or_default();
                    let item_id = item.get("id").and_then(Value::as_str).unwrap_or_default();
                    let name =
                        item.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
                    let output_index = value.get("output_index").and_then(Value::as_u64);
                    let index = self.tool_index(call_id, output_index);
                    if !item_id.is_empty() {
                        self.by_item_id.insert(item_id.to_string(), index);
                    }
                    self.pending.push(Ok(StreamEvent::ToolCallStart {
                        index,
                        id: if call_id.is_empty() {
                            format!("resp_{index}")
                        } else {
                            call_id.to_string()
                        },
                        name,
                        metadata: None,
                    }));
                }
            }
            "response.function_call_arguments.delta" => {
                if let Some(json) = value.pointer("/delta").and_then(Value::as_str) {
                    let call_id = value.get("item_id").and_then(Value::as_str).unwrap_or_default();
                    let output_index = value.get("output_index").and_then(Value::as_u64);
                    let index = self.tool_index(call_id, output_index);
                    self.arguments.entry(index).or_default().push_str(json);
                    self.pending
                        .push(Ok(StreamEvent::ToolCallDelta { index, json: json.to_string() }));
                }
            }
            "response.output_item.done" => {
                let Some(item) = value.pointer("/item") else { return };
                if item.get("type").and_then(Value::as_str) == Some("function_call") {
                    let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or_default();
                    let item_id = item.get("id").and_then(Value::as_str).unwrap_or_default();
                    let output_index = value.get("output_index").and_then(Value::as_u64);
                    let index = if !item_id.is_empty() {
                        self.tool_index(item_id, output_index)
                    } else {
                        self.tool_index(call_id, output_index)
                    };
                    if let Some(final_arguments) = item.get("arguments").and_then(Value::as_str) {
                        let accumulated = self.arguments.entry(index).or_default().clone();
                        if accumulated.is_empty() {
                            self.pending.push(Ok(StreamEvent::ToolCallDelta {
                                index,
                                json: final_arguments.to_string(),
                            }));
                        } else if accumulated != final_arguments {
                            self.pending.push(Err(crate::provider::ProviderError::new(
                                "openai",
                                "Responses stream supplied contradictory tool arguments",
                            )));
                        }
                    } else if !self.arguments.contains_key(&index) {
                        self.pending
                            .push(Ok(StreamEvent::ToolCallDelta { index, json: "{}".to_string() }));
                    }
                    self.pending.push(Ok(StreamEvent::ToolCallEnd { index }));
                }
            }
            "response.completed" | "response.incomplete" | "response.failed" => {
                if let Some(usage) = value.pointer("/response/usage").and_then(responses_usage) {
                    self.usage = Some(usage);
                }
                let status =
                    value.pointer("/response/status").and_then(Value::as_str).unwrap_or("");
                self.finish = match status {
                    "completed" if self.next_index > 0 => Some(FinishReason::ToolCalls),
                    "completed" => Some(FinishReason::Stop),
                    "incomplete" => Some(FinishReason::Length),
                    "failed" => {
                        let message = value
                            .pointer("/response/error/message")
                            .and_then(Value::as_str)
                            .or_else(|| {
                                value
                                    .pointer("/response/incomplete_details/reason")
                                    .and_then(Value::as_str)
                            })
                            .unwrap_or("OpenAI Responses request failed");
                        self.pending.push(Err(crate::provider::ProviderError::new(
                            "openai",
                            message.to_string(),
                        )
                        .non_retryable()));
                        None
                    }
                    _ => self.finish,
                };
                self.flush();
            }
            _ => {}
        }
    }

    fn ensure_started(&mut self) {
        if !self.started {
            self.started = true;
            self.pending.push(Ok(StreamEvent::StepStart));
        }
    }

    fn flush(&mut self) {
        if self.done {
            return;
        }
        self.done = true;
        self.ensure_started();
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

pub fn responses_usage(value: &Value) -> Option<Usage> {
    Some(Usage {
        input: value.get("input_tokens").and_then(Value::as_u64).unwrap_or(0),
        output: value.get("output_tokens").and_then(Value::as_u64).unwrap_or(0),
        reasoning: value
            .pointer("/output_tokens_details/reasoning_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0),
        cache_read: value
            .pointer("/input_tokens_details/cached_tokens")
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
    fn chatgpt_plan_body_uses_only_the_supported_request_profile() {
        let request = ChatRequest {
            model: "gpt-5.4".to_owned(),
            system: vec![crate::provider::SystemBlock {
                text: "instructions".into(),
                cache: false,
            }],
            messages: vec![crate::provider::WireMessage::user("hello")],
            tools: vec![crate::provider::ToolDefinition {
                name: "read".into(),
                description: "Read a file".into(),
                schema: json!({"type": "object"}),
            }],
            max_tokens: 4096,
            temperature: Some(0.4),
            top_p: Some(0.9),
            reasoning: Some(crate::provider::ReasoningOptions::Effort("high".into())),
            extra_body: Map::from_iter([("metadata".into(), json!({"session": "secret-id"}))]),
            session_id: Some("session-id".into()),
            ..Default::default()
        };

        let body = Request {
            client: reqwest::Client::new(),
            base_url: "https://api.openai.com/v1".into(),
            api_key: None,
            headers: HashMap::new(),
            timeout: std::time::Duration::from_secs(60),
        }
        .body_for_profile(&request, ProviderRequestProfile::ChatGptPlan);

        assert_eq!(body["stream"], true);
        assert_eq!(body["store"], false);
        assert!(body.get("max_output_tokens").is_none());
        assert!(body.get("temperature").is_none());
        assert!(body.get("top_p").is_none());
        assert!(body.get("metadata").is_none());
        assert!(body.get("tools").is_none());
        assert!(body.get("tool_choice").is_none());
        assert_eq!(body["reasoning"]["effort"], "high");
        assert_eq!(body["input"][0]["type"], "additional_tools");
        assert_eq!(body["input"][0]["tools"][0]["name"], "read");
        assert_eq!(body["input"][1]["role"], "user");
    }

    #[tokio::test]
    async fn chatgpt_plan_rejects_api_key_credentials() {
        let request = Request {
            client: reqwest::Client::new(),
            base_url: "https://api.openai.com/v1".into(),
            api_key: None,
            headers: HashMap::new(),
            timeout: std::time::Duration::from_secs(60),
        };
        let credentials = crate::provider::ProviderCredentials {
            api_key: Some("api-key-value".into()),
            request_profile: ProviderRequestProfile::ChatGptPlan,
            ..Default::default()
        };
        let result = request.stream_with_credentials(&ChatRequest::default(), &credentials).await;

        assert!(matches!(
            result,
            Err(error) if error.to_string().contains("ChatGPT Plan access token is unavailable")
        ));
    }

    #[test]
    fn translates_function_calls() {
        let fixture = concat!(
            "event: response.output_item.added\ndata: {\"type\":\"response.output_item.added\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"id\":\"fc_1\",\"call_id\":\"call_1\",\"name\":\"read\"}}\n\n",
            "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":1,\"delta\":\"{\\\"path\\\"\"}\n\n",
            "event: response.function_call_arguments.delta\ndata: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"fc_1\",\"output_index\":1,\"delta\":\":\\\"a.rs\\\"}\"}\n\n",
            "event: response.output_item.done\ndata: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"type\":\"function_call\",\"call_id\":\"call_1\",\"name\":\"read\"}}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":9,\"output_tokens\":4}}}\n\n",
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
        match events.last().unwrap() {
            StreamEvent::StepFinish { usage, finish } => {
                assert_eq!(usage.map(|u| u.input), Some(9));
                assert_eq!(*finish, Some(FinishReason::ToolCalls));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn translates_text_deltas() {
        let fixture = concat!(
            "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"Hello\"}\n\n",
            "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"status\":\"completed\",\"usage\":{\"input_tokens\":3,\"output_tokens\":1}}}\n\n",
        );
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        assert_eq!(events[0], StreamEvent::StepStart);
        assert_eq!(events[1], StreamEvent::TextDelta("Hello".into()));
    }

    #[test]
    fn failed_response_preserves_provider_detail_and_is_not_retried() {
        let fixture = "event: response.failed\ndata: {\"type\":\"response.failed\",\"response\":{\"status\":\"failed\",\"error\":{\"message\":\"account is not permitted\"}}}\n\n";
        let failure = events(fixture)
            .into_iter()
            .find_map(Result::err)
            .expect("failed provider response must remain an error");
        assert!(failure.to_string().contains("account is not permitted"));
        assert_eq!(failure.retryable, Some(false));
    }

    #[test]
    fn parallel_tool_calls_get_distinct_indices() {
        let fixture = concat!(
            "event: response.output_item.added\ndata: {\"output_index\":0,\"item\":{\"type\":\"function_call\",\"call_id\":\"a\",\"name\":\"read\"}}\n\n",
            "event: response.output_item.added\ndata: {\"output_index\":1,\"item\":{\"type\":\"function_call\",\"call_id\":\"b\",\"name\":\"write\"}}\n\n",
            "event: response.completed\ndata: {\"response\":{\"status\":\"completed\"}}\n\n",
        );
        let events: Vec<StreamEvent> = events(fixture).into_iter().map(ok).collect();
        let names: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::ToolCallStart { index, name, .. } => Some((index, name)),
                _ => None,
            })
            .collect::<std::collections::HashMap<_, _>>()
            .into_values()
            .map(String::as_str)
            .collect();
        assert_eq!(names.len(), 2);
        assert!(names.contains(&"read"));
        assert!(names.contains(&"write"));
    }
}
