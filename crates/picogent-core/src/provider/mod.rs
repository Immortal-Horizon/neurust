//! Provider-neutral request/response types plus a shared SSE parser.

pub mod anthropic;
pub mod compat;
pub mod gemini;
pub mod openai;
pub mod registry;
pub mod responses;

use crate::error::Result;
use futures_util::stream::BoxStream;
use futures_util::StreamExt;
use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Anthropic,
    OpenAi,
    OpenAiCompatible,
    Responses,
    Google,
}

impl Dialect {
    pub fn as_str(&self) -> &'static str {
        match self {
            Dialect::Anthropic => "anthropic",
            Dialect::OpenAi => "openai",
            Dialect::OpenAiCompatible => "openai-compatible",
            Dialect::Responses => "responses",
            Dialect::Google => "google",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ChatRequest {
    pub model: String,
    pub system: Vec<SystemBlock>,
    pub messages: Vec<WireMessage>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoice,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub reasoning: Option<ReasoningOptions>,
    pub stream: bool,
    pub metadata: HashMap<String, String>,
    pub extra_body: Map<String, Value>,
    pub session_id: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SystemBlock {
    pub text: String,
    /// Marks the block for provider prompt caching.
    pub cache: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug)]
pub enum WireContent {
    Text(String),
    Image { media_type: String, data: String },
    ToolUse { id: String, name: String, input: Value },
    ToolResult { tool_use_id: String, content: String, is_error: bool },
}

#[derive(Clone, Debug)]
pub struct WireMessage {
    pub role: Role,
    pub content: Vec<WireContent>,
}

impl WireMessage {
    pub fn user(text: impl Into<String>) -> Self {
        WireMessage { role: Role::User, content: vec![WireContent::Text(text.into())] }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        WireMessage { role: Role::Assistant, content: vec![WireContent::Text(text.into())] }
    }
}

#[derive(Clone, Debug)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub schema: Value,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Tool(String),
}

#[derive(Clone, Debug)]
pub enum ReasoningOptions {
    Effort(String),
    BudgetTokens(u32),
    Toggle(bool),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub reasoning: u64,
}

impl Usage {
    pub fn total(&self) -> u64 {
        self.input + self.output
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Error,
    Other,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::ContentFilter => "content_filter",
            FinishReason::Error => "error",
            FinishReason::Other => "other",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    StepStart,
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallStart { index: usize, id: String, name: String },
    ToolCallDelta { index: usize, json: String },
    ToolCallEnd { index: usize },
    StepFinish { usage: Option<Usage>, finish: Option<FinishReason> },
}

pub type ProviderStream = BoxStream<'static, Result<StreamEvent>>;

impl ChatRequest {
    /// The latest user text, used for heuristics such as title generation.
    pub fn last_user_text(&self) -> String {
        self.messages
            .iter()
            .rev()
            .find(|message| message.role == Role::User)
            .map(|message| {
                message
                    .content
                    .iter()
                    .filter_map(|content| match content {
                        WireContent::Text(text) => Some(text.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default()
    }

    pub fn has_tools(&self) -> bool {
        !self.tools.is_empty()
    }
}

// ---------------------------------------------------------------------------
// SSE
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct SseParser {
    buffer: String,
}

#[derive(Clone, Debug)]
pub struct SseEvent {
    pub name: Option<String>,
    pub data: String,
}

impl SseParser {
    pub fn new() -> Self {
        SseParser::default()
    }

    /// Feeds a chunk and returns every complete event it completed.
    pub fn push(&mut self, chunk: &str) -> Vec<SseEvent> {
        self.buffer.push_str(chunk);
        let mut events = Vec::new();
        while let Some(boundary) = find_boundary(&self.buffer) {
            let block: String = self.buffer.drain(..=boundary).collect();
            if let Some(event) = parse_block(&block) {
                events.push(event);
            }
        }
        events
    }

    pub fn finish(mut self) -> Vec<SseEvent> {
        if self.buffer.trim().is_empty() {
            return Vec::new();
        }
        let block = std::mem::take(&mut self.buffer);
        parse_block(&block).into_iter().collect()
    }
}

fn find_boundary(buffer: &str) -> Option<usize> {
    let lf = buffer.find("\n\n");
    let crlf = buffer.find("\r\n\r\n");
    match (lf, crlf) {
        (Some(a), Some(b)) => Some(a.min(b + 1)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b + 1),
        (None, None) => None,
    }
}

fn parse_block(block: &str) -> Option<SseEvent> {
    let mut name = None;
    let mut data = Vec::new();
    for line in block.lines() {
        let line = line.trim_end_matches('\r');
        if line.is_empty() || line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("event:") {
            name = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix("data:") {
            data.push(rest.strip_prefix(' ').unwrap_or(rest).to_string());
        }
    }
    if data.is_empty() && name.is_none() {
        return None;
    }
    Some(SseEvent { name, data: data.join("\n") })
}

/// Wraps a byte stream in an SSE decoder that yields raw events. The parser
/// persists across chunks because events are routinely split mid-frame.
pub fn sse_events(response: reqwest::Response) -> BoxStream<'static, Result<SseEvent>> {
    let bytes = response.bytes_stream();
    futures_util::stream::unfold(
        (bytes, Some(SseParser::new()), false),
        |(mut bytes, mut parser, done)| async move {
            if done {
                return None;
            }
            match bytes.next().await {
                Some(Ok(chunk)) => {
                    let text = String::from_utf8_lossy(&chunk).to_string();
                    let events = parser
                        .as_mut()
                        .map(|parser| parser.push(&text))
                        .unwrap_or_default()
                        .into_iter()
                        .map(Ok)
                        .collect::<Vec<_>>();
                    Some((events, (bytes, parser, false)))
                }
                Some(Err(err)) => Some((vec![Err(err.into())], (bytes, parser, true))),
                None => {
                    let events = parser
                        .take()
                        .map(|parser| parser.finish())
                        .unwrap_or_default()
                        .into_iter()
                        .map(Ok)
                        .collect::<Vec<_>>();
                    if events.is_empty() {
                        None
                    } else {
                        Some((events, (bytes, None, true)))
                    }
                }
            }
        },
    )
    .flat_map(futures_util::stream::iter)
    .boxed()
}

/// Builds a request with the provider's headers applied.
pub fn build_request(
    client: &reqwest::Client,
    url: &str,
    headers: &HashMap<String, String>,
    body: &Value,
    session_id: Option<&str>,
) -> Result<reqwest::RequestBuilder> {
    let mut request = client
        .post(url)
        .header("content-type", "application/json")
        .header("user-agent", crate::USER_AGENT);
    for (key, value) in headers {
        request = request.header(key, value);
    }
    if let Some(session_id) = session_id {
        request = request.header("x-session-id", session_id);
    }
    Ok(request.json(body))
}

/// Builds a typed provider failure from a non-2xx response.
///
/// The status used to be smuggled into the `provider` field as a string, which
/// left the retry policy nothing to classify on. `retry_after` is the server's
/// own instruction about when to come back, which is worth more than any local
/// backoff guess.
pub fn error_from_status(
    status: reqwest::StatusCode,
    retry_after: Option<&reqwest::header::HeaderValue>,
    body: &str,
) -> crate::Error {
    let detail = extract_error_message(body).unwrap_or_else(|| body.chars().take(200).collect());
    let hint = match status.as_u16() {
        401 | 403 => " (check your API key)",
        404 => " (unknown model or endpoint)",
        429 => " (rate limited, try again shortly)",
        529 | 500..=599 => " (provider error)",
        _ => "",
    };
    crate::Error::provider_status(
        status.as_u16().to_string(),
        status.as_u16(),
        format!("{detail}{hint}"),
        parse_retry_after(retry_after),
    )
}

/// Reads a `Retry-After` header in delta-seconds form.
///
/// The HTTP-date form is deliberately ignored: acting on a date needs clock
/// agreement between us and the server, and falling back to local backoff is
/// safer than trusting a skew. Only the unambiguous form is honoured.
pub fn parse_retry_after(header: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
    let text = header?.to_str().ok()?.trim();
    let seconds: u64 = text.parse().ok()?;
    seconds.checked_mul(1_000)
}

pub fn extract_error_message(body: &str) -> Option<String> {
    let value: Value = serde_json::from_str(body).ok()?;
    let candidates = [
        value.pointer("/error/message"),
        value.pointer("/error"),
        value.pointer("/message"),
        value.pointer("/detail"),
        value.pointer("/error/msg"),
    ];
    for candidate in candidates.into_iter().flatten() {
        if let Some(text) = candidate.as_str() {
            if !text.is_empty() {
                return Some(text.to_string());
            }
        }
    }
    None
}

/// Helper for tests: maps a complete SSE document through the parser.
pub fn parse_fixture(text: &str) -> Vec<SseEvent> {
    let mut parser = SseParser::new();
    let mut events = parser.push(text);
    events.extend(parser.finish());
    events
}

/// Helper for tests: drives a translator to completion without an async runtime.
#[cfg(test)]
pub fn drain_translator<S>(mut stream: S) -> Vec<Result<StreamEvent>>
where
    S: futures_util::Stream<Item = Result<StreamEvent>> + Unpin,
{
    let waker = futures_util::task::noop_waker();
    let mut context = std::task::Context::from_waker(&waker);
    let mut out = Vec::new();
    for _ in 0..10_000 {
        match std::pin::Pin::new(&mut stream).poll_next(&mut context) {
            std::task::Poll::Ready(Some(item)) => out.push(item),
            std::task::Poll::Ready(None) | std::task::Poll::Pending => break,
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_simple_sse_blocks() {
        let events = parse_fixture("event: message_start\ndata: {\"type\":\"message_start\"}\n\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].name.as_deref(), Some("message_start"));
        assert_eq!(events[0].data, "{\"type\":\"message_start\"}");
    }

    #[test]
    fn handles_chunked_delivery() {
        let mut parser = SseParser::new();
        assert!(parser.push("data: {\"a\"").is_empty());
        assert!(parser.push(":1}\n").is_empty());
        let events = parser.push("\n");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "{\"a\":1}");
    }

    #[test]
    fn skips_comments_and_keepalives() {
        let events = parse_fixture(": heartbeat\n\n: heartbeat\n\n");
        assert!(events.is_empty());
    }

    #[test]
    fn recognises_crlf_boundaries() {
        let events = parse_fixture("data: one\r\n\r\ndata: two\r\n\r\n");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data, "one");
        assert_eq!(events[1].data, "two");
    }

    #[test]
    fn joins_multiple_data_lines() {
        let events = parse_fixture("data: line one\ndata: line two\n\n");
        assert_eq!(events[0].data, "line one\nline two");
    }

    #[test]
    fn flushes_a_trailing_block_without_a_blank_line() {
        let events = parse_fixture("data: tail");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "tail");
    }

    #[test]
    fn extracts_provider_error_messages() {
        assert_eq!(
            extract_error_message("{\"error\":{\"message\":\"model overloaded\"}}").as_deref(),
            Some("model overloaded")
        );
        assert_eq!(extract_error_message("{\"detail\":\"nope\"}").as_deref(), Some("nope"));
        assert!(extract_error_message("<html>oops</html>").is_none());
    }

    #[test]
    fn usage_totals_combine_input_and_output() {
        assert_eq!(Usage::default().total(), 0);
        assert_eq!(Usage { input: 10, output: 5, ..Default::default() }.total(), 15);
    }
}
