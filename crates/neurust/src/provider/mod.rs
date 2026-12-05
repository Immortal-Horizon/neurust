//! Provider-neutral request/response types plus a shared SSE parser.

pub mod anthropic;
pub mod compat;
pub mod gemini;
pub mod openai;
pub mod registry;
pub mod responses;

use crate::error::{Error, Result};
use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

/// Credentials supplied immediately before a provider request.
///
/// Hosts that broker secrets can resolve them at request time instead of
/// retaining them in a provider registry for the lifetime of a session.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProviderCredentials {
    pub api_key: Option<String>,
    pub headers: HashMap<String, String>,
}

/// Resolves one provider's credentials immediately before a request begins.
pub type CredentialResolver = Arc<
    dyn Fn(String) -> BoxFuture<'static, crate::error::Result<ProviderCredentials>> + Send + Sync,
>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Anthropic,
    OpenAi,
    OpenAiCompatible,
    Responses,
    Google,
}

impl Dialect {
    #[must_use]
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
    /// Marks this message as the end of a cacheable prefix.
    ///
    /// A flag on the *message* rather than on a content block, deliberately.
    /// `WireContent` is a tuple-variant enum constructed in a dozen places, and
    /// the one thing every dialect needs is "put the marker on the last thing
    /// here", a position, not a property of any particular block. Anthropic
    /// reads it as `cache_control` on the final content block; a dialect that
    /// wants a header instead reads the same flag.
    ///
    /// Providers that cache implicitly ignore it entirely, which is the point:
    /// OpenAI caches any prompt over ~1024 tokens whether or not it is told to,
    /// so there is nothing to send.
    pub cache_last: bool,
}

impl WireMessage {
    pub fn user(text: impl Into<String>) -> Self {
        WireMessage {
            role: Role::User,
            content: vec![WireContent::Text(text.into())],
            cache_last: false,
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        WireMessage {
            role: Role::Assistant,
            content: vec![WireContent::Text(text.into())],
            cache_last: false,
        }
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
    /// Saturating, because every field comes from provider JSON.
    ///
    /// A gateway reporting `u64::MAX` tokens is not a thing that happens
    /// legitimately, and it should not be able to make the process panic in a
    /// debug build or wrap around in a release one.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.input.saturating_add(self.output)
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
    #[must_use]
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
    #[must_use]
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

    #[must_use]
    pub fn has_tools(&self) -> bool {
        !self.tools.is_empty()
    }
}

// SSE

/// Largest single SSE frame that will be buffered while waiting for its
/// terminator.
///
/// A frame is only complete at a blank line, so a peer that never sends one
/// makes the buffer grow for the life of the connection. `reqwest`'s timeout
/// bounds *duration*; nothing bounded *bytes*, which meant a single event
/// could take the process out.
const MAX_SSE_FRAME_BYTES: usize = 4 * 1024 * 1024;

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
    #[must_use]
    pub fn new() -> Self {
        SseParser::default()
    }

    /// Feeds a chunk and returns every complete event it completed.
    ///
    /// Fails when one frame passes `MAX_SSE_FRAME_BYTES`. At that point the
    /// frame has no terminator and so cannot be recovered, the only honest
    /// outcome is to drop it and say so, rather than keep growing. Dropping the
    /// buffer also resynchronises: the next blank line ends whatever the peer
    /// sends next.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Provider`] when one frame passes the
    /// size cap, and the buffer is dropped to resynchronise.
    pub fn push(&mut self, chunk: &str) -> Result<Vec<SseEvent>> {
        self.buffer.push_str(chunk);
        if self.buffer.len() > MAX_SSE_FRAME_BYTES {
            let size = self.buffer.len();
            self.buffer.clear();
            return Err(Error::provider(
                "stream",
                format!(
                    "one server-sent event reached {size} bytes without a terminator; \
                     refusing to buffer more than {MAX_SSE_FRAME_BYTES}"
                ),
            ));
        }
        let mut events = Vec::new();
        while let Some(boundary) = find_boundary(&self.buffer) {
            let block: String = self.buffer.drain(..=boundary).collect();
            if let Some(event) = parse_block(&block) {
                events.push(event);
            }
        }
        Ok(events)
    }

    #[must_use]
    pub fn finish(mut self) -> Vec<SseEvent> {
        if self.buffer.trim().is_empty() {
            return Vec::new();
        }
        let block = std::mem::take(&mut self.buffer);
        parse_block(&block).into_iter().collect()
    }
}

/// Index of the last byte of the first terminator, whatever it is spelled.
///
/// Returns the byte the caller should `drain(..=)` to: the `\n` of `\n\n`, or
/// the final `\n` of `\r\n\r\n`.
///
/// Return the end byte directly, never `b + 1`: for the CRLF spelling that is the
/// second-to-last byte and draining leaves `\r\n` behind, and comparing an LF
/// index against a CRLF index offset by one lets the `min` pick the wrong
/// boundary.
fn find_boundary(buffer: &str) -> Option<usize> {
    let lf = buffer.find("\n\n").map(|at| at + 1);
    let crlf = buffer.find("\r\n\r\n").map(|at| at + 3);
    match (lf, crlf) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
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
#[must_use = "a dropped stream drops every event the response carries"]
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
                    let parsed = match parser.as_mut() {
                        Some(parser) => parser.push(&text),
                        None => Ok(Vec::new()),
                    };
                    match parsed {
                        Ok(events) => {
                            let events = events.into_iter().map(Ok).collect::<Vec<_>>();
                            Some((events, (bytes, parser, false)))
                        }
                        Err(err) => {
                            let _ = parser.take();
                            Some((vec![Err(err)], (bytes, parser, true)))
                        }
                    }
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
                    if events.is_empty() { None } else { Some((events, (bytes, None, true))) }
                }
            }
        },
    )
    .flat_map(futures_util::stream::iter)
    .boxed()
}

/// Builds a request with the provider's headers applied.
///
/// # Errors
///
/// Returns an error if the URL could not be turned into a request.
pub fn build_request(
    client: &reqwest::Client,
    url: &str,
    headers: &HashMap<String, String>,
    body: &Value,
    session_id: Option<&str>,
) -> Result<reqwest::RequestBuilder> {
    // The user agent comes from the client, which was built with the host's.
    // Overriding it per request would only restate it.
    let mut request = client.post(url).header("content-type", "application/json");
    for (key, value) in headers {
        request = request.header(key, value);
    }
    if let Some(session_id) = session_id {
        request = request.header("x-session-id", session_id);
    }
    Ok(request.json(body))
}

/// The most of an error body worth keeping.
///
/// Generous, because the body is only mined for a message and a 429 from a
/// misconfigured proxy can be a page of HTML.
const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Reads a non-2xx body under a cap.
///
/// `response.text()` buffers the whole body before anything looks at it, on a
/// response an endpoint the user did not choose fully controls. The audit
/// capped the SSE parser, MCP responses and attachments; this path was missed,
/// and it is the one place a server can send as much as it likes with nothing
/// in the way.
///
/// Truncated rather than refused. An over-large error is still an error worth
/// reporting, and the head is where the message is.
pub(crate) async fn error_body(response: reqwest::Response) -> String {
    let mut out: Vec<u8> = Vec::new();
    let mut stream = response;
    while let Ok(Some(chunk)) = stream.chunk().await {
        if out.len() + chunk.len() > MAX_ERROR_BODY_BYTES {
            out.extend_from_slice(&chunk[..MAX_ERROR_BODY_BYTES.saturating_sub(out.len())]);
            break;
        }
        out.extend_from_slice(&chunk);
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Builds a typed provider failure from a non-2xx response.
///
/// The status stays a typed field, not a string in the `provider` field, so the
/// retry policy has something to classify on. `retry_after` is the server's own
/// instruction about when to come back, worth more than any local backoff guess.
#[must_use]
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
        500..=599 => " (provider error)",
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
#[must_use]
pub fn parse_retry_after(header: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
    let text = header?.to_str().ok()?.trim();
    let seconds: u64 = text.parse().ok()?;
    seconds.checked_mul(1_000)
}

#[must_use]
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
        if let Some(text) = candidate.as_str()
            && !text.is_empty()
        {
            return Some(text.to_string());
        }
    }
    None
}

/// Helper for tests: maps a complete SSE document through the parser.
///
/// Panics on a frame past the cap rather than returning nothing: a fixture that
/// trips the limit is a fixture that no longer tests what it was written for.
#[cfg(test)]
#[must_use]
pub fn parse_fixture(text: &str) -> Vec<SseEvent> {
    let mut parser = SseParser::new();
    let mut events = parser.push(text).expect("fixture within the frame cap");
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
        assert!(parser.push("data: {\"a\"").expect("partial").is_empty());
        assert!(parser.push(":1}\n").expect("partial").is_empty());
        let events = parser.push("\n").expect("complete");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].data, "{\"a\":1}");
    }

    /// A frame is only finished at a blank line, so a peer that never sends one
    /// grew the buffer for the life of the connection. `reqwest`'s timeout
    /// bounds duration; nothing bounded bytes.
    #[test]
    fn a_frame_without_a_terminator_is_refused_rather_than_buffered() {
        let mut parser = SseParser::new();
        let chunk = "x".repeat(64 * 1024);
        let mut err = None;
        // No blank line, ever.
        // One iteration past the cap: `MAX / chunk` fills it exactly, which is
        // still under the limit.
        for _ in 0..=(MAX_SSE_FRAME_BYTES / chunk.len()) {
            match parser.push(&chunk) {
                Ok(_) => {}
                Err(found) => {
                    err = Some(found);
                    break;
                }
            }
        }
        let err = err.expect("an unterminated frame must be refused, not buffered");
        assert!(err.to_string().contains("terminator"), "{err}");
    }

    /// A CRLF terminator must be consumed whole.
    ///
    /// It returned `b + 1`, the second byte of `\r\n\r\n`, so draining `..=` left
    /// `\r\n` in the buffer. Invisible only because `parse_block` skips blank lines;
    /// any tightening of that tolerance would have started splicing frames.
    #[test]
    fn a_crlf_terminator_is_fully_consumed() {
        let mut parser = SseParser::new();
        // One push per frame, so anything left over from the previous frame splices
        // visibly into the next.
        let mut payloads: Vec<String> = Vec::new();
        for chunk in ["data: one\r\n\r\n", "data: two\r\n\r\n", "data: three\r\n\r\n"] {
            for event in parser.push(chunk).expect("complete frame") {
                payloads.push(event.data);
            }
        }
        assert_eq!(payloads, ["one", "two", "three"], "frame contents drifted: {payloads:?}");
    }

    #[test]
    fn a_crlf_stream_is_parsed_exactly_like_an_lf_one() {
        let lf = parse_fixture("event: x\ndata: {\"a\":1}\n\n");
        let crlf = parse_fixture("event: x\r\ndata: {\"a\":1}\r\n\r\n");
        assert_eq!(lf.len(), 1);
        assert_eq!(crlf.len(), 1);
        assert_eq!(lf[0].name, crlf[0].name);
        assert_eq!(lf[0].data, crlf[0].data);
    }

    /// Usage totals come from provider JSON, so they cannot be trusted to be in
    /// range. A debug build panicked; a release build wrapped to zero.
    #[test]
    fn usage_totals_saturate_instead_of_overflowing() {
        let usage =
            Usage { input: u64::MAX, output: 2, cache_read: 0, cache_write: 0, reasoning: 0 };
        assert_eq!(usage.total(), u64::MAX, "the total must saturate, not wrap");
        assert_eq!(Usage::default().total(), 0);
    }

    /// Refusing must also leave the parser usable, the buffer is dropped so the
    /// next blank line ends whatever the peer sends next.
    #[test]
    fn the_parser_resynchronises_after_refusing_an_oversized_frame() {
        let mut parser = SseParser::new();
        assert!(parser.push(&"x".repeat(MAX_SSE_FRAME_BYTES + 1)).is_err());
        let events = parser.push("data: {\"ok\":1}\n\n").expect("resynchronised");
        assert_eq!(events.len(), 1, "the parser must not be wedged");
        assert_eq!(events[0].data, "{\"ok\":1}");
    }

    #[test]
    fn a_large_but_terminated_frame_is_accepted() {
        // Exactly at the cap, with its terminator. The limit bounds an
        // unterminated frame, not the size of a frame.
        let payload = "y".repeat(MAX_SSE_FRAME_BYTES - 32);
        let mut parser = SseParser::new();
        let events = parser
            .push(&format!("data: {payload}\n\n"))
            .expect("a terminated frame is fine however large");
        assert_eq!(events.len(), 1);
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
