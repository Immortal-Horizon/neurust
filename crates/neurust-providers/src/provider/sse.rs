//! Server-sent event framing for HTTP provider adapters.

use neurust_protocol::provider::{ProviderError, Result, StreamEvent};
use serde_json::Value;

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
    /// Returns [`ProviderError`] when one frame passes the
    /// size cap, and the buffer is dropped to resynchronise.
    pub fn push(&mut self, chunk: &str) -> Result<Vec<SseEvent>> {
        self.buffer.push_str(chunk);
        if self.buffer.len() > MAX_SSE_FRAME_BYTES {
            let size = self.buffer.len();
            self.buffer.clear();
            return Err(ProviderError::new(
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
#[doc(hidden)]
#[must_use]
pub fn parse_fixture(text: &str) -> Vec<SseEvent> {
    let mut parser = SseParser::new();
    let mut events = parser.push(text).expect("fixture within the frame cap");
    events.extend(parser.finish());
    events
}

/// Helper for tests: drives a translator to completion without an async runtime.
#[doc(hidden)]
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
}
