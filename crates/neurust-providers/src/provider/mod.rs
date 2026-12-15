//! HTTP transport helpers and concrete provider dialects.

pub use neurust_core::provider::*;

pub mod anthropic;
pub mod compat;
pub mod gemini;
pub mod openai;
pub mod registry;
pub mod responses;

use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use std::collections::HashMap;

/// Wraps a byte stream in an SSE decoder that yields raw events.
#[must_use = "a dropped stream drops every event the response carries"]
pub fn sse_events(
    response: reqwest::Response,
) -> BoxStream<'static, neurust_core::Result<SseEvent>> {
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
                    let parsed =
                        parser.as_mut().map_or_else(|| Ok(Vec::new()), |parser| parser.push(&text));
                    match parsed {
                        Ok(events) => Some((
                            events.into_iter().map(Ok).collect::<Vec<_>>(),
                            (bytes, parser, false),
                        )),
                        Err(error) => {
                            parser.take();
                            Some((vec![Err(error)], (bytes, parser, true)))
                        }
                    }
                }
                Some(Err(error)) => Some((vec![Err(error.into())], (bytes, parser, true))),
                None => {
                    let events = parser.take().map(SseParser::finish).unwrap_or_default();
                    let events = events.into_iter().map(Ok).collect::<Vec<_>>();
                    if events.is_empty() { None } else { Some((events, (bytes, None, true))) }
                }
            }
        },
    )
    .flat_map(futures_util::stream::iter)
    .boxed()
}

/// Builds a JSON POST request with provider and session headers applied.
pub fn build_request(
    client: &reqwest::Client,
    url: &str,
    headers: &HashMap<String, String>,
    body: &serde_json::Value,
    session_id: Option<&str>,
) -> neurust_core::Result<reqwest::RequestBuilder> {
    let mut request = client.post(url).header("content-type", "application/json");
    for (key, value) in headers {
        request = request.header(key, value);
    }
    if let Some(session_id) = session_id {
        request = request.header("x-session-id", session_id);
    }
    Ok(request.json(body))
}

const MAX_ERROR_BODY_BYTES: usize = 64 * 1024;

/// Reads a non-2xx response body with a fixed memory bound.
pub async fn error_body(response: reqwest::Response) -> String {
    let mut out = Vec::new();
    let mut response = response;
    while let Ok(Some(chunk)) = response.chunk().await {
        if out.len() + chunk.len() > MAX_ERROR_BODY_BYTES {
            out.extend_from_slice(&chunk[..MAX_ERROR_BODY_BYTES.saturating_sub(out.len())]);
            break;
        }
        out.extend_from_slice(&chunk);
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Converts an HTTP failure into a typed provider error.
pub fn error_from_status(
    status: reqwest::StatusCode,
    retry_after: Option<&reqwest::header::HeaderValue>,
    body: &str,
) -> neurust_core::Error {
    let detail = extract_error_message(body).unwrap_or_else(|| body.chars().take(200).collect());
    let hint = match status.as_u16() {
        401 | 403 => " (check your API key)",
        404 => " (unknown model or endpoint)",
        429 => " (rate limited, try again shortly)",
        500..=599 => " (provider error)",
        _ => "",
    };
    neurust_core::Error::provider_status(
        status.as_u16().to_string(),
        status.as_u16(),
        format!("{detail}{hint}"),
        parse_retry_after(retry_after),
    )
}

/// Parses the unambiguous delta-seconds form of `Retry-After`.
pub fn parse_retry_after(header: Option<&reqwest::header::HeaderValue>) -> Option<u64> {
    header?.to_str().ok()?.trim().parse::<u64>().ok()?.checked_mul(1_000)
}
