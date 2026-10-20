//! `webfetch` against a real socket.
//!
//! The unit tests in `webfetch.rs` cover the rendering and the decisions. This
//! covers the part they cannot: what actually arrives on the wire, and what the
//! tool does with a response that is not a well-behaved HTML page.
//!
//! Every failure this is written against was live at some point. The page
//! served here is deliberately awkward — relative links, a big body, a wrong
//! content type, a bot check — because a well-behaved page is the case where
//! nothing has ever gone wrong.

use picogent_engine::agent::Agent;
use picogent_engine::tool::{Tool, ToolContext, ToolOutput};
use serde_json::json;
use std::path::PathBuf;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

const PAGE: &str = r#"<html><head><title>Guide</title></head><body>
<h1>Installing</h1>
<p>Read <a href="/docs/next">the next page</a> or <a href="https://other.example/x">the other site</a>.</p>
<pre><code>cargo build --release</code></pre>
</body></html>"#;

fn context() -> ToolContext {
    ToolContext {
        identity: std::sync::Arc::new(picogent_engine::identity::Identity::anonymous()),
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        session_id: "ses_1".into(),
        message_id: "msg_1".into(),
        call_id: "call_1".into(),
        agent: Agent::fallback(),
        cwd: PathBuf::from("."),
        workspace_root: PathBuf::from("."),
        bus: picogent_engine::Bus::new(8),
        permissions: None,
    }
}

async fn fetch(_url: &str, input: serde_json::Value) -> Result<ToolOutput, String> {
    let tool = picogent_engine::tool::webfetch::WebFetchTool::default();
    tool.execute(&context(), input).await.map_err(|err| err.to_string())
}

/// Serves one canned response, repeatedly, until the test is over.
async fn serve(status: &str, headers: &str, body: &str) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let status = status.to_string();
    let headers = headers.to_string();
    let body = body.to_string();
    let handle = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut sink = [0u8; 8192];
            // Read the request before replying. Replying after the headers alone
            // causes an RST, which surfaces as a transport error and makes the
            // test fail for a reason that has nothing to do with what it checks.
            let _ = stream.read(&mut sink).await;
            let response = format!(
                "HTTP/1.1 {status}\r\n{headers}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.ok();
            stream.flush().await.ok();
        }
    });
    (format!("http://127.0.0.1:{port}/"), handle)
}

/// The end-to-end claim: a real page comes back with its links intact and
/// absolute. Without resolution the model gets `/docs/next` and cannot follow it.
#[tokio::test]
async fn a_page_arrives_with_followable_links() {
    let (base, _server) = serve("200 OK", "content-type: text/html\r\n", PAGE).await;
    let out = fetch(&base, json!({ "url": base })).await.expect("fetch");

    assert!(out.text.contains("[the next page]"), "the link text is gone:\n{}", out.text);
    assert!(
        out.text.contains(&format!("{base}docs/next")),
        "the relative link was not resolved:\n{}",
        out.text
    );
    assert!(
        out.text.contains("https://other.example/x"),
        "an absolute link was rewritten:\n{}",
        out.text
    );
    assert!(out.text.contains("# Installing"), "the heading is gone:\n{}", out.text);
    assert!(out.text.contains("cargo build --release"), "the code block is gone:\n{}", out.text);
}

/// The title has to come through — it is the one thing on the page that says
/// which document this is.
#[tokio::test]
async fn the_title_is_included() {
    let (base, _server) = serve("200 OK", "content-type: text/html\r\n", PAGE).await;
    let out = fetch(&base, json!({ "url": base })).await.expect("fetch");
    assert!(out.text.contains("# Guide"), "{}", out.text);
}

/// A body over the limit must be cut and say so. The previous version rejected
/// it outright — having already downloaded all of it, because the length check
/// ran after `response.bytes()`.
#[tokio::test]
async fn an_oversized_body_is_truncated_rather_than_downloaded_whole() {
    let big = "word ".repeat(2 * 1024 * 1024);
    let (base, _server) = serve("200 OK", "content-type: text/plain\r\n", &big).await;
    let out = fetch(&base, json!({ "url": base, "format": "text" })).await.expect("fetch");

    assert!(
        out.metadata["truncated"].as_bool().unwrap_or(false),
        "a {}-byte body was reported as complete",
        big.len()
    );
    assert!(
        out.text.contains("truncated"),
        "a truncated body does not say it was truncated:\n{}",
        &out.text[out.text.len().saturating_sub(80)..]
    );
}

/// Handing back lossy-decoded bytes is a page of replacement characters that
/// reads like content.
#[tokio::test]
async fn a_binary_response_is_refused_and_named() {
    let (base, _server) = serve("200 OK", "content-type: image/png\r\n", "not really a png").await;
    let err = fetch(&base, json!({ "url": base })).await.unwrap_err();
    assert!(err.contains("image/png"), "the type is not in the error: {err}");
}

/// A bot check and a missing page share a status code. Reporting the number
/// alone sends the model to retry a fetch that cannot succeed.
#[tokio::test]
async fn a_bot_check_is_not_reported_as_a_bare_403() {
    let (base, _server) = serve(
        "403 Forbidden",
        "content-type: text/html\r\ncf-mitigated: challenge\r\n",
        "<html><body>Just a moment...</body></html>",
    )
    .await;
    let err = fetch(&base, json!({ "url": base })).await.unwrap_err();
    assert!(err.contains("Cloudflare"), "{err}");
}

/// The format asked for has to reach the server, or it picks — and it picks HTML.
#[tokio::test]
async fn the_requested_format_reaches_the_server() {
    // A server that honours negotiation: markdown for `markdown`, raw for
    // `html`. If the header never arrives it cannot tell which was asked for.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&seen);
    let server = tokio::spawn(async move {
        while let Ok((mut stream, _)) = listener.accept().await {
            let mut sink = [0u8; 8192];
            let read = stream.read(&mut sink).await.unwrap_or(0);
            let request = String::from_utf8_lossy(&sink[..read]).to_ascii_lowercase();
            let wanted_text = request.contains("text/plain;q=1.0");
            recorder.lock().await.push(request);
            let body = if wanted_text { "PLAIN" } else { "MARKDOWN" };
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.ok();
            stream.flush().await.ok();
        }
    });
    let base = format!("http://127.0.0.1:{port}/");

    let markdown = fetch(&base, json!({ "url": base, "format": "markdown" })).await.expect("fetch");
    let text = fetch(&base, json!({ "url": base, "format": "text" })).await.expect("fetch");

    assert_eq!(markdown.text.trim(), "MARKDOWN", "the server could not tell markdown from text");
    assert_eq!(text.text.trim(), "PLAIN", "the server could not tell text from markdown");
    assert!(
        seen.lock().await.iter().any(|r| r.contains("accept-language")),
        "no accept-language reached the server; a page in the wrong language is unreadable"
    );
    server.abort();
}

#[tokio::test]
async fn a_missing_page_reports_its_status() {
    let (base, _server) =
        serve("404 Not Found", "content-type: text/html\r\n", "<p>gone</p>").await;
    let err = fetch(&base, json!({ "url": base })).await.unwrap_err();
    assert!(err.contains("404"), "{err}");
}

/// A non-HTTP scheme is refused before any socket is opened.
#[tokio::test]
async fn a_non_http_url_is_refused() {
    let err = fetch(&context().cwd.to_string_lossy(), json!({ "url": "file:///etc/passwd" }))
        .await
        .unwrap_err();
    assert!(err.contains("unsupported URL"), "{err}");
}

use std::sync::Arc;
use tokio::sync::Mutex;
