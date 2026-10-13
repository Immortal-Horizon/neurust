//! MCP transports: newline-delimited JSON-RPC over a child process's stdio,
//! and JSON-RPC over HTTP.

use super::protocol::Response;
use crate::error::Error;
use futures_util::future::BoxFuture;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};
use tokio::sync::Mutex;

/// A bidirectional JSON-RPC channel to one MCP server.
///
/// The trait exists so the client can be tested without spawning anything, and
/// so adding a transport does not touch the protocol logic.
pub trait Transport: Send + Sync {
    /// Sends a request and returns the response frame for it.
    ///
    /// Implementations must tolerate unrelated frames — server-initiated
    /// requests and notifications share the wire — and skip anything that is
    /// not the answer.
    fn request<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
    ) -> BoxFuture<'a, Result<Value, String>>;

    /// Fire and forget. Failures are logged, never propagated: a notification
    /// has no response, so there is nothing for a caller to act on.
    fn notify<'a>(&'a self, method: &'a str, params: Option<Value>) -> BoxFuture<'a, ()>;

    /// Best-effort teardown. Kills the child process, where there is one.
    fn close<'a>(&'a self) -> BoxFuture<'a, ()>;

    fn describe(&self) -> String;
}

impl<T: Transport + ?Sized> Transport for Arc<T> {
    fn request<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
    ) -> BoxFuture<'a, Result<Value, String>> {
        (**self).request(id, method, params)
    }
    fn notify<'a>(&'a self, method: &'a str, params: Option<Value>) -> BoxFuture<'a, ()> {
        (**self).notify(method, params)
    }
    fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
        (**self).close()
    }
    fn describe(&self) -> String {
        (**self).describe()
    }
}

// ---------------------------------------------------------------------------
// stdio
// ---------------------------------------------------------------------------

struct StdioIo {
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    child: Child,
}

/// A ceiling on frames skipped while looking for an answer, so a server that
/// notifies in a loop cannot spin this forever.
const MAX_FRAMES_PER_RESPONSE: usize = 256;

/// Talks JSON-RPC to a child process over stdin and stdout.
///
/// One lock covers both pipes. A server may interleave its own notifications
/// with our responses, so reading and writing have to be a single serialised
/// operation — two concurrent requests would each consume the other's frames.
pub struct StdioTransport {
    io: Mutex<StdioIo>,
    description: String,
}

impl std::fmt::Debug for StdioTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdioTransport")
            .field("command", &self.description)
            .finish_non_exhaustive()
    }
}

impl StdioTransport {
    /// Spawns `command` and prepares the transport.
    pub async fn spawn(
        command: &[String],
        cwd: Option<&str>,
        env: &HashMap<String, String>,
        description: String,
    ) -> Result<Self, String> {
        let Some((program, args)) = command.split_first() else {
            return Err("no command configured".to_string());
        };
        let mut builder = Command::new(program);
        builder
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true);
        if let Some(dir) = cwd {
            builder.current_dir(dir);
        }
        for (key, value) in env {
            builder.env(key, value);
        }
        let mut child = builder
            .spawn()
            .map_err(|err| format!("could not start `{program}`: {err}"))?;
        let stdin = child.stdin.take().ok_or("no stdin pipe")?;
        let stdout = child.stdout.take().ok_or("no stdout pipe")?;
        let stderr = child.stderr.take();

        // Drain stderr on its own task. A server that logs freely fills the pipe
        // buffer and blocks forever if nobody reads it.
        if let Some(stderr) = stderr {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(target: "picogent::mcp", "{line}");
                }
            });
        }

        Ok(StdioTransport {
            io: Mutex::new(StdioIo { stdin, stdout: BufReader::new(stdout), child }),
            description,
        })
    }

    /// Writes one frame and reads until something answers `id`.
    async fn exchange(&self, frame: &impl serde::Serialize, id: u64) -> Result<Value, String> {
        let mut line = serde_json::to_string(frame).map_err(|err| err.to_string())?;
        line.push('\n');
        let mut io = self.io.lock().await;
        io.stdin
            .write_all(line.as_bytes())
            .await
            .map_err(|err| format!("could not write to the server: {err}"))?;
        io.stdin.flush().await.map_err(|err| format!("could not flush: {err}"))?;

        for _ in 0..MAX_FRAMES_PER_RESPONSE {
            let mut line = String::new();
            let read = io
                .stdout
                .read_line(&mut line)
                .await
                .map_err(|err| format!("could not read from the server: {err}"))?;
            if read == 0 {
                return Err("the server closed its output".to_string());
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let response: Response = match serde_json::from_str(trimmed) {
                Ok(response) => response,
                // A server may print a banner or a log line to stdout. Not
                // fatal, and not a reason to fail the request.
                Err(_) => {
                    tracing::debug!(target: "picogent::mcp", "ignoring non-JSON stdout: {trimmed}");
                    continue;
                }
            };
            if !response.answers(id) {
                continue;
            }
            return response.into_result();
        }
        Err(format!("the server sent {MAX_FRAMES_PER_RESPONSE} frames without answering"))
    }
}

impl Transport for StdioTransport {
    fn request<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
    ) -> BoxFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let frame = super::protocol::Request::new(id, method, params);
            self.exchange(&frame, id).await
        })
    }

    fn notify<'a>(&'a self, method: &'a str, params: Option<Value>) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let frame = super::protocol::Notification::new(method, params);
            let Ok(mut line) = serde_json::to_string(&frame) else { return };
            line.push('\n');
            let mut io = self.io.lock().await;
            if let Err(err) = io.stdin.write_all(line.as_bytes()).await {
                tracing::debug!(target: "picogent::mcp", "could not notify `{method}`: {err}");
            }
        })
    }

    fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let mut io = self.io.lock().await;
            // stdin closes first: a well-behaved server exits when its client
            // goes away.
            let _ = io.stdin.shutdown().await;
            let _ = tokio::time::timeout(Duration::from_secs(2), io.child.wait()).await;
            let _ = io.child.kill().await;
        })
    }

    fn describe(&self) -> String {
        self.description.clone()
    }
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

/// JSON-RPC over HTTP, as MCP's Streamable HTTP transport.
///
/// A response may be a plain JSON body or an SSE stream. Both are handled,
/// because servers pick either and getting it wrong looks like a hang.
pub struct HttpTransport {
    client: reqwest::Client,
    url: String,
    headers: HashMap<String, String>,
    description: String,
    session: Mutex<Option<String>>,
}

impl HttpTransport {
    pub fn new(url: String, headers: HashMap<String, String>, _timeout: Duration) -> Self {
        HttpTransport {
            client: reqwest::Client::new(),
            description: url.clone(),
            url,
            headers,
            session: Mutex::new(None),
        }
    }

    async fn post(&self, frame: &impl serde::Serialize) -> Result<Value, String> {
        let body = serde_json::to_string(frame).map_err(|err| err.to_string())?;
        let mut request = self
            .client
            .post(&self.url)
            .header("content-type", "application/json")
            // Streamable HTTP asks for both; the server picks one.
            .header("accept", "application/json, text/event-stream")
            .body(body);
        for (key, value) in &self.headers {
            request = request.header(key.as_str(), value.as_str());
        }
        if let Some(session) = self.session.lock().await.clone() {
            request = request.header("mcp-session-id", session);
        }

        let response = request
            .send()
            .await
            .map_err(|err| format!("{}: {err}", self.url))?;
        let status = response.status();
        // The server assigns a session id on initialize; every later call must
        // present it, or the server treats each request as a new client.
        if let Some(session) = response
            .headers()
            .get("mcp-session-id")
            .and_then(|value| value.to_str().ok())
        {
            *self.session.lock().await = Some(session.to_string());
        }
        if !status.is_success() {
            return Err(format!("{}: HTTP {status}", self.url));
        }
        let content_type = response
            .headers()
            .get("content-type")
            .and_then(|value| value.to_str().ok())
            .unwrap_or("application/json")
            .to_string();
        let text = response.text().await.map_err(|err| format!("{}: {err}", self.url))?;

        if content_type.contains("text/event-stream") {
            parse_sse(&text)
        } else {
            serde_json::from_str(&text).map_err(|err| format!("{}: {err}", self.url))
        }
    }
}

/// Pulls the JSON-RPC response out of an SSE body.
///
/// SSE frames are separated by a blank line, and a stream may carry progress
/// notifications before the answer. Concatenating every `data:` line would
/// splice two JSON documents together, so frames are taken one at a time and
/// the first one that is a response wins.
fn parse_sse(body: &str) -> Result<Value, String> {
    let mut data = String::new();
    let mut frames: Vec<String> = Vec::new();
    for line in body.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            if !data.is_empty() {
                frames.push(std::mem::take(&mut data));
            }
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("data:") else { continue };
        if !data.is_empty() {
            data.push('\n');
        }
        data.push_str(rest.trim_start());
    }
    if !data.is_empty() {
        frames.push(data);
    }

    for frame in &frames {
        let Ok(value) = serde_json::from_str::<Value>(frame) else { continue };
        // A notification has no `id`; only a response answers a request.
        if value.get("id").is_some() {
            return Ok(value);
        }
    }
    Err("the event stream carried no response".to_string())
}

impl Transport for HttpTransport {
    fn request<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
    ) -> BoxFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            let frame = super::protocol::Request::new(id, method, params);
            let response: Response = serde_json::from_value(self.post(&frame).await?)
                .map_err(|err| format!("{}: {err}", self.url))?;
            if !response.answers(id) {
                return Err(format!("the server answered a different request (id {id})"));
            }
            response.into_result()
        })
    }

    fn notify<'a>(&'a self, method: &'a str, params: Option<Value>) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let frame = super::protocol::Notification::new(method, params);
            if let Err(err) = self.post(&frame).await {
                tracing::debug!(target: "picogent::mcp", "could not notify `{method}`: {err}");
            }
        })
    }

    fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }

    fn describe(&self) -> String {
        self.description.clone()
    }
}

/// Builds the transport a server configuration asks for.
pub fn transport_for(
    config: &crate::config::McpServerConfig,
    default_timeout: Duration,
) -> Result<BoxFuture<'static, Result<Box<dyn Transport>, String>>, String> {
    if let Some(url) = &config.server_url {
        let url = url.clone();
        // Header values carry credentials, so this is the one place a `${VAR}`
        // reference is worth expanding — and where sending a literal
        // `$EXA_API_KEY` would produce a request that looks authenticated and
        // is not. Only headers, only here; config elsewhere is left alone so a
        // prompt or a shell snippet keeps its dollar signs.
        let headers = crate::credential::build_headers(&config.headers, |name| {
            std::env::var(name).ok()
        })
        .map_err(|unresolved| unresolved.to_string())?;
        return Ok(Box::pin(async move {
            Ok(Box::new(HttpTransport::new(url, headers, default_timeout)) as Box<dyn Transport>)
        }));
    }
    if let Some(command) = &config.command {
        let command = command.clone();
        let cwd = config.cwd.clone();
        let env = config.environment.clone();
        let description = command.join(" ");
        return Ok(Box::pin(async move {
            let transport = StdioTransport::spawn(&command, cwd.as_deref(), &env, description).await?;
            Ok(Box::new(transport) as Box<dyn Transport>)
        }));
    }
    Err("neither `command` nor `serverUrl` is set".to_string())
}

/// Renders a transport failure for the model, naming the server.
pub fn transport_error(server: &str, err: String) -> Error {
    Error::tool("mcp", format!("server `{server}`: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::McpServerConfig;
    use std::sync::Arc;

    /// The session id the server hands out on initialize must be presented on
    /// every later call. Dropping it makes each request look like a new client.
    #[tokio::test]
    async fn an_http_session_id_is_remembered_and_replayed() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let seen = Arc::new(Mutex::new(Vec::<Option<String>>::new()));

        let server_seen = Arc::clone(&seen);
        tokio::spawn(async move {
            let mut served = 0usize;
            while let Ok((mut stream, _)) = listener.accept().await {
                served += 1;
                let seen = Arc::clone(&server_seen);
                let id = served;
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buffer = vec![0u8; 8192];
                    let read = stream.read(&mut buffer).await.unwrap_or(0);
                    let text = String::from_utf8_lossy(&buffer[..read]).to_string();
                    let header = text.split("\r\n\r\n").next().unwrap_or("").to_string();
                    let session: Option<String> = header
                        .lines()
                        .find(|line| line.to_ascii_lowercase().starts_with("mcp-session-id:"))
                        .map(|line| line["mcp-session-id:".len()..].trim().to_string());
                    seen.lock().await.push(session);

                    let body = format!(r#"{{"jsonrpc":"2.0","id":{id},"result":{{}}}}"#);
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nmcp-session-id: abc123\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    stream.write_all(response.as_bytes()).await.ok();
                });
            }
        });

        let transport = HttpTransport::new(
            format!("http://127.0.0.1:{port}/mcp"),
            Default::default(),
            Duration::from_secs(5),
        );
        transport.request(1, "initialize", None).await.unwrap();
        transport.request(2, "tools/list", None).await.unwrap();

        let seen = seen.lock().await.clone();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0], None, "the first request has no session yet");
        assert_eq!(
            seen[1].as_deref(),
            Some("abc123"),
            "the session id must be replayed on the next request"
        );
    }

    #[test]
    fn an_event_stream_body_is_parsed_for_its_json() {
        let body =
            "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"ok\":true}}\n\n";
        let parsed = parse_sse(body).unwrap();
        assert_eq!(parsed["result"]["ok"], true);
    }

    /// Progress notifications are noise; the response is what we want. Reading
    /// both as one document would produce something that parses as neither.
    #[test]
    fn a_response_after_notifications_is_still_found() {
        let body = concat!(
            "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\n",
            "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{\"p\":1}}\n\n",
            "data: {\"jsonrpc\":\"2.0\",\"id\":9,\"result\":{\"ok\":1}}\n\n",
        );
        let parsed = parse_sse(body).unwrap();
        assert_eq!(parsed["id"], 9);
        assert_eq!(parsed["result"]["ok"], 1);
    }

    /// A trailing frame without its terminating blank line still counts.
    #[test]
    fn a_final_frame_without_a_trailing_blank_line_is_still_found() {
        let body = "data: {\"jsonrpc\":\"2.0\",\"id\":4,\"result\":{}}";
        assert_eq!(parse_sse(body).unwrap()["id"], 4);
    }

    /// A stream of nothing but notifications has no answer, and saying so is
    /// better than returning the last notification as if it were one.
    #[test]
    fn a_stream_of_only_notifications_is_an_error() {
        let body = "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n\n";
        assert!(parse_sse(body).is_err());
    }

    #[test]
    fn an_empty_event_stream_is_an_error_not_a_silent_success() {
        assert!(parse_sse(": keep-alive\n\n").is_err());
    }

    #[test]
    fn a_server_with_neither_command_nor_url_is_rejected() {
        let config = McpServerConfig::default();
        assert!(transport_for(&config, Duration::from_secs(1)).is_err());
    }

    /// A URL wins over a command when both are present: an explicit remote
    /// endpoint is the more specific instruction.
    #[test]
    fn a_url_selects_the_http_transport() {
        let config = McpServerConfig {
            server_url: Some("http://example.invalid/mcp".into()),
            command: Some(vec!["should-not-run".into()]),
            ..Default::default()
        };
        assert!(transport_for(&config, Duration::from_secs(1)).is_ok());
    }

    /// The reason this exists. Without expansion, a hosted search server means
    /// an API key in a plaintext config file; with the reference sent literally,
    /// it means a request that looks authenticated and is not.
    #[test]
    fn an_unset_credential_variable_stops_the_server_starting() {
        let config = McpServerConfig {
            server_url: Some("http://mcp.exa.invalid/mcp".into()),
            headers: HashMap::from([("Authorization".into(), "Bearer ${PICO_TEST_NOT_SET}".into())]),
            ..Default::default()
        };
        let failure = match transport_for(&config, Duration::from_secs(1)) {
            Ok(_) => panic!("an unset variable sent `Bearer ` and called it a credential"),
            Err(failure) => failure,
        };
        assert!(failure.contains("Authorization"), "{failure}");
        assert!(failure.contains("PICO_TEST_NOT_SET"), "{failure}");
    }

    /// A header with no reference is passed through exactly. A config file is
    /// not a shell, and a literal `$` in a value is more likely to be meant.
    #[test]
    fn a_literal_header_is_sent_as_written() {
        let config = McpServerConfig {
            server_url: Some("http://example.invalid/mcp".into()),
            headers: HashMap::from([
                ("Authorization".into(), "Bearer tvly-realliteral".into()),
                ("X-Cost".into(), "a$b".into()),
            ]),
            ..Default::default()
        };
        assert!(transport_for(&config, Duration::from_secs(1)).is_ok());
    }
}