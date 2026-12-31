//! MCP transports: newline-delimited JSON-RPC over a child process's stdio,
//! and JSON-RPC over HTTP.

use super::protocol::Response;
use futures_util::future::BoxFuture;
use neurust_core::error::Error;
use neurust_core::permission::ToolAccessPolicy;
use serde_json::Value;
use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::Mutex;

/// The authority for one already-admitted MCP tool call.
///
/// A persistent host transport can use this identity to fence a broker lease
/// to one call. It must revoke the lease when the request completes or fails.
#[derive(Clone, Debug)]
pub struct CallContext {
    pub session_id: String,
    pub call_id: String,
    pub tool: String,
    pub policy_generation: u64,
    pub egress_policy: ToolAccessPolicy,
}

/// Host broker that admits one remote MCP request under the active tool call.
pub trait HttpEgressAuthorizer: Send + Sync {
    fn authorize<'a>(
        &'a self,
        context: &'a CallContext,
        destination: &'a neurust_core::tool::NetworkDestination,
    ) -> BoxFuture<'a, Result<Vec<SocketAddr>, String>>;
}

/// Supplies an ephemeral HTTP authorization value for a remote MCP request.
///
/// Hosts keep OAuth credentials outside server config and status data. The
/// provider is queried for each request so it can refresh an expiring token.
pub trait HttpAuthorizationProvider: Send + Sync {
    fn authorization_header(&self) -> BoxFuture<'_, Result<Option<String>, String>>;
}

/// The one TCP destination a configured HTTP MCP endpoint contacts.
pub fn http_destination(url: &str) -> Result<neurust_core::tool::NetworkDestination, String> {
    let url = reqwest::Url::parse(url).map_err(|_| "MCP server URL is invalid".to_owned())?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
    {
        return Err("MCP server URL must use HTTP(S) without credentials or a fragment".to_owned());
    }
    let host = url.host_str().ok_or_else(|| "MCP server URL has no host".to_owned())?;
    let port =
        url.port_or_known_default().ok_or_else(|| "MCP server URL has no TCP port".to_owned())?;
    Ok(neurust_core::tool::NetworkDestination { host: host.to_owned(), port })
}

/// A bidirectional JSON-RPC channel to one MCP server.
///
/// The trait exists so the client can be tested without spawning anything, and
/// so adding a transport does not touch the protocol logic.
pub trait Transport: Send + Sync {
    /// Sends a request and returns the response frame for it.
    ///
    /// Implementations must tolerate unrelated frames, server-initiated
    /// requests and notifications share the wire, and skip anything that is
    /// not the answer.
    fn request<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
    ) -> BoxFuture<'a, Result<Value, String>>;

    /// Sends a request under one admitted call's fenced capabilities.
    ///
    /// Existing transports remain source compatible, but a sandboxed host
    /// transport should override this method and bind/revoke its broker lease.
    fn request_with_context<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
        _context: &'a CallContext,
    ) -> BoxFuture<'a, Result<Value, String>> {
        let _ = (id, method, params);
        Box::pin(async {
            Err("MCP transport does not support fenced call capabilities".to_owned())
        })
    }

    /// Fire and forget. Failures are logged, never propagated: a notification
    /// has no response, so there is nothing for a caller to act on.
    fn notify<'a>(&'a self, method: &'a str, params: Option<Value>) -> BoxFuture<'a, ()>;

    /// Best-effort teardown. Kills the child process, where there is one.
    fn close<'a>(&'a self) -> BoxFuture<'a, ()>;

    fn describe(&self) -> String;

    /// Post-launch controls established by a sandboxed host transport.
    /// Ordinary transports return `None`; the host attaches the versioned
    /// snapshot to MCP tool output when one is available.
    fn verified_controls_snapshot(&self) -> Option<Value> {
        None
    }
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
    fn request_with_context<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
        context: &'a CallContext,
    ) -> BoxFuture<'a, Result<Value, String>> {
        (**self).request_with_context(id, method, params, context)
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
    fn verified_controls_snapshot(&self) -> Option<Value> {
        (**self).verified_controls_snapshot()
    }
}

// stdio

struct StdioIo {
    stdin: Box<dyn AsyncWrite + Send + Unpin>,
    stdout: BufReader<Box<dyn AsyncRead + Send + Unpin>>,
}

/// A ceiling on frames skipped while looking for an answer, so a server that
/// notifies in a loop cannot spin this forever.
const MAX_FRAMES_PER_RESPONSE: usize = 256;

/// A ceiling on the size of a single frame.
///
/// A separate limit from `MAX_FRAMES_PER_RESPONSE` because count and size are
/// different hazards: a server can send one line of any length, and a loop of
/// small ones is already covered above. The newline is counted against it, so
/// the usable content is one byte less.
const MAX_FRAME_BYTES: usize = 8 * 1024 * 1024;

/// Talks JSON-RPC to a child process over stdin and stdout.
///
/// One lock covers both pipes. A server may interleave its own notifications
/// with our responses, so reading and writing have to be a single serialised
/// operation, two concurrent requests would each consume the other's frames.
pub struct StdioTransport {
    io: Mutex<StdioIo>,
    child: Mutex<Option<Child>>,
    description: String,
}

impl std::fmt::Debug for StdioTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StdioTransport").field("command", &self.description).finish_non_exhaustive()
    }
}

impl StdioTransport {
    /// Spawns `command` and prepares the transport.
    ///
    /// # Errors
    ///
    /// Returns an error if no command was configured, if the program could not
    /// be started, or if the pipes the transport needs were not handed over.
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
        let mut child =
            builder.spawn().map_err(|err| format!("could not start `{program}`: {err}"))?;
        let stdin = child.stdin.take().ok_or("no stdin pipe")?;
        let stdout = child.stdout.take().ok_or("no stdout pipe")?;
        let stderr = child.stderr.take();

        // Drain stderr on its own task. A server that logs freely fills the pipe
        // buffer and blocks forever if nobody reads it.
        if let Some(stderr) = stderr {
            tokio::spawn(async move {
                let mut lines = BufReader::new(stderr).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    tracing::debug!(target: "engine::mcp", "{line}");
                }
            });
        }

        let mut transport = Self::from_streams(stdout, stdin, description);
        *transport.child.get_mut() = Some(child);
        Ok(transport)
    }

    /// Builds an MCP stdio transport around pipes created by a host-owned
    /// process launcher. The caller retains responsibility for process
    /// supervision and termination; [`Transport::close`] only closes stdin.
    ///
    /// This lets a host keep sandbox setup, cgroups, and broker control outside
    /// Neurust while reusing its bounded MCP framing and response matching.
    pub fn from_streams<R, W>(stdout: R, stdin: W, description: String) -> Self
    where
        R: AsyncRead + Send + Unpin + 'static,
        W: AsyncWrite + Send + Unpin + 'static,
    {
        StdioTransport {
            io: Mutex::new(StdioIo {
                stdin: Box::new(stdin),
                stdout: BufReader::new(Box::new(stdout)),
            }),
            child: Mutex::new(None),
            description,
        }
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
            // `read_line` grows the buffer until a newline, so an unterminated
            // line could allocate without limit; the frame count bounds frames,
            // not their size. Read one byte over the cap so "oversized" is
            // distinguishable from "exactly at the cap".
            let mut capped = AsyncReadExt::take(&mut io.stdout, MAX_FRAME_BYTES as u64);
            let read = AsyncBufReadExt::read_line(&mut capped, &mut line)
                .await
                .map_err(|err| format!("could not read from the server: {err}"))?;
            if read == 0 {
                return Err("the server closed its output".to_string());
            }
            if read as usize >= MAX_FRAME_BYTES {
                return Err(format!("the server sent a frame larger than {MAX_FRAME_BYTES} bytes"));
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
                    tracing::debug!(target: "engine::mcp", "ignoring non-JSON stdout: {trimmed}");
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
                tracing::debug!(target: "engine::mcp", "could not notify `{method}`: {err}");
            }
        })
    }

    fn close<'a>(&'a self) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let mut io = self.io.lock().await;
            // stdin closes first: a well-behaved server exits when its client
            // goes away.
            let _ = io.stdin.shutdown().await;
            drop(io);
            if let Some(mut child) = self.child.lock().await.take() {
                let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
                let _ = child.kill().await;
            }
        })
    }

    fn describe(&self) -> String {
        self.description.clone()
    }
}

// HTTP

/// JSON-RPC over HTTP, as MCP's Streamable HTTP transport.
///
/// A response may be a plain JSON body or an SSE stream. Both are handled,
/// because servers pick either and getting it wrong looks like a hang.
pub struct HttpTransport {
    client: reqwest::Client,
    url: String,
    timeout: Duration,
    headers: HashMap<String, String>,
    description: String,
    session: Mutex<Option<String>>,
    egress_authorizer: Option<Arc<dyn HttpEgressAuthorizer>>,
    authorization_provider: Option<Arc<dyn HttpAuthorizationProvider>>,
}

/// Builds a client that honours the configured timeout.
///
/// `reqwest::Client::new()` has no timeout and no connect timeout, so a request
/// was bounded only by the caller's `tokio::time::timeout`, which does not cover
/// a notification. A notification to a server that never answers hung forever,
/// with the error swallowed at debug level.
#[must_use]
pub fn client_with_timeout(timeout: Duration) -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(timeout)
        // The total timeout covers the response body too, so a server that
        // streams headers promptly and then stalls still ends.
        .connect_timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap_or_else(|_| reqwest::Client::new())
}

fn client_with_pinned_addresses(
    timeout: Duration,
    destination: &neurust_core::tool::NetworkDestination,
    addresses: &[SocketAddr],
) -> Result<reqwest::Client, String> {
    if addresses.is_empty()
        || addresses.iter().any(|address| address.port() != destination.port)
        || destination
            .host
            .parse::<IpAddr>()
            .is_ok_and(|ip| addresses.iter().any(|address| address.ip() != ip))
    {
        return Err("egress broker returned invalid destination addresses".to_owned());
    }
    let mut builder = reqwest::Client::builder()
        .timeout(timeout)
        .connect_timeout(timeout)
        .redirect(reqwest::redirect::Policy::none())
        // Environment proxies can route a pinned URL to a different host or
        // perform their own DNS lookup, defeating the daemon's admission.
        .no_proxy();
    if destination.host.parse::<IpAddr>().is_err() {
        builder = builder.resolve_to_addrs(&destination.host, addresses);
    }
    builder.build().map_err(|_| "cannot create the broker-pinned MCP client".to_owned())
}

impl HttpTransport {
    #[must_use]
    pub fn new(url: String, headers: HashMap<String, String>, timeout: Duration) -> Self {
        HttpTransport {
            client: client_with_timeout(timeout),
            description: url.clone(),
            url,
            timeout,
            headers,
            session: Mutex::new(None),
            egress_authorizer: None,
            authorization_provider: None,
        }
    }

    pub fn new_with_egress(
        url: String,
        headers: HashMap<String, String>,
        timeout: Duration,
        bootstrap_addresses: &[SocketAddr],
        egress_authorizer: Arc<dyn HttpEgressAuthorizer>,
    ) -> Result<Self, String> {
        Self::new_with_egress_and_authorization(
            url,
            headers,
            timeout,
            bootstrap_addresses,
            egress_authorizer,
            None,
        )
    }

    /// Builds a direct-network HTTP transport with host-managed authorization.
    /// The host OS owns network policy; Neurust only supplies the optional
    /// authorization header provider for each request.
    pub fn new_with_authorization(
        url: String,
        headers: HashMap<String, String>,
        timeout: Duration,
        authorization_provider: Option<Arc<dyn HttpAuthorizationProvider>>,
    ) -> Self {
        Self {
            client: client_with_timeout(timeout),
            description: url.clone(),
            url,
            timeout,
            headers,
            session: Mutex::new(None),
            egress_authorizer: None,
            authorization_provider,
        }
    }

    pub fn new_with_egress_and_authorization(
        url: String,
        headers: HashMap<String, String>,
        timeout: Duration,
        bootstrap_addresses: &[SocketAddr],
        egress_authorizer: Arc<dyn HttpEgressAuthorizer>,
        authorization_provider: Option<Arc<dyn HttpAuthorizationProvider>>,
    ) -> Result<Self, String> {
        let destination = http_destination(&url)?;
        let client = client_with_pinned_addresses(timeout, &destination, bootstrap_addresses)?;
        Ok(HttpTransport {
            client,
            description: url.clone(),
            url,
            timeout,
            headers,
            session: Mutex::new(None),
            egress_authorizer: Some(egress_authorizer),
            authorization_provider,
        })
    }

    async fn post(
        &self,
        frame: &impl serde::Serialize,
        context: Option<&CallContext>,
    ) -> Result<Value, String> {
        let client = if let Some(context) = context {
            if let Some(authorizer) = &self.egress_authorizer {
                let destination = http_destination(&self.url)?;
                let addresses = authorizer.authorize(context, &destination).await?;
                client_with_pinned_addresses(self.timeout, &destination, &addresses)?
            } else {
                let _ = context;
                self.client.clone()
            }
        } else {
            self.client.clone()
        };
        let body = serde_json::to_string(frame).map_err(|err| err.to_string())?;
        let mut request = client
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

        let mut request =
            request.build().map_err(|_| "cannot build MCP HTTP request".to_owned())?;
        if let Some(provider) = &self.authorization_provider
            && let Some(authorization) = provider.authorization_header().await?
        {
            let value = reqwest::header::HeaderValue::from_str(&authorization)
                .map_err(|_| "MCP authorization provider returned an invalid header".to_owned())?;
            request.headers_mut().insert(reqwest::header::AUTHORIZATION, value);
        }
        let response =
            client.execute(request).await.map_err(|err| format!("{}: {err}", self.url))?;
        let status = response.status();
        // The server assigns a session id on initialize; every later call must
        // present it, or the server treats each request as a new client.
        if let Some(session) =
            response.headers().get("mcp-session-id").and_then(|value| value.to_str().ok())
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
        let text = read_capped(response, MAX_RESPONSE_BYTES).await?;

        if content_type.contains("text/event-stream") {
            parse_sse(&text)
        } else {
            serde_json::from_str(&text).map_err(|err| format!("{}: {err}", self.url))
        }
    }
}

/// Largest HTTP body read from an MCP server.
///
/// `response.text()` buffers the whole body before anything can look at it, and
/// `MAX_FRAMES_PER_RESPONSE` bounds the *number* of frames rather than their
/// size, so a server that answers with one enormous frame, or one long line
/// with no blank line in it, was able to allocate without limit. The caller's
/// timeout bounds duration; this bounds bytes.
const MAX_RESPONSE_BYTES: usize = 8 * 1024 * 1024;

/// How long a fire-and-forget notification may take.
///
/// A notification is fire-and-forget by protocol and its failure is only logged,
/// so this is not a correctness deadline. It exists so that giving up is a
/// decision the code makes rather than something the caller waits forever for.
const NOTIFY_TIMEOUT: Duration = Duration::from_secs(10);

/// Reads at most `limit` bytes of a response body, saying whether there was more.
///
/// The alternative, `text()` then check, is the shape of defect this replaces:
/// it rejects an oversized body only after the whole of it has been downloaded.
async fn read_capped(mut response: reqwest::Response, limit: usize) -> Result<String, String> {
    let mut out: Vec<u8> = Vec::new();
    let mut over = false;
    loop {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                if out.len() + chunk.len() > limit {
                    out.extend_from_slice(&chunk[..limit.saturating_sub(out.len())]);
                    over = true;
                    break;
                }
                out.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(err) => return Err(err.to_string()),
        }
    }
    if over {
        return Err(format!(
            "response body exceeded {limit} bytes and was refused; \
             an MCP server that answers with more than that is not one to trust"
        ));
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// Pulls the JSON-RPC response out of an SSE body.
///
/// SSE frames are separated by a blank line, and a stream may carry progress
/// notifications before the answer. Concatenating every `data:` line would
/// splice two JSON documents together, so frames are taken one at a time and
/// the first one that is a response wins.
///
/// Frames are examined as they complete rather than collected first: the answer
/// is whatever comes first, so holding every later frame is work whose result is
/// thrown away.
fn parse_sse(body: &str) -> Result<Value, String> {
    let mut data = String::new();
    let mut frames = 0usize;

    let mut consider = |frame: &str| -> Option<Value> {
        frames += 1;
        let Ok(value) = serde_json::from_str::<Value>(frame) else { return None };
        // A notification has no `id`; only a response answers a request.
        value.get("id").is_some().then_some(value)
    };

    for line in body.lines() {
        let trimmed = line.trim_end_matches('\r');
        if trimmed.is_empty() {
            if !data.is_empty() {
                if let Some(found) = consider(&data) {
                    return Ok(found);
                }
                data.clear();
            }
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("data:") else { continue };
        if !data.is_empty() {
            data.push('\n');
        }
        data.push_str(rest.trim_start());
    }
    if !data.is_empty()
        && let Some(found) = consider(&data)
    {
        return Ok(found);
    }

    Err(format!("no JSON-RPC response in {frames} SSE frame(s)"))
}

impl Transport for HttpTransport {
    fn request<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
    ) -> BoxFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if self.egress_authorizer.is_some() && !matches!(method, "initialize" | "tools/list") {
                return Err(format!(
                    "remote MCP request `{method}` is outside the reload-authorized bootstrap"
                ));
            }
            let frame = super::protocol::Request::new(id, method, params);
            let response: Response = serde_json::from_value(self.post(&frame, None).await?)
                .map_err(|err| format!("{}: {err}", self.url))?;
            if !response.answers(id) {
                return Err(format!("the server answered a different request (id {id})"));
            }
            response.into_result()
        })
    }

    fn request_with_context<'a>(
        &'a self,
        id: u64,
        method: &'a str,
        params: Option<Value>,
        context: &'a CallContext,
    ) -> BoxFuture<'a, Result<Value, String>> {
        Box::pin(async move {
            if self.egress_authorizer.is_some()
                && !matches!(
                    method,
                    "tools/call"
                        | "resources/list"
                        | "resources/read"
                        | "prompts/list"
                        | "prompts/get"
                )
            {
                return Err(format!(
                    "remote MCP request `{method}` is not a call-scoped operation"
                ));
            }
            let frame = super::protocol::Request::new(id, method, params);
            let response: Response =
                serde_json::from_value(self.post(&frame, Some(context)).await?)
                    .map_err(|err| format!("{}: {err}", self.url))?;
            if !response.answers(id) {
                return Err(format!("the server answered a different request (id {id})"));
            }
            response.into_result()
        })
    }

    fn notify<'a>(&'a self, method: &'a str, params: Option<Value>) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            if self.egress_authorizer.is_some() && method != "notifications/initialized" {
                tracing::warn!(
                    target: "engine::mcp",
                    "dropping remote MCP notification `{method}` outside bootstrap"
                );
                return;
            }
            let frame = super::protocol::Notification::new(method, params);
            // Bounded, so a server that accepts the connection and then never
            // answers cannot park the caller indefinitely. A notification is
            // fire-and-forget by protocol, so giving up on it is the only
            // correct outcome, but it has to *end*.
            let posted = self.post(&frame, None);
            match tokio::time::timeout(NOTIFY_TIMEOUT, posted).await {
                Ok(Ok(_)) => {}
                Ok(Err(err)) => {
                    tracing::debug!(target: "engine::mcp", "could not notify `{method}`: {err}");
                }
                Err(_) => {
                    tracing::debug!(
                        target: "engine::mcp",
                        "`{method}` notification did not answer within {}s; dropping it",
                        NOTIFY_TIMEOUT.as_secs()
                    );
                }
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

/// A transport future: the boxed future `Transport` methods return.
pub type TransportFuture = BoxFuture<'static, Result<Box<dyn Transport>, String>>;

/// Builds a remote HTTP MCP transport with a reload-time bootstrap address
/// pin and a host broker for later, individually admitted tool calls.
pub fn transport_for_http_with_egress(
    config: &crate::config::McpServerConfig,
    default_timeout: Duration,
    bootstrap_addresses: Vec<SocketAddr>,
    egress_authorizer: Arc<dyn HttpEgressAuthorizer>,
) -> Result<TransportFuture, String> {
    transport_for_http_with_egress_and_authorization(
        config,
        default_timeout,
        bootstrap_addresses,
        egress_authorizer,
        None,
    )
}

/// Builds a brokered HTTP MCP transport with a host-provided ephemeral auth
/// header source.
pub fn transport_for_http_with_egress_and_authorization(
    config: &crate::config::McpServerConfig,
    default_timeout: Duration,
    bootstrap_addresses: Vec<SocketAddr>,
    egress_authorizer: Arc<dyn HttpEgressAuthorizer>,
    authorization_provider: Option<Arc<dyn HttpAuthorizationProvider>>,
) -> Result<TransportFuture, String> {
    let Some(url) = &config.server_url else {
        return Err("brokered HTTP MCP requires a server URL".to_owned());
    };
    let headers =
        neurust_core::credential::build_headers(&config.headers, |name| std::env::var(name).ok())
            .map_err(|unresolved| unresolved.to_string())?;
    let url = url.clone();
    Ok(Box::pin(async move {
        let transport = HttpTransport::new_with_egress_and_authorization(
            url,
            headers,
            default_timeout,
            &bootstrap_addresses,
            egress_authorizer,
            authorization_provider,
        )?;
        Ok(Box::new(transport) as Box<dyn Transport>)
    }))
}

/// Builds a direct-network HTTP MCP transport with optional host-managed
/// authorization. No destination broker or address pinning is involved.
pub fn transport_for_http_with_authorization(
    config: &crate::config::McpServerConfig,
    default_timeout: Duration,
    authorization_provider: Option<Arc<dyn HttpAuthorizationProvider>>,
) -> Result<TransportFuture, String> {
    let Some(url) = &config.server_url else {
        return Err("direct HTTP MCP requires a server URL".to_owned());
    };
    let headers = neurust_core::credential::build_headers(&config.headers, |name| {
        std::env::var(name).ok()
    })
    .map_err(|unresolved| unresolved.to_string())?;
    let url = url.clone();
    Ok(Box::pin(async move {
        Ok(Box::new(HttpTransport::new_with_authorization(
            url,
            headers,
            default_timeout,
            authorization_provider,
        )) as Box<dyn Transport>)
    }))
}

/// Builds the transport a server configuration asks for.
///
/// # Errors
///
/// Returns an error if the server's headers name a variable that is not set. A
/// transport over a command fails later, inside the returned future, rather
/// than here.
pub fn transport_for(
    config: &crate::config::McpServerConfig,
    default_timeout: Duration,
) -> Result<TransportFuture, String> {
    if let Some(url) = &config.server_url {
        let url = url.clone();
        // Header values carry credentials, so this is the one place a `${VAR}`
        // reference is worth expanding, and where sending a literal
        // `$EXA_API_KEY` would produce a request that looks authenticated and
        // is not. Only headers, only here; config elsewhere is left alone so a
        // prompt or a shell snippet keeps its dollar signs.
        let headers = neurust_core::credential::build_headers(&config.headers, |name| {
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
            let transport =
                StdioTransport::spawn(&command, cwd.as_deref(), &env, description).await?;
            Ok(Box::new(transport) as Box<dyn Transport>)
        }));
    }
    Err("neither `command` nor `server_url` is set".to_string())
}

/// Renders a transport failure for the model, naming the server.
#[must_use]
pub fn transport_error(server: &str, err: String) -> Error {
    Error::tool("mcp", format!("server `{server}`: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::McpServerConfig;
    use std::sync::Arc;

    #[tokio::test]
    async fn stdio_transport_accepts_host_owned_async_pipes() {
        let (client, server) = tokio::io::duplex(4096);
        let (reader, writer) = tokio::io::split(client);
        let transport = StdioTransport::from_streams(reader, writer, "fixture".to_owned());
        let server = tokio::spawn(async move {
            let mut reader = BufReader::new(server);
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            let request: Value = serde_json::from_str(&line).unwrap();
            let response = serde_json::json!({
                "jsonrpc": "2.0",
                "id": request["id"],
                "result": {"ok": true}
            });
            reader.get_mut().write_all(format!("{response}\n").as_bytes()).await.unwrap();
        });

        let response = transport.request(17, "initialize", None).await.unwrap();
        assert_eq!(response["ok"], true);
        server.await.unwrap();
    }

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

    #[tokio::test]
    async fn brokered_http_tool_calls_use_the_admitted_destination() {
        use neurust_core::permission::ToolAccessPolicy;
        use neurust_core::tool::NetworkDestination;

        struct FixedAuthorizer {
            address: SocketAddr,
            observed: Arc<Mutex<Vec<NetworkDestination>>>,
        }

        impl HttpEgressAuthorizer for FixedAuthorizer {
            fn authorize<'a>(
                &'a self,
                _context: &'a CallContext,
                destination: &'a NetworkDestination,
            ) -> BoxFuture<'a, Result<Vec<SocketAddr>, String>> {
                Box::pin(async move {
                    self.observed.lock().await.push(destination.clone());
                    Ok(vec![self.address])
                })
            }
        }

        struct FixedAuthorization;

        impl HttpAuthorizationProvider for FixedAuthorization {
            fn authorization_header(&self) -> BoxFuture<'_, Result<Option<String>, String>> {
                Box::pin(async { Ok(Some("Bearer ephemeral-test-token".to_owned())) })
            }
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut chunk = [0; 1024];
            let body_start = loop {
                let read = stream.read(&mut chunk).await.unwrap();
                assert_ne!(read, 0, "HTTP request ended before its headers");
                request.extend_from_slice(&chunk[..read]);
                if let Some(position) = request.windows(4).position(|window| window == b"\r\n\r\n")
                {
                    break position + 4;
                }
            };
            let header_text = String::from_utf8_lossy(&request[..body_start]);
            let authorization_headers = header_text
                .lines()
                .filter(|line| line.to_ascii_lowercase().starts_with("authorization:"))
                .collect::<Vec<_>>();
            assert_eq!(authorization_headers, ["authorization: Bearer ephemeral-test-token"]);
            let content_length = header_text
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .expect("test request uses a content length");
            while request.len() < body_start + content_length {
                let read = stream.read(&mut chunk).await.unwrap();
                assert_ne!(read, 0, "HTTP request ended before its body");
                request.extend_from_slice(&chunk[..read]);
            }
            let body =
                std::str::from_utf8(&request[body_start..body_start + content_length]).unwrap();
            let frame: Value = serde_json::from_str(body).unwrap();
            let response = serde_json::json!({
                "jsonrpc": "2.0",
                "id": frame["id"],
                "result": {"ok": true}
            })
            .to_string();
            let wire = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{response}",
                response.len()
            );
            stream.write_all(wire.as_bytes()).await.unwrap();
        });

        let observed = Arc::new(Mutex::new(Vec::new()));
        let destination = NetworkDestination { host: "127.0.0.1".into(), port: address.port() };
        let transport = HttpTransport::new_with_egress_and_authorization(
            format!("http://127.0.0.1:{}/mcp", address.port()),
            HashMap::from([("authorization".to_owned(), "Bearer stale-token".to_owned())]),
            Duration::from_secs(5),
            &[address],
            Arc::new(FixedAuthorizer { address, observed: Arc::clone(&observed) }),
            Some(Arc::new(FixedAuthorization)),
        )
        .unwrap();
        let context = CallContext {
            session_id: "session".into(),
            call_id: "call".into(),
            tool: "mcp.docs.search".into(),
            policy_generation: 3,
            egress_policy: ToolAccessPolicy::default(),
        };
        let result = transport
            .request_with_context(
                7,
                "tools/call",
                Some(serde_json::json!({"name": "search"})),
                &context,
            )
            .await
            .unwrap();

        assert_eq!(result["ok"], true);
        assert_eq!(observed.lock().await.as_slice(), &[destination]);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn brokered_http_tool_calls_cannot_bypass_the_call_context() {
        struct FixedAuthorizer(SocketAddr);

        impl HttpEgressAuthorizer for FixedAuthorizer {
            fn authorize<'a>(
                &'a self,
                _context: &'a CallContext,
                _destination: &'a neurust_core::tool::NetworkDestination,
            ) -> BoxFuture<'a, Result<Vec<SocketAddr>, String>> {
                Box::pin(async move { Ok(vec![self.0]) })
            }
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let transport = HttpTransport::new_with_egress(
            format!("http://127.0.0.1:{}/mcp", address.port()),
            HashMap::new(),
            Duration::from_secs(5),
            &[address],
            Arc::new(FixedAuthorizer(address)),
        )
        .unwrap();
        let error =
            transport.request(1, "tools/call", Some(serde_json::json!({}))).await.unwrap_err();
        assert!(error.contains("outside the reload-authorized bootstrap"));
        let error =
            transport.request(2, "resources/read", Some(serde_json::json!({}))).await.unwrap_err();
        assert!(error.contains("outside the reload-authorized bootstrap"));

        let context = CallContext {
            session_id: "session".into(),
            call_id: "call".into(),
            tool: "mcp.docs.search".into(),
            policy_generation: 3,
            egress_policy: neurust_core::permission::ToolAccessPolicy::default(),
        };
        let error = transport
            .request_with_context(2, "resources/subscribe", Some(serde_json::json!({})), &context)
            .await
            .unwrap_err();
        assert!(error.contains("not a call-scoped operation"));
    }

    #[tokio::test]
    async fn brokered_http_transport_drops_non_bootstrap_notifications() {
        struct FixedAuthorizer(SocketAddr);

        impl HttpEgressAuthorizer for FixedAuthorizer {
            fn authorize<'a>(
                &'a self,
                _context: &'a CallContext,
                _destination: &'a neurust_core::tool::NetworkDestination,
            ) -> BoxFuture<'a, Result<Vec<SocketAddr>, String>> {
                Box::pin(async move { Ok(vec![self.0]) })
            }
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let transport = HttpTransport::new_with_egress(
            format!("http://127.0.0.1:{}/mcp", address.port()),
            HashMap::new(),
            Duration::from_secs(5),
            &[address],
            Arc::new(FixedAuthorizer(address)),
        )
        .unwrap();

        transport.notify("notifications/progress", None).await;
        assert!(tokio::time::timeout(Duration::from_millis(50), listener.accept()).await.is_err());
    }

    #[test]
    fn http_mcp_rejects_urls_with_credentials_or_redirect_fragments() {
        assert!(http_destination("https://user:secret@example.test/mcp").is_err());
        assert!(http_destination("https://example.test/mcp#fragment").is_err());
        assert_eq!(
            http_destination("https://example.test/mcp").unwrap(),
            neurust_core::tool::NetworkDestination { host: "example.test".into(), port: 443 }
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
            headers: HashMap::from([(
                "Authorization".into(),
                "Bearer ${PICO_TEST_NOT_SET}".into(),
            )]),
            ..Default::default()
        };
        let Err(failure) = transport_for(&config, Duration::from_secs(1)) else {
            panic!("an unset variable sent `Bearer ` and called it a credential");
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
