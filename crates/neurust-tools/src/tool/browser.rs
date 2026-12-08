//! Stateful, session-scoped control of a private headless Chromium instance.
//! The worker owns the browser profile and tab IDs. CDP access is limited to a
//! private CDP transport (inherited pipes on Windows, loopback WebSocket on
//! Unix), while page egress goes through the per-call broker. All tabs are
//! frozen before a new call receives egress and again before the worker returns.

use super::{Tool, ToolContext, ToolOutput, object_schema};
use futures_util::future::BoxFuture;
#[cfg(not(windows))]
use futures_util::{SinkExt, StreamExt};
use neurust::error::{Error, Result};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;
#[cfg(windows)]
use tokio::io::AsyncBufReadExt;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command};
#[cfg(not(windows))]
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
#[cfg(not(windows))]
use tokio_tungstenite::tungstenite::http::header::{HeaderName, HeaderValue};
#[cfg(not(windows))]
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
#[cfg(not(windows))]
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, connect_async_with_config};

const DEFAULT_TIMEOUT_MS: u64 = 45_000;
const MAX_DOM_BYTES: usize = 4 * 1024 * 1024;
/// Chromium is chatty on stderr for ordinary reasons and only three lines are
/// ever reported, so this is generously above any real use while still
/// refusing to let a wedged renderer allocate without limit. `take` keeps the
/// *head*, so the three reported lines are the first ones rather than the last;
/// that is the trade for bounding the read, and for D-Bus/GPU noise the first
/// lines are the more useful half anyway.
const MAX_STDERR_BYTES: usize = 256 * 1024;
const MAX_TEXT_BYTES: usize = 256 * 1024;
const CDP_MAX_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
const MAX_INTERCEPTED_REQUEST_BYTES: usize = 1024 * 1024;
const MAX_INTERCEPTED_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
#[cfg(not(windows))]
const CDP_CONTROLLER_ORIGIN: &str = "http://agent.invalid";

fn worker_output_prefix(rendered: &str) -> (String, bool) {
    let limit = MAX_TEXT_BYTES - 16 * 1024;
    let mut end = rendered.len().min(limit);
    while !rendered.is_char_boundary(end) {
        end -= 1;
    }
    (rendered[..end].to_string(), end < rendered.len())
}

fn worker_args(profile: &str, proxy: &str) -> Vec<String> {
    let mut args = build_args(profile);
    args.push(format!("--proxy-server={proxy}"));
    // Do not let pages bypass the daemon broker for loopback destinations;
    // this also keeps page content away from Chromium's debugging listener.
    args.push("--proxy-bypass-list=<-loopback>".into());
    // Chromium otherwise performs speculative/local DNS lookups even though
    // URL loads use SOCKS5. The broker resolves hostnames on the daemon.
    args.push("--host-resolver-rules=MAP * ~NOTFOUND".into());
    args
}

/// Chromium-family binaries, in preference order.
///
/// Covers the browsers that are actually installed on the machines people run
/// coding agents on: Chrome, Edge, Brave, and their dev channels.
const CANDIDATES: &[(&str, &[&str])] = &[
    (
        "chrome",
        &[
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/usr/bin/google-chrome",
            "/usr/bin/chromium",
            "/usr/bin/chromium-browser",
        ],
    ),
    (
        "edge",
        &[
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/usr/bin/microsoft-edge",
        ],
    ),
    (
        "brave",
        &[
            r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/usr/bin/brave-browser",
        ],
    ),
];

/// Finds a usable browser, or explains that there is none.
fn find_browser() -> Result<(String, PathBuf)> {
    for (name, paths) in CANDIDATES {
        for path in paths.iter() {
            let candidate = PathBuf::from(path);
            if candidate.is_file() {
                return Ok(((*name).to_string(), candidate));
            }
        }
    }
    // A `chrome` or `chromium` on PATH is the remaining chance.
    for name in ["chrome", "chromium", "google-chrome", "microsoft-edge", "brave-browser"] {
        if let Some(path) = lookup(name) {
            return Ok((name.to_string(), path));
        }
    }
    Err(no_browser())
}

fn no_browser() -> Error {
    Error::tool(
        "browser",
        "no Chromium-family browser found, so no page can be rendered. \
         `browser` needs one to execute JavaScript and will not fall back to \
         fetching raw HTML — use `webfetch` for that. \
         Install Chrome, Edge or Brave and try again.",
    )
}

fn lookup(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|dir| dir.join(name)).find(|candidate| candidate.is_file())
}

/// A safe profile-name component derived from the host-assigned session ID.
fn profile_name(session_id: &str) -> String {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(session_id.as_bytes());
    digest[..8].iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The persistent Chromium process arguments, without a page URL. Browser tabs
/// are created and navigated only through the worker's bounded CDP client.
#[must_use]
pub fn build_args(profile: &str) -> Vec<String> {
    let args = vec![
        "--headless".into(),
        // A renderer in a terminal has no GPU, and asking for one only produces
        // noise on stderr.
        "--disable-gpu".into(),
        // Never touch the user's real profile: this is a render, not a session.
        "--no-first-run".into(),
        "--no-default-browser-check".into(),
        "--no-startup-window".into(),
        format!("--user-data-dir={profile}"),
    ];
    #[cfg(not(windows))]
    {
        let mut args = args;
        args.extend([
            "--remote-debugging-address=127.0.0.1".into(),
            "--remote-debugging-port=0".into(),
            format!("--remote-allow-origins={CDP_CONTROLLER_ORIGIN}"),
        ]);
        args
    }
    #[cfg(windows)]
    args
}

#[derive(Clone, Default)]
pub struct BrowserTool {
    /// Default wall-clock wait when the model passes no `timeout`.
    ///
    /// Zero means "the constant", so `BrowserTool::default()` and a registry
    /// built without config behave identically.
    timeout_ms: u64,
    /// Set only by the sandbox worker runtime so Chromium cannot open direct
    /// network sockets from the isolated namespace.
    proxy: Option<String>,
    /// Present only for hosts that route each intercepted browser request
    /// through a private daemon broker stream instead of a worker-local proxy.
    worker_egress: Option<crate::worker_http::WorkerFetchEgress>,
    /// Shared only by clones of this session's worker tool.
    controller: std::sync::Arc<tokio::sync::Mutex<Option<BrowserController>>>,
}

impl BrowserTool {
    #[must_use]
    pub fn new(timeout_ms: u64) -> Self {
        BrowserTool { timeout_ms, ..Default::default() }
    }

    /// Require Chromium to use the worker's daemon-backed SOCKS listener.
    #[must_use]
    pub fn with_worker_proxy(mut self, proxy: impl Into<String>) -> Self {
        self.proxy = Some(proxy.into());
        self
    }

    /// Require CDP interception and one host-brokered stream per HTTP request.
    #[must_use]
    pub(crate) fn with_worker_egress(
        mut self,
        egress: crate::worker_http::WorkerFetchEgress,
    ) -> Self {
        self.worker_egress = Some(egress);
        self
    }

    #[cfg(unix)]
    pub(crate) async fn freeze_tabs(&self) -> Result<()> {
        let mut controller = self.controller.lock().await;
        if let Some(controller) = controller.as_mut() {
            controller.freeze_all().await?;
        }
        Ok(())
    }

    /// The wait this tool was built with.
    ///
    /// Public so that a configuration can be checked against what the tool
    /// actually holds: a setting that parses and is then discarded is a
    /// setting that looks like it works.
    #[must_use]
    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }

    fn default_timeout_ms(&self) -> u64 {
        if self.timeout_ms == 0 {
            DEFAULT_TIMEOUT_MS
        } else {
            self.timeout_ms.clamp(1_000, 120_000)
        }
    }
}

fn declared_destination(input: &Value) -> neurust::tool::NetworkAccess {
    let action = input.get("action").and_then(Value::as_str).unwrap_or_default();
    if !matches!(action, "open" | "navigate") {
        return neurust::tool::NetworkAccess::None;
    }
    let Some(raw_url) = input.get("url").and_then(Value::as_str) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    let Ok(url) = reqwest::Url::parse(raw_url) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return neurust::tool::NetworkAccess::Unrestricted;
    }
    let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default()) else {
        return neurust::tool::NetworkAccess::Unrestricted;
    };
    neurust::tool::NetworkAccess::Destinations(vec![neurust::tool::NetworkDestination {
        host: host.to_owned(),
        port,
    }])
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BrowserAction {
    Open,
    List,
    Read,
    Navigate,
    Close,
}

impl BrowserAction {
    fn parse(input: &Value) -> Result<Self> {
        match input.get("action").and_then(Value::as_str) {
            Some("open") => Ok(Self::Open),
            Some("list") => Ok(Self::List),
            Some("read") => Ok(Self::Read),
            Some("navigate") => Ok(Self::Navigate),
            Some("close") => Ok(Self::Close),
            Some(_) => {
                Err(Error::tool("browser", "action must be open, list, read, navigate, or close"))
            }
            None => Err(Error::tool("browser", "missing required parameter `action`")),
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Open => "open",
            Self::List => "list",
            Self::Read => "read",
            Self::Navigate => "navigate",
            Self::Close => "close",
        }
    }
}

struct BrowserTab {
    target_id: String,
    session_id: String,
    url: String,
    title: String,
}

enum BrowserSocket {
    #[cfg(not(windows))]
    WebSocket(WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>),
    #[cfg(windows)]
    Pipe(BrowserPipeSocket),
}

#[cfg(windows)]
struct BrowserPipeSocket {
    reader: tokio::io::BufReader<tokio::fs::File>,
    writer: tokio::fs::File,
}

impl BrowserSocket {
    async fn send_text(&mut self, text: String) -> Result<()> {
        match self {
            #[cfg(not(windows))]
            Self::WebSocket(socket) => socket
                .send(tokio_tungstenite::tungstenite::Message::Text(text.into()))
                .await
                .map_err(|error| {
                    Error::tool("browser", format!("cannot send CDP request: {error}"))
                }),
            #[cfg(windows)]
            Self::Pipe(pipe) => {
                if text.len() > CDP_MAX_MESSAGE_BYTES {
                    return Err(Error::tool("browser", "CDP request exceeds its message limit"));
                }
                pipe.writer.write_all(text.as_bytes()).await.map_err(|error| {
                    Error::tool("browser", format!("cannot write CDP request: {error}"))
                })?;
                pipe.writer.write_all(&[0]).await.map_err(|error| {
                    Error::tool("browser", format!("cannot terminate CDP request: {error}"))
                })?;
                pipe.writer.flush().await.map_err(|error| {
                    Error::tool("browser", format!("cannot flush CDP request: {error}"))
                })
            }
        }
    }

    async fn next_text(&mut self) -> Result<Option<String>> {
        match self {
            #[cfg(not(windows))]
            Self::WebSocket(socket) => loop {
                let Some(message) = socket.next().await else {
                    return Ok(None);
                };
                match message.map_err(|error| {
                    Error::tool("browser", format!("CDP receive failed: {error}"))
                })? {
                    tokio_tungstenite::tungstenite::Message::Text(text) => {
                        if text.len() > CDP_MAX_MESSAGE_BYTES {
                            return Err(Error::tool(
                                "browser",
                                "CDP response exceeds its message limit",
                            ));
                        }
                        return Ok(Some(text.to_string()));
                    }
                    tokio_tungstenite::tungstenite::Message::Ping(payload) => {
                        socket
                            .send(tokio_tungstenite::tungstenite::Message::Pong(payload))
                            .await
                            .map_err(|error| {
                            Error::tool("browser", format!("CDP pong failed: {error}"))
                        })?;
                    }
                    tokio_tungstenite::tungstenite::Message::Close(_) => return Ok(None),
                    _ => {}
                }
            },
            #[cfg(windows)]
            Self::Pipe(pipe) => {
                let mut frame = Vec::new();
                loop {
                    let available = pipe.reader.fill_buf().await.map_err(|error| {
                        Error::tool("browser", format!("CDP pipe receive failed: {error}"))
                    })?;
                    if available.is_empty() {
                        return if frame.is_empty() {
                            Ok(None)
                        } else {
                            Err(Error::tool(
                                "browser",
                                "Chromium closed a partial CDP pipe message",
                            ))
                        };
                    }
                    let end = available.iter().position(|byte| *byte == 0);
                    let count = end.unwrap_or(available.len());
                    if frame.len().saturating_add(count) > CDP_MAX_MESSAGE_BYTES {
                        return Err(Error::tool(
                            "browser",
                            "CDP response exceeds its message limit",
                        ));
                    }
                    frame.extend_from_slice(&available[..count]);
                    pipe.reader.consume(count + usize::from(end.is_some()));
                    if end.is_some() {
                        return String::from_utf8(frame).map(Some).map_err(|error| {
                            Error::tool("browser", format!("CDP response is not UTF-8: {error}"))
                        });
                    }
                }
            }
        }
    }
}

#[cfg(windows)]
fn windows_cdp_pipes(
    profile: &str,
    proxy: Option<&str>,
) -> Result<(Vec<String>, std::process::Stdio, std::process::Stdio, BrowserSocket)> {
    use std::os::windows::io::{AsHandle, AsRawHandle};

    let (child_input, parent_input) = std::io::pipe().map_err(|error| {
        Error::tool("browser", format!("cannot create private CDP pipe: {error}"))
    })?;
    let (parent_output, child_output) = std::io::pipe().map_err(|error| {
        Error::tool("browser", format!("cannot create private CDP pipe: {error}"))
    })?;
    let input_handle = u32::try_from(child_input.as_raw_handle() as usize).map_err(|_| {
        Error::tool("browser", "CDP input handle exceeds Chromium's Windows handle format")
    })?;
    let output_handle = u32::try_from(child_output.as_raw_handle() as usize).map_err(|_| {
        Error::tool("browser", "CDP output handle exceeds Chromium's Windows handle format")
    })?;
    let handles = format!("{input_handle},{output_handle}");
    let mut args = match proxy {
        Some(proxy) => worker_args(profile, proxy),
        None => build_args(profile),
    };
    args.retain(|arg| {
        !arg.starts_with("--remote-debugging-address=")
            && !arg.starts_with("--remote-debugging-port=")
            && !arg.starts_with("--remote-allow-origins=")
    });
    args.push("--remote-debugging-pipe".into());
    args.push(format!("--remote-debugging-io-pipes={handles}"));
    let stdin = std::process::Stdio::from(child_input);
    let stdout = std::process::Stdio::from(child_output);
    let parent_output =
        std::fs::File::from(parent_output.as_handle().try_clone_to_owned().map_err(|error| {
            Error::tool("browser", format!("cannot retain private CDP output pipe: {error}"))
        })?);
    let parent_input =
        std::fs::File::from(parent_input.as_handle().try_clone_to_owned().map_err(|error| {
            Error::tool("browser", format!("cannot retain private CDP input pipe: {error}"))
        })?);
    let socket = BrowserSocket::Pipe(BrowserPipeSocket {
        reader: tokio::io::BufReader::new(tokio::fs::File::from_std(parent_output)),
        writer: tokio::fs::File::from_std(parent_input),
    });
    Ok((args, stdin, stdout, socket))
}

struct BrowserController {
    name: String,
    child: Child,
    profile: PathBuf,
    socket: BrowserSocket,
    tabs: HashMap<String, BrowserTab>,
    next_command_id: u64,
    broker_egress: Option<crate::worker_http::WorkerFetchEgress>,
    _stdout_task: Option<tokio::task::JoinHandle<Vec<u8>>>,
    _stderr_task: tokio::task::JoinHandle<Vec<u8>>,
}

impl Drop for BrowserController {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
        let _ = std::fs::remove_dir_all(&self.profile);
    }
}

impl BrowserController {
    async fn start(
        session_id: &str,
        proxy: Option<&str>,
        broker_egress: Option<crate::worker_http::WorkerFetchEgress>,
    ) -> Result<Self> {
        let (name, path) = find_browser()?;
        let profile = create_profile_directory(session_id)?;
        #[cfg(windows)]
        let (args, child_stdin, child_stdout, socket) =
            windows_cdp_pipes(&profile.to_string_lossy(), proxy)?;
        #[cfg(not(windows))]
        let args = match proxy {
            Some(proxy) => worker_args(&profile.to_string_lossy(), proxy),
            None => build_args(&profile.to_string_lossy()),
        };
        let mut command = Command::new(&path);
        command.args(&args);
        #[cfg(windows)]
        {
            command.stdin(child_stdin).stdout(child_stdout);
        }
        #[cfg(not(windows))]
        {
            command.stdin(std::process::Stdio::null()).stdout(std::process::Stdio::piped());
        }
        let mut child = command
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|err| Error::tool("browser", format!("could not start {name}: {err}")))?;
        #[cfg(not(windows))]
        let stdout_task = child
            .stdout
            .take()
            .map(|stream| tokio::spawn(drain_child_output(stream)))
            .ok_or_else(|| Error::tool("browser", "could not capture browser output"))?;
        #[cfg(windows)]
        let stdout_task = None;
        let stderr_task = child
            .stderr
            .take()
            .map(|stream| tokio::spawn(drain_child_output(stream)))
            .ok_or_else(|| Error::tool("browser", "could not capture browser diagnostics"))?;

        #[cfg(not(windows))]
        let deadline = tokio::time::Instant::now() + Duration::from_secs(15);
        #[cfg(not(windows))]
        let endpoint_path = {
            let active_port = profile.join("DevToolsActivePort");
            let endpoint_path = loop {
                if let Ok(contents) = tokio::fs::read_to_string(&active_port).await {
                    let mut lines = contents.lines();
                    let port = lines.next().and_then(|value| value.parse::<u16>().ok());
                    let endpoint =
                        lines.next().filter(|path| path.starts_with("/devtools/browser/"));
                    if let (Some(port), Some(endpoint)) = (port.filter(|port| *port != 0), endpoint)
                    {
                        break format!("ws://127.0.0.1:{port}{endpoint}");
                    }
                }
                if let Some(status) = child.try_wait().map_err(|error| {
                    Error::tool("browser", format!("could not inspect {name}: {error}"))
                })? {
                    let _ = stdout_task.await;
                    let stderr = stderr_task.await.unwrap_or_default();
                    let detail = String::from_utf8_lossy(&stderr);
                    let tail = detail
                        .lines()
                        .rev()
                        .take(3)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect::<Vec<_>>();
                    let _ = std::fs::remove_dir_all(&profile);
                    return Err(Error::tool(
                        "browser",
                        format!(
                            "{name} exited before its debugging endpoint started ({:?}){}",
                            status.code(),
                            if tail.is_empty() {
                                String::new()
                            } else {
                                format!(": {}", tail.join(" | "))
                            }
                        ),
                    ));
                }
                if tokio::time::Instant::now() >= deadline {
                    let _ = child.kill().await;
                    let _ = child.wait().await;
                    let _ = stdout_task.await;
                    let _ = stderr_task.await;
                    let _ = std::fs::remove_dir_all(&profile);
                    return Err(Error::tool(
                        "browser",
                        "timed out starting Chromium's private debugging endpoint",
                    ));
                }
                tokio::time::sleep(Duration::from_millis(25)).await;
            };
            endpoint_path
        };

        #[cfg(not(windows))]
        let socket = {
            let mut request = endpoint_path.into_client_request().map_err(|error| {
                Error::tool("browser", format!("invalid Chromium debugging endpoint: {error}"))
            })?;
            request.headers_mut().insert(
                HeaderName::from_static("origin"),
                HeaderValue::from_static(CDP_CONTROLLER_ORIGIN),
            );
            let mut config = WebSocketConfig::default();
            config.max_message_size = Some(CDP_MAX_MESSAGE_BYTES);
            config.max_frame_size = Some(CDP_MAX_MESSAGE_BYTES);
            let (socket, _) = tokio::time::timeout_at(
                deadline,
                connect_async_with_config(request, Some(config), false),
            )
            .await
            .map_err(|_| {
                Error::tool(
                    "browser",
                    "timed out connecting to Chromium's private debugging endpoint",
                )
            })?
            .map_err(|error| {
                Error::tool(
                    "browser",
                    format!("cannot connect to Chromium debugging endpoint: {error}"),
                )
            })?;
            BrowserSocket::WebSocket(socket)
        };

        Ok(Self {
            name,
            child,
            profile,
            socket,
            tabs: HashMap::new(),
            next_command_id: 1,
            broker_egress,
            _stdout_task: stdout_task,
            _stderr_task: stderr_task,
        })
    }

    async fn command(
        &mut self,
        method: &str,
        params: Value,
        session_id: Option<&str>,
    ) -> Result<Value> {
        let id = self.next_command_id;
        self.next_command_id = self
            .next_command_id
            .checked_add(1)
            .ok_or_else(|| Error::tool("browser", "CDP command id exhausted"))?;
        let mut message = json!({"id": id, "method": method, "params": params});
        if let Some(session_id) = session_id {
            message["sessionId"] = Value::String(session_id.to_owned());
        }
        let encoded = serde_json::to_string(&message).map_err(|error| {
            Error::tool("browser", format!("cannot encode CDP request: {error}"))
        })?;
        if encoded.len() > CDP_MAX_MESSAGE_BYTES {
            return Err(Error::tool("browser", "CDP request exceeds its message limit"));
        }
        self.socket.send_text(encoded).await?;
        loop {
            let Some(text) =
                self.socket.next_text().await.map_err(|_| {
                    Error::tool("browser", "Chromium closed its debugging connection")
                })?
            else {
                return Err(Error::tool("browser", "Chromium closed its debugging connection"));
            };
            if text.len() > CDP_MAX_MESSAGE_BYTES {
                return Err(Error::tool("browser", "CDP response exceeds its message limit"));
            }
            let response: Value = serde_json::from_str(&text).map_err(|error| {
                Error::tool("browser", format!("invalid CDP response: {error}"))
            })?;
            if response.get("method").and_then(Value::as_str) == Some("Fetch.requestPaused") {
                self.handle_paused_request(&response).await?;
                continue;
            }
            if response.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(error) = response.get("error") {
                let message =
                    error.get("message").and_then(Value::as_str).unwrap_or("CDP command failed");
                return Err(Error::tool("browser", message.to_owned()));
            }
            return Ok(response.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    async fn send_cdp_without_wait(
        &mut self,
        method: &str,
        params: Value,
        session_id: Option<&str>,
    ) -> Result<()> {
        let id = self.next_command_id;
        self.next_command_id = self
            .next_command_id
            .checked_add(1)
            .ok_or_else(|| Error::tool("browser", "CDP command id exhausted"))?;
        let mut message = json!({"id": id, "method": method, "params": params});
        if let Some(session_id) = session_id {
            message["sessionId"] = Value::String(session_id.to_owned());
        }
        let encoded = serde_json::to_string(&message).map_err(|error| {
            Error::tool("browser", format!("cannot encode CDP request: {error}"))
        })?;
        if encoded.len() > CDP_MAX_MESSAGE_BYTES {
            return Err(Error::tool("browser", "CDP request exceeds its message limit"));
        }
        self.socket.send_text(encoded).await
    }

    async fn handle_paused_request(&mut self, event: &Value) -> Result<()> {
        let params = event.get("params").cloned().unwrap_or(Value::Null);
        let Some(request_id) = params.get("requestId").and_then(Value::as_str) else {
            return Err(Error::tool("browser", "CDP paused request has no request id"));
        };
        let session_id = event.get("sessionId").and_then(Value::as_str);
        let request_url =
            params.pointer("/request/url").and_then(Value::as_str).unwrap_or_default();
        if matches!(
            reqwest::Url::parse(request_url).ok().map(|url| url.scheme().to_owned()).as_deref(),
            Some("data" | "blob" | "about")
        ) {
            return self
                .send_cdp_without_wait(
                    "Fetch.continueRequest",
                    json!({"requestId": request_id}),
                    session_id,
                )
                .await;
        }
        let result = self.fulfill_paused_request(&params).await;
        match result {
            Ok((status, headers, body)) => {
                let mut response_headers = headers
                    .into_iter()
                    .map(|(name, value)| json!({"name": name, "value": value}))
                    .collect::<Vec<_>>();
                if !matches!(status, 204 | 304) {
                    response_headers
                        .push(json!({"name": "content-length", "value": body.len().to_string()}));
                }
                self.send_cdp_without_wait(
                    "Fetch.fulfillRequest",
                    json!({
                        "requestId": request_id,
                        "responseCode": status,
                        "responseHeaders": response_headers,
                        "body": neurust::base64_lite::encode_base64(&body)
                    }),
                    session_id,
                )
                .await
            }
            Err(_) => {
                self.send_cdp_without_wait(
                    "Fetch.failRequest",
                    json!({"requestId": request_id, "errorReason": "BlockedByClient"}),
                    session_id,
                )
                .await
            }
        }
    }

    async fn fulfill_paused_request(
        &self,
        params: &Value,
    ) -> std::result::Result<(u16, Vec<(String, String)>, Vec<u8>), String> {
        let egress = self
            .broker_egress
            .as_ref()
            .ok_or_else(|| "browser request has no broker fence".to_owned())?;
        let request = params.get("request").ok_or("paused request has no details")?;
        let url = request.get("url").and_then(Value::as_str).ok_or("request has no URL")?;
        let method =
            request.get("method").and_then(Value::as_str).ok_or("request has no method")?;
        let headers = request
            .get("headers")
            .and_then(Value::as_object)
            .map(|values| {
                values
                    .iter()
                    .filter_map(|(name, value)| {
                        value.as_str().map(|value| (name.clone(), value.to_owned()))
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let body = match request.get("postData").and_then(Value::as_str) {
            Some(body) => body.as_bytes(),
            None if request.get("hasPostData").and_then(Value::as_bool) == Some(true) => {
                return Err("browser request body was omitted by CDP".into());
            }
            None => &[],
        };
        let response = crate::worker_http::worker_http_request(
            egress,
            crate::worker_http::WorkerHttpRequest {
                url,
                method,
                headers: &headers,
                body,
                timeout_ms: 30_000,
                request_limit: MAX_INTERCEPTED_REQUEST_BYTES,
                response_limit: MAX_INTERCEPTED_RESPONSE_BYTES,
            },
        )
        .await?;
        if response.over_limit {
            return Err("browser response exceeded its limit".into());
        }
        Ok((response.status, response.headers, response.bytes))
    }

    async fn session_command(
        &mut self,
        tab_id: &str,
        method: &str,
        params: Value,
    ) -> Result<Value> {
        let session_id = self
            .tabs
            .get(tab_id)
            .map(|tab| tab.session_id.clone())
            .ok_or_else(|| Error::tool("browser", format!("unknown tab id `{tab_id}`")))?;
        self.command(method, params, Some(&session_id)).await
    }

    async fn freeze_all(&mut self) -> Result<()> {
        let tab_ids = self.tabs.keys().cloned().collect::<Vec<_>>();
        let mut first_error = None;
        for tab_id in tab_ids {
            if let Err(error) = self
                .session_command(&tab_id, "Page.setWebLifecycleState", json!({"state": "frozen"}))
                .await
            {
                first_error.get_or_insert(error);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    async fn activate(&mut self, tab_id: &str) -> Result<()> {
        self.session_command(tab_id, "Page.setWebLifecycleState", json!({"state": "active"}))
            .await
            .map(|_| ())
    }

    async fn attach_target(&mut self, target_id: String) -> Result<String> {
        let attached = self
            .command("Target.attachToTarget", json!({"targetId": target_id, "flatten": true}), None)
            .await?;
        let session_id = attached
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::tool("browser", "Chromium did not return a target session"))?
            .to_owned();
        self.command("Page.enable", json!({}), Some(&session_id)).await?;
        self.command("Runtime.enable", json!({}), Some(&session_id)).await?;
        self.command("Network.enable", json!({}), Some(&session_id)).await?;
        if self.broker_egress.is_some() {
            self.command(
                "Network.setBlockedURLs",
                json!({"urlPatterns": ["ws://*", "wss://*"]}),
                Some(&session_id),
            )
            .await?;
            self.command(
                "Fetch.enable",
                json!({"patterns": [{"urlPattern": "*", "requestStage": "Request"}]}),
                Some(&session_id),
            )
            .await?;
        }
        self.command("Network.setBypassServiceWorker", json!({"bypass": true}), Some(&session_id))
            .await?;
        let tab_id = format!("tab_{}", neurust::id::ascending());
        self.tabs.insert(
            tab_id.clone(),
            BrowserTab {
                target_id,
                session_id,
                url: "about:blank".to_owned(),
                title: String::new(),
            },
        );
        Ok(tab_id)
    }

    async fn navigate(&mut self, tab_id: &str, url: &str, timeout: Duration) -> Result<ToolOutput> {
        validate_page_url(url)?;
        self.freeze_all().await?;
        self.session_command(tab_id, "Page.stopLoading", json!({})).await?;
        self.session_command(tab_id, "Page.navigate", json!({"url": url})).await?;
        self.activate(tab_id).await?;
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let state = self
                .session_command(
                    tab_id,
                    "Runtime.evaluate",
                    json!({"expression": "document.readyState", "returnByValue": true}),
                )
                .await?;
            if state.pointer("/result/value").and_then(Value::as_str) == Some("complete") {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(Error::tool("browser", format!("navigation to {url} timed out")));
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        self.read(tab_id, "navigate").await
    }

    async fn read(&mut self, tab_id: &str, action: &str) -> Result<ToolOutput> {
        self.activate(tab_id).await?;
        let value = self.session_command(
            tab_id,
            "Runtime.evaluate",
            json!({
                "expression": "JSON.stringify({url: location.href, title: document.title, text: document.body ? document.body.innerText : ''})",
                "returnByValue": true,
                "awaitPromise": true
            }),
        ).await?;
        let encoded = value
            .pointer("/result/value")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::tool("browser", "Chromium returned no rendered page text"))?;
        if encoded.len() > MAX_DOM_BYTES {
            return Err(Error::tool(
                "browser",
                format!("rendered page exceeds {MAX_DOM_BYTES} bytes"),
            ));
        }
        let page: Value = serde_json::from_str(encoded).map_err(|error| {
            Error::tool("browser", format!("cannot decode rendered page: {error}"))
        })?;
        let url = page.get("url").and_then(Value::as_str).unwrap_or_default().to_owned();
        let title = page.get("title").and_then(Value::as_str).unwrap_or_default().to_owned();
        let rendered = page.get("text").and_then(Value::as_str).unwrap_or_default();
        if rendered.trim().is_empty() {
            return Err(Error::tool("browser", format!("{url} rendered to an empty page")));
        }
        let (body, truncated) = worker_output_prefix(rendered);
        if let Some(tab) = self.tabs.get_mut(tab_id) {
            tab.url = url.clone();
            tab.title = title.clone();
        }
        let text = if title.is_empty() { body } else { format!("# {title}\n\n{body}") };
        Ok(ToolOutput {
            text,
            attachments: Vec::new(),
            metadata: json!({
                "action": action,
                "tabId": tab_id,
                "url": url,
                "browser": self.name,
                "rendered": true,
                "title": title,
                "truncated": truncated
            }),
        })
    }

    async fn act(
        &mut self,
        action: BrowserAction,
        input: &Value,
        timeout: Duration,
    ) -> Result<ToolOutput> {
        self.freeze_all().await?;
        let result = self.act_inner(action, input, timeout).await;
        let freeze_result = self.freeze_all().await;
        match (result, freeze_result) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(output), Ok(())) => Ok(output),
        }
    }

    async fn act_inner(
        &mut self,
        action: BrowserAction,
        input: &Value,
        timeout: Duration,
    ) -> Result<ToolOutput> {
        match action {
            BrowserAction::Open => {
                let url = required_url(input)?;
                self.freeze_all().await?;
                let target = self
                    .command("Target.createTarget", json!({"url": "about:blank"}), None)
                    .await?;
                let target_id = target
                    .get("targetId")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::tool("browser", "Chromium did not create a tab"))?
                    .to_owned();
                let tab_id = self.attach_target(target_id).await?;
                self.navigate(&tab_id, url, timeout).await
            }
            BrowserAction::List => {
                let mut tabs = self.tabs.iter().collect::<Vec<_>>();
                tabs.sort_by(|left, right| left.0.cmp(right.0));
                let text = if tabs.is_empty() {
                    "No open tabs.".to_owned()
                } else {
                    tabs.into_iter()
                        .map(|(id, tab)| format!("{id}\t{}\t{}", tab.title, tab.url))
                        .collect::<Vec<_>>()
                        .join("\n")
                };
                Ok(ToolOutput {
                    text,
                    attachments: Vec::new(),
                    metadata: json!({"action": "list", "count": self.tabs.len()}),
                })
            }
            BrowserAction::Read => {
                let tab_id = required_tab_id(input)?;
                self.read(tab_id, "read").await
            }
            BrowserAction::Navigate => {
                let tab_id = required_tab_id(input)?;
                let url = required_url(input)?;
                self.navigate(tab_id, url, timeout).await
            }
            BrowserAction::Close => {
                let tab_id = required_tab_id(input)?;
                let tab = self
                    .tabs
                    .get(tab_id)
                    .ok_or_else(|| Error::tool("browser", format!("unknown tab id `{tab_id}`")))?;
                self.command("Target.closeTarget", json!({"targetId": tab.target_id}), None)
                    .await?;
                self.tabs.remove(tab_id);
                Ok(ToolOutput {
                    text: format!("Closed tab {tab_id}."),
                    attachments: Vec::new(),
                    metadata: json!({"action": "close", "tabId": tab_id}),
                })
            }
        }
    }
}

fn validate_page_url(raw_url: &str) -> Result<()> {
    let url = reqwest::Url::parse(raw_url)
        .map_err(|_| Error::tool("browser", format!("invalid URL: {raw_url}")))?;
    if !matches!(url.scheme(), "http" | "https")
        || !url.username().is_empty()
        || url.password().is_some()
    {
        return Err(Error::tool("browser", format!("unsupported URL: {raw_url}")));
    }
    Ok(())
}

fn required_url(input: &Value) -> Result<&str> {
    let url = input
        .get("url")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::tool("browser", "this action requires a `url`"))?;
    validate_page_url(url)?;
    Ok(url)
}

fn required_tab_id(input: &Value) -> Result<&str> {
    input
        .get("tab_id")
        .and_then(Value::as_str)
        .filter(|id| id.starts_with("tab_") && id.len() <= 64)
        .ok_or_else(|| Error::tool("browser", "this action requires a valid `tab_id`"))
}

fn create_profile_directory(session_id: &str) -> Result<PathBuf> {
    let path = std::env::temp_dir().join(format!(
        "agent-browser-{}-{}",
        profile_name(session_id),
        neurust::id::ascending(),
    ));
    #[allow(unused_mut)]
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(&path).map_err(|error| {
        Error::tool("browser", format!("cannot create a private browser profile: {error}"))
    })?;
    Ok(path)
}

async fn drain_child_output<R>(mut reader: R) -> Vec<u8>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut retained = Vec::with_capacity(MAX_STDERR_BYTES);
    let mut buffer = [0_u8; 8192];
    loop {
        match reader.read(&mut buffer).await {
            Ok(0) | Err(_) => break,
            Ok(count) => {
                let remaining = MAX_STDERR_BYTES.saturating_sub(retained.len());
                retained.extend_from_slice(&buffer[..count.min(remaining)]);
            }
        }
    }
    retained
}

impl Tool for BrowserTool {
    fn name(&self) -> &'static str {
        "browser"
    }

    fn worker_spec(&self) -> Option<neurust::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::BROWSER,
            serde_json::json!({"default_timeout_ms": self.default_timeout_ms()}),
            neurust::tool::worker::WorkspaceAccess::None,
            1024 * 1024 * 1024,
            64,
            1024 * 1024,
            self.default_timeout_ms(),
            120_000,
        ))
    }

    fn network_access(&self, _ctx: &ToolContext, input: &Value) -> neurust::tool::NetworkAccess {
        declared_destination(input)
    }

    fn description(&self) -> &'static str {
        "Control isolated browser tabs. Use open or navigate to load a URL, then read the rendered page; list and close manage tabs."
    }

    fn guidance(&self) -> &'static str {
        "Open a URL, then use read with its tab_id to inspect rendered text. Tabs remain available for this session. Only open and navigate can access the network."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "action": {"type": "string", "enum": ["open", "list", "read", "navigate", "close"]},
                "url": {"type": "string", "description": "http(s) URL for open or navigate."},
                "tab_id": {"type": "string", "description": "Tab identifier returned by open or list."},
                "timeout": {"type": "integer", "description": "Navigation timeout in milliseconds.", "minimum": 1000, "maximum": 120000, "default": 45000}
            }),
            &["action"],
        )
    }

    fn permission_resources(&self, _ctx: &ToolContext, input: &Value) -> Vec<String> {
        if matches!(input.get("action").and_then(Value::as_str), Some("open" | "navigate")) {
            input
                .get("url")
                .and_then(Value::as_str)
                .map(|url| vec![url.to_owned()])
                .unwrap_or_default()
        } else {
            Vec::new()
        }
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let action = BrowserAction::parse(&input)?;
            let timeout_ms = input
                .get("timeout")
                .and_then(Value::as_u64)
                .map(|requested| requested.clamp(1_000, 120_000))
                .unwrap_or_else(|| self.default_timeout_ms());
            if self.proxy.is_none() && self.worker_egress.is_none() {
                return Err(Error::tool(
                    "browser",
                    "browser calls require the isolated worker egress broker",
                ));
            }
            let mut controller = self.controller.lock().await;
            if controller.is_none() {
                *controller = Some(
                    BrowserController::start(
                        &ctx.session_id,
                        self.proxy.as_deref(),
                        self.worker_egress.clone(),
                    )
                    .await?,
                );
            }
            controller.as_mut().expect("controller started").broker_egress =
                self.worker_egress.clone();
            let result = tokio::time::timeout(
                Duration::from_millis(timeout_ms),
                controller.as_mut().expect("controller started").act(
                    action,
                    &input,
                    Duration::from_millis(timeout_ms),
                ),
            )
            .await;
            if self.worker_egress.is_some() {
                match &result {
                    Ok(Ok(_)) | Ok(Err(_)) => {
                        controller.as_mut().expect("controller started").broker_egress = None;
                    }
                    Err(_) => {
                        // A timed-out CDP command may leave paused requests in
                        // Chromium. Drop the process so a later call cannot
                        // resume them under a different call's egress fence.
                        controller.take();
                    }
                }
            }
            result.map_err(|_| {
                Error::tool(
                    "browser",
                    format!("browser {} action timed out after {timeout_ms}ms", action.as_str()),
                )
            })?
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust::agent::Agent;
    use neurust::bus::Bus;
    use neurust::tool::ToolExecutor;

    fn context(dir: &std::path::Path) -> ToolContext {
        ToolContext {
            workspace_fs: None,
            identity: std::sync::Arc::new(neurust::identity::Identity::anonymous()),
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            session_id: "ses_1".into(),
            message_id: "msg_1".into(),
            call_id: "call_1".into(),
            agent: Agent::fallback(),
            cwd: dir.to_path_buf(),
            workspace_root: dir.to_path_buf(),
            bus: Bus::new(8),
            permissions: None,
        }
    }

    #[test]
    fn browser_declares_its_worker_contract() {
        assert_eq!(
            BrowserTool::new(9_000).worker_spec(),
            Some(crate::worker::spec(
                crate::worker::BROWSER,
                serde_json::json!({"default_timeout_ms": 9_000}),
                neurust::tool::worker::WorkspaceAccess::None,
                1024 * 1024 * 1024,
                64,
                1024 * 1024,
                9_000,
                120_000,
            ))
        );
    }

    #[test]
    fn browser_actions_scope_network_to_open_and_navigate() {
        let destination =
            neurust::tool::NetworkAccess::Destinations(vec![neurust::tool::NetworkDestination {
                host: "docs.example.com".into(),
                port: 443,
            }]);
        assert_eq!(
            declared_destination(
                &json!({"action":"open", "url":"https://Docs.Example.com/render"})
            ),
            destination
        );
        assert_eq!(
            declared_destination(
                &json!({"action":"navigate", "url":"https://docs.example.com/next"})
            ),
            destination
        );
        for action in ["read", "list", "close"] {
            assert_eq!(
                declared_destination(&json!({"action":action, "url":"https://example.com"})),
                neurust::tool::NetworkAccess::None
            );
        }
        for url in ["file:///etc/passwd", "https://user:secret@example.com/"] {
            assert_eq!(
                declared_destination(&json!({"action":"open", "url":url})),
                neurust::tool::NetworkAccess::Unrestricted
            );
        }
    }

    #[test]
    fn chromium_debug_endpoint_is_private_and_origin_scoped() {
        let args = build_args("/tmp/profile");
        let joined = args.join(" ");
        assert!(joined.contains("--headless"));
        assert!(joined.contains("--no-startup-window"));
        #[cfg(not(windows))]
        assert!(joined.contains("--remote-debugging-address=127.0.0.1"));
        #[cfg(not(windows))]
        assert!(joined.contains("--remote-debugging-port=0"));
        #[cfg(not(windows))]
        assert!(joined.contains("--remote-allow-origins=http://agent.invalid"));
        #[cfg(windows)]
        assert!(!joined.contains("--remote-debugging-address="));
        assert!(!joined.contains("--dump-dom"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_chromium_uses_only_inherited_private_cdp_pipes() {
        let (args, stdin, stdout, socket) = windows_cdp_pipes("profile", None).unwrap();
        let joined = args.join(" ");
        assert!(joined.contains("--remote-debugging-pipe"));
        assert!(joined.contains("--remote-debugging-io-pipes="));
        assert!(!joined.contains("--remote-debugging-address="));
        assert!(!joined.contains("--remote-debugging-port="));
        drop((stdin, stdout, socket));
    }

    #[test]
    fn browser_network_is_forced_through_the_scoped_proxy() {
        let args = worker_args("/tmp/profile", "socks5://127.0.0.1:9000");
        assert!(args.iter().any(|arg| arg == "--proxy-server=socks5://127.0.0.1:9000"));
        assert!(args.iter().any(|arg| arg == "--host-resolver-rules=MAP * ~NOTFOUND"));
        assert!(args.iter().any(|arg| arg == "--proxy-bypass-list=<-loopback>"));
    }

    #[test]
    fn profile_names_are_safe_and_stable() {
        let first = profile_name("ses_1");
        assert!(!first.is_empty() && first.chars().all(|c| c.is_ascii_hexdigit()));
        assert_eq!(first, profile_name("ses_1"));
        assert_ne!(first, profile_name("ses_2"));
    }

    #[test]
    fn browser_rejects_non_http_pages_and_embedded_credentials() {
        for url in ["file:///etc/passwd", "javascript:alert(1)", "https://user:secret@example.com"]
        {
            assert!(validate_page_url(url).is_err(), "{url}");
        }
        assert!(validate_page_url("https://example.com/").is_ok());
    }

    #[tokio::test]
    async fn browser_cannot_fall_back_to_an_unsandboxed_child_process() {
        let dir = tempfile::tempdir().unwrap();
        let tool = std::sync::Arc::new(BrowserTool::default());
        let error = neurust::tool::InProcessToolExecutor
            .execute(
                tool,
                &context(dir.path()),
                json!({"action":"list"}),
                neurust::tool::ToolExecutionCapabilities::default(),
            )
            .await
            .expect_err("browser calls require the sandbox worker executor");
        assert!(error.to_string().contains("requires an isolated worker"));
    }
}
