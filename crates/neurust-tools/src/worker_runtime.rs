//! Restricted entry point for tools that run in a host-provided OS sandbox.
//!
//! This runtime deliberately builds a tiny context and a closed tool registry.
//! It has no provider, store, permission manager, shell, workspace, or daemon
//! client. Network access exists only through the per-execution SOCKS/HTTP
//! broker bridges.

use crate::tool::{
    Tool, browser::BrowserTool, edit::EditTool, glob::GlobTool, grep::GrepTool, patch::PatchTool,
    read::ReadTool, shell::ShellTool, webfetch::WebFetchTool, websearch::WebSearchTool,
    write::WriteTool,
};
use futures_util::future::BoxFuture;
use neurust::tool::ToolContext;
use neurust::tool::ToolOutput;
#[cfg(target_os = "linux")]
use neurust::tool::worker::{
    McpWorkerOutcome, McpWorkerRequest, McpWorkerResponse, read_mcp_request_or_eof,
    write_mcp_response,
};
use neurust::tool::worker::{
    PROTOCOL_VERSION, ScopedSocks5Proxy, WorkerFailureKind, WorkerOutcome, WorkerRequest,
    WorkerResponse, WorkspaceAccess, read_request_or_eof, start_scoped_socks5_proxy,
    write_response,
};
use std::sync::Arc;
use tokio::net::TcpListener;

#[cfg(unix)]
use self::os_boundary::inherited_workspace_roots;

#[cfg(any(unix, windows))]
mod os_boundary;

#[cfg(unix)]
type PreopenedExternalRoots = Vec<crate::tool::OpenedWorkspaceRoot>;
#[cfg(windows)]
type PreopenedExternalRoots = Vec<()>;

/// A host-provided worker-side channel to the daemon's egress broker.
///
/// The worker runtime owns the SOCKS protocol and call fencing; the launcher
/// chooses how this private channel reaches the daemon (for example, a Unix
/// socket or an inherited/named-pipe stream).
pub trait WorkerBrokerIo: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}

impl<T> WorkerBrokerIo for T where T: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send {}

/// A boxed bidirectional broker stream supplied by the host.
pub type BoxedWorkerBrokerIo = Box<dyn WorkerBrokerIo>;

/// Opens a private, per-connection channel from a worker to its host broker.
pub trait WorkerBrokerConnector: Send + Sync {
    /// Connect to the daemon broker. The broker still authenticates each
    /// execution ID and fence generation carried by the worker protocol.
    fn connect<'a>(&'a self) -> BoxFuture<'a, Result<BoxedWorkerBrokerIo, String>>;
}

/// Host setup needed before a worker connects to its private local broker.
///
/// Hosts that need namespace-local setup (for example, enabling loopback in a
/// fresh Linux network namespace) provide it here. The SDK does not assume a
/// particular operating system or sandbox implementation.
pub trait WorkerRuntimeHost: Send + Sync {
    fn prepare_broker_network(&self) -> Result<(), String>;

    /// Route browser HTTP requests directly through the host broker using CDP
    /// interception instead of opening a worker-local proxy listener.
    fn supports_intercepted_http_egress(&self) -> bool {
        false
    }

    /// Open the workspace capability for this call when the host owns the
    /// filesystem boundary (for example, a brokered filesystem on a platform
    /// without inherited directory descriptors). The returned implementation
    /// must enforce every right and sensitive-path rule in `request`.
    ///
    /// `None` selects the runtime's verified platform implementation. Hosts
    /// must not return a broader filesystem and rely on built-in tools alone
    /// to enforce these limits: untrusted worker code can access the trait
    /// directly.
    fn open_workspace_filesystem(
        &self,
        _request: &WorkspaceFsRequest,
    ) -> Result<Option<Arc<dyn neurust::tool::WorkspaceFs>>, String> {
        Ok(None)
    }

    /// Namespace path where the launcher exposes the admitted workspace.
    ///
    /// Hosts can choose a platform-specific path without changing the worker
    /// protocol. `None` keeps the SDK's conventional `/workspace` path; Windows
    /// hosts may instead provide the path through `NEURUST_WORKSPACE_ROOT`.
    fn worker_workspace_root(&self) -> Option<std::path::PathBuf> {
        None
    }

    /// Namespace path for the worker's private scratch directory.
    ///
    /// Hosts can override the platform default when their sandbox exposes a
    /// different writable location.
    fn worker_scratch_directory(&self) -> Option<std::path::PathBuf> {
        None
    }
}

/// Complete, per-call scope for a host-provided workspace filesystem.
///
/// Paths inside `sensitive_read_paths` are denied for reads. External roots
/// must be exposed only at their declared aliases and with the current call's
/// access level. This value grants no authority by itself; the host must bind
/// the returned filesystem to an authenticated worker call.
#[derive(Clone, Debug)]
pub struct WorkspaceFsRequest {
    /// Namespace path visible to the tool runtime. It may be synthetic when
    /// the host implements the filesystem through IPC.
    pub workspace_root: std::path::PathBuf,
    /// Canonical host identity used to bind and report the admitted root.
    pub workspace_origin: std::path::PathBuf,
    pub access: WorkspaceAccess,
    /// Present only for `TargetWrite`; all other paths must remain read-only.
    pub target: Option<neurust::tool::WorkspacePath>,
    pub sensitive_read_paths: Vec<neurust::tool::WorkspacePath>,
    pub external_roots: Vec<neurust::tool::worker::ExternalWorkspaceRoot>,
    pub allow_hardlink_writes: bool,
}

/// Runtime host for environments where local broker connectivity needs no setup.
pub struct NoopWorkerRuntimeHost;

impl WorkerRuntimeHost for NoopWorkerRuntimeHost {
    fn prepare_broker_network(&self) -> Result<(), String> {
        Ok(())
    }
}

struct UnavailableWorkerBrokerConnector;

impl WorkerBrokerConnector for UnavailableWorkerBrokerConnector {
    fn connect<'a>(&'a self) -> BoxFuture<'a, Result<BoxedWorkerBrokerIo, String>> {
        Box::pin(async { Err("host did not provide a worker egress broker connector".into()) })
    }
}

/// Run bounded requests until the host closes a persistent worker channel.
///
/// This convenience entry point has no broker transport. Network-capable calls
/// fail closed; hosts that support brokered egress should call
/// [`run_stdio_with_broker`] or [`run_stdio_with_broker_and_host`].
pub async fn run_stdio() -> Result<(), String> {
    run_stdio_with_broker(Arc::new(UnavailableWorkerBrokerConnector)).await
}

/// Run the bounded worker protocol using the host's broker transport.
///
/// This is the entry point for launchers whose broker channel is not a Unix
/// socket. Calls without egress never open the connector.
pub async fn run_stdio_with_broker(broker: Arc<dyn WorkerBrokerConnector>) -> Result<(), String> {
    run_stdio_with_broker_and_host(broker, Arc::new(NoopWorkerRuntimeHost)).await
}

/// Run the bounded worker protocol with host-specific setup and broker transport.
pub async fn run_stdio_with_broker_and_host(
    broker: Arc<dyn WorkerBrokerConnector>,
    host: Arc<dyn WorkerRuntimeHost>,
) -> Result<(), String> {
    use tokio::io::{stdin, stdout};

    let mut input = stdin();
    let mut output = stdout();
    run_worker_stream(&mut input, &mut output, broker, host).await
}

/// Run the bounded worker protocol with host setup and no broker transport.
pub async fn run_stdio_with_host(host: Arc<dyn WorkerRuntimeHost>) -> Result<(), String> {
    run_stdio_with_broker_and_host(Arc::new(UnavailableWorkerBrokerConnector), host).await
}

/// Run one persistent MCP server behind the worker-local, call-fenced SOCKS
/// proxy. The daemon owns the outer worker's cgroup and broker grant; this
/// process owns the MCP child's stdio and cannot open destination sockets.
#[cfg(target_os = "linux")]
pub async fn run_mcp_stdio() -> Result<(), String> {
    run_mcp_stdio_with_broker_and_host(
        Arc::new(UnavailableWorkerBrokerConnector),
        Arc::new(NoopWorkerRuntimeHost),
    )
    .await
}

/// Run an MCP worker using host-specific broker-network setup.
#[cfg(target_os = "linux")]
pub async fn run_mcp_stdio_with_host(host: Arc<dyn WorkerRuntimeHost>) -> Result<(), String> {
    run_mcp_stdio_with_broker_and_host(Arc::new(UnavailableWorkerBrokerConnector), host).await
}

/// Run an MCP worker with an explicit broker transport and host setup.
#[cfg(target_os = "linux")]
pub async fn run_mcp_stdio_with_broker_and_host(
    broker: Arc<dyn WorkerBrokerConnector>,
    host: Arc<dyn WorkerRuntimeHost>,
) -> Result<(), String> {
    use tokio::io::{stdin, stdout};

    let mut input = stdin();
    let mut output = stdout();
    let mut service: Option<McpService> = None;
    while let Some(request) = read_mcp_request_or_eof(&mut input).await? {
        let response = match &service {
            Some(active) if active.spec != request.server => McpRequestResult::Failed(
                "MCP server configuration changed during worker lifetime".into(),
            ),
            None => {
                match McpService::spawn(
                    request.server.clone(),
                    Arc::clone(&broker),
                    Arc::clone(&host),
                )
                .await
                {
                    Ok(active) => service = Some(active),
                    Err(error) => {
                        let response = McpWorkerResponse {
                            protocol: PROTOCOL_VERSION,
                            request_id: request.request_id,
                            outcome: McpWorkerOutcome::Failed { message: error },
                        };
                        write_mcp_response(&mut output, &request, &response).await?;
                        continue;
                    }
                }
                process_mcp_request(service.as_mut().expect("service was installed"), &request)
                    .await
            }
            Some(_) => {
                process_mcp_request(service.as_mut().expect("service was present"), &request).await
            }
        };
        if response.is_err() {
            service = None;
        }
        write_mcp_response(&mut output, &request, &response.into_wire(request.request_id)).await?;
    }
    Ok(())
}

#[cfg(target_os = "linux")]
struct McpService {
    spec: neurust::tool::worker::McpServerSpec,
    _child: tokio::process::Child,
    input: tokio::process::ChildStdin,
    output: tokio::io::BufReader<tokio::process::ChildStdout>,
    proxy: ScopedSocks5Proxy,
}

#[cfg(target_os = "linux")]
enum McpRequestResult {
    Completed(serde_json::Value),
    Failed(String),
}

#[cfg(target_os = "linux")]
impl McpRequestResult {
    fn is_err(&self) -> bool {
        matches!(self, Self::Failed(_))
    }

    fn into_wire(self, request_id: u64) -> McpWorkerResponse {
        McpWorkerResponse {
            protocol: PROTOCOL_VERSION,
            request_id,
            outcome: match self {
                Self::Completed(result) => McpWorkerOutcome::Completed { result },
                Self::Failed(message) => McpWorkerOutcome::Failed { message },
            },
        }
    }
}

#[cfg(target_os = "linux")]
impl McpService {
    async fn spawn(
        spec: neurust::tool::worker::McpServerSpec,
        broker: Arc<dyn WorkerBrokerConnector>,
        host: Arc<dyn WorkerRuntimeHost>,
    ) -> Result<Self, String> {
        use std::process::Stdio;
        use tokio::process::Command;

        host.prepare_broker_network()?;
        let connector = Arc::clone(&broker);
        let proxy = start_scoped_socks5_proxy(move || {
            let connector = Arc::clone(&connector);
            async move { connector.connect().await }
        })
        .await?;

        let program = spec.command.first().ok_or("MCP server executable is missing")?;
        let mut command = Command::new(program);
        let http_proxy = format!("http://{}", proxy.http_address());
        command
            .args(spec.command.iter().skip(1))
            .env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .env("HOME", "/tmp")
            .env("TMPDIR", "/tmp")
            .env("ALL_PROXY", format!("socks5h://{}", proxy.address()))
            .env("all_proxy", format!("socks5h://{}", proxy.address()))
            .env("HTTP_PROXY", &http_proxy)
            .env("http_proxy", &http_proxy)
            .env("HTTPS_PROXY", &http_proxy)
            .env("https_proxy", &http_proxy)
            .env("NO_PROXY", "")
            .env("no_proxy", "")
            .envs(&spec.environment)
            .current_dir(spec.cwd.as_deref().unwrap_or("/tmp"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        let mut child = command
            .spawn()
            .map_err(|error| format!("cannot start sandboxed MCP server process: {error}"))?;
        let input = child.stdin.take().ok_or("MCP server stdin was not piped")?;
        let output = child.stdout.take().ok_or("MCP server stdout was not piped")?;
        Ok(Self { spec, _child: child, input, output: tokio::io::BufReader::new(output), proxy })
    }
}

#[cfg(target_os = "linux")]
async fn process_mcp_request(
    service: &mut McpService,
    request: &McpWorkerRequest,
) -> McpRequestResult {
    use tokio::io::AsyncWriteExt;

    let scope = &request.call;
    let timeout_ms = scope.timeout_ms.min(service.spec.timeout_ms);
    let response_limit = (scope.output_bytes as usize).min(4 * 1024 * 1024);
    let apply_scope = async {
        service
            .proxy
            .set_scope(
                (!scope.egress.is_empty()).then(|| scope.execution_id.clone()),
                if scope.egress.is_empty() { 0 } else { scope.fence_generation },
            )
            .await
    };
    if let Err(error) = apply_scope.await {
        return McpRequestResult::Failed(error);
    }
    let result = tokio::time::timeout(std::time::Duration::from_millis(timeout_ms), async {
        let notification = request.method.starts_with("notifications/");
        let mut frame = serde_json::Map::new();
        frame.insert("jsonrpc".into(), serde_json::Value::String("2.0".into()));
        frame.insert("method".into(), serde_json::Value::String(request.method.clone()));
        if let Some(params) = &request.params {
            frame.insert("params".into(), params.clone());
        }
        if !notification {
            frame.insert("id".into(), serde_json::Value::from(request.request_id));
        }
        let mut bytes = serde_json::to_vec(&serde_json::Value::Object(frame))
            .map_err(|error| error.to_string())?;
        bytes.push(b'\n');
        service.input.write_all(&bytes).await.map_err(|error| error.to_string())?;
        service.input.flush().await.map_err(|error| error.to_string())?;
        if notification {
            return Ok(serde_json::Value::Null);
        }
        loop {
            let line = read_mcp_line(&mut service.output, response_limit)
                .await
                .map_err(|error| error.to_string())?;
            let Some(line) = line else {
                return Err("MCP server closed stdout before replying".into());
            };
            let response: serde_json::Value = serde_json::from_slice(&line)
                .map_err(|error| format!("MCP server returned invalid JSON-RPC: {error}"))?;
            if response.get("id").and_then(serde_json::Value::as_u64) != Some(request.request_id) {
                continue;
            }
            if let Some(error) = response.get("error") {
                return Err(format!("MCP server returned an error: {error}"));
            }
            return response
                .get("result")
                .cloned()
                .ok_or_else(|| "MCP response had neither result nor error".into());
        }
    })
    .await;
    let _ = service.proxy.set_scope(None, 0).await;
    match result {
        Ok(Ok(result)) => McpRequestResult::Completed(result),
        Ok(Err(error)) => McpRequestResult::Failed(error),
        Err(_) => McpRequestResult::Failed("MCP server request timed out".into()),
    }
}

#[cfg(target_os = "linux")]
async fn read_mcp_line<R>(reader: &mut R, limit: usize) -> std::io::Result<Option<Vec<u8>>>
where
    R: tokio::io::AsyncBufRead + Unpin,
{
    use tokio::io::AsyncBufReadExt;
    let mut line = Vec::new();
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return if line.is_empty() { Ok(None) } else { Ok(Some(line)) };
        }
        let take = available
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(available.len(), |position| position + 1);
        if line.len().saturating_add(take) > limit {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "MCP server response exceeded the 8 MiB frame limit",
            ));
        }
        let ended = available.get(take.saturating_sub(1)) == Some(&b'\n');
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        if ended {
            return Ok(Some(line));
        }
    }
}

/// Run one admitted background shell request and stream its output directly to
/// the daemon-owned job spool. The outer supervisor owns this process's
/// lifetime and resource cgroup.
#[cfg(target_os = "linux")]
pub async fn run_shell_job_stdio() -> Result<i32, String> {
    run_shell_job_stdio_with_broker_and_host(
        Arc::new(UnavailableWorkerBrokerConnector),
        Arc::new(NoopWorkerRuntimeHost),
    )
    .await
}

/// Run one background shell worker using host-specific broker-network setup.
#[cfg(target_os = "linux")]
pub async fn run_shell_job_stdio_with_host(
    host: Arc<dyn WorkerRuntimeHost>,
) -> Result<i32, String> {
    run_shell_job_stdio_with_broker_and_host(Arc::new(UnavailableWorkerBrokerConnector), host).await
}

/// Run one background shell worker with an explicit broker transport.
#[cfg(target_os = "linux")]
pub async fn run_shell_job_stdio_with_broker_and_host(
    broker: Arc<dyn WorkerBrokerConnector>,
    host: Arc<dyn WorkerRuntimeHost>,
) -> Result<i32, String> {
    use std::process::Stdio;
    use tokio::io::{stderr, stdin, stdout};
    use tokio::process::Command;

    let mut input = stdin();
    let request = neurust::tool::worker::read_request(&mut input).await?;
    validate_builtin_worker_request(&request)?;
    if request.tool.id != crate::worker::SHELL {
        return Err("shell job launcher received a non-shell request".into());
    }
    let config = parse_worker_config::<crate::worker::WrappedShellConfig>(&request)?;
    if !request.input.get("background").and_then(serde_json::Value::as_bool).unwrap_or(false) {
        return Err("shell job launcher requires background=true".into());
    }
    if request.capabilities.workspace != request.tool.workspace {
        return Err("shell job workspace rights do not match the worker contract".into());
    }
    host.prepare_broker_network()?;
    let proxy = start_egress_proxy(&request, broker).await?;
    let context = worker_context(&request, host.as_ref())?;
    let shell_tool: Arc<dyn Tool> = Arc::new(ShellTool::new(config.config.clone()));
    let hardlinked = neurust::tool::worker::hardlinked_write_targets(
        shell_tool.as_ref(),
        &context,
        &request.input,
    )?;
    if !hardlinked.is_empty() && !request.capabilities.allow_hardlink_writes {
        return Err(format!(
            "workspace write blocked: target has hard links and may modify data outside the workspace: {}",
            hardlinked.iter().map(|path| path.display().to_string()).collect::<Vec<_>>().join(", ")
        ));
    }
    let cwd_value = request
        .input
        .get("cwd")
        .or_else(|| request.input.get("workdir"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or(".");
    let cwd = neurust::tool::resolve_path(&context.cwd, context.identity.paths().home(), cwd_value);
    if neurust::tool::normalize(&cwd).strip_prefix(&context.workspace_root).is_err() {
        return Err("background shell cwd is outside the granted workspace".into());
    }
    let mut command = if let Some(executable) =
        request.input.get("executable").and_then(serde_json::Value::as_str)
    {
        let mut command = Command::new(executable);
        let args = request
            .input
            .get("args")
            .and_then(serde_json::Value::as_array)
            .ok_or_else(|| "structured shell args must be an array".to_owned())?;
        let args = args
            .iter()
            .map(|arg| {
                arg.as_str().ok_or_else(|| "structured shell args must be strings".to_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;
        command.args(args);
        command
    } else {
        let text = request
            .input
            .get("command")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| "background shell request has no command".to_owned())?;
        let mut command = Command::new(neurust_tools_shell_program(&config.config));
        command.args(neurust_tools_shell_args(&config.config, text));
        command
    };
    let mut child = command
        .current_dir(cwd)
        .env("ALL_PROXY", &proxy.proxy_url)
        .env("all_proxy", &proxy.proxy_url)
        .env("HTTP_PROXY", &proxy.proxy_url)
        .env("http_proxy", &proxy.proxy_url)
        .env("HTTPS_PROXY", &proxy.proxy_url)
        .env("https_proxy", &proxy.proxy_url)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|error| format!("cannot start background shell command: {error}"))?;
    let mut child_stdout = child.stdout.take().ok_or("shell stdout was not piped")?;
    let mut child_stderr = child.stderr.take().ok_or("shell stderr was not piped")?;
    let output_limit =
        Arc::new(std::sync::atomic::AtomicUsize::new(request.capabilities.output_bytes as usize));
    let mut output = stdout();
    let mut errors = stderr();
    let stdout_limit = Arc::clone(&output_limit);
    let stdout_task =
        tokio::spawn(
            async move { stream_capped(&mut child_stdout, &mut output, stdout_limit).await },
        );
    let stderr_task =
        tokio::spawn(
            async move { stream_capped(&mut child_stderr, &mut errors, output_limit).await },
        );
    let status = child
        .wait()
        .await
        .map_err(|error| format!("cannot wait for background shell command: {error}"))?;
    stdout_task.await.map_err(|error| error.to_string())??;
    stderr_task.await.map_err(|error| error.to_string())??;
    proxy.abort();
    Ok(status.code().unwrap_or(1))
}

#[cfg(target_os = "linux")]
fn neurust_tools_shell_program(config: &neurust::config::ShellConfig) -> String {
    crate::tool::shell::shell_program(config)
}

#[cfg(target_os = "linux")]
fn neurust_tools_shell_args(config: &neurust::config::ShellConfig, command: &str) -> Vec<String> {
    crate::tool::shell::shell_args(config, command)
}

#[cfg(target_os = "linux")]
async fn stream_capped<R, W>(
    reader: &mut R,
    writer: &mut W,
    remaining: Arc<std::sync::atomic::AtomicUsize>,
) -> Result<(), String>
where
    R: tokio::io::AsyncRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut buffer = [0_u8; 8192];
    loop {
        let count = reader.read(&mut buffer).await.map_err(|error| error.to_string())?;
        if count == 0 {
            return writer.flush().await.map_err(|error| error.to_string());
        }
        let allowed = remaining
            .try_update(
                std::sync::atomic::Ordering::AcqRel,
                std::sync::atomic::Ordering::Acquire,
                |left| Some(left.saturating_sub(count)),
            )
            .unwrap_or_default()
            .min(count);
        if allowed > 0 {
            writer.write_all(&buffer[..allowed]).await.map_err(|error| error.to_string())?;
        }
    }
}

async fn run_worker_stream<R, W>(
    input: &mut R,
    output: &mut W,
    broker: Arc<dyn WorkerBrokerConnector>,
    host: Arc<dyn WorkerRuntimeHost>,
) -> Result<(), String>
where
    R: tokio::io::AsyncRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin,
{
    let mut session_id: Option<String> = None;
    let mut browser_proxy: Option<ScopedSocks5Proxy> = None;
    let mut browser_tool: Option<Arc<BrowserTool>> = None;
    while let Some(request) = read_request_or_eof(&mut *input).await? {
        let response = if session_id
            .as_ref()
            .is_some_and(|session_id| session_id != &request.session_id)
        {
            setup_failure(&request, "worker channel cannot change its host-assigned session")
        } else {
            session_id.get_or_insert_with(|| request.session_id.clone());
            if let Err(error) = validate_builtin_worker_request(&request) {
                let response = setup_failure(&request, &error);
                write_response(&mut *output, &request, &response).await?;
                continue;
            }
            if request.tool.id == crate::worker::BROWSER {
                let direct_broker = host.supports_intercepted_http_egress();
                let proxy_url = if direct_broker {
                    None
                } else {
                    if let Err(error) = host.prepare_broker_network() {
                        let response = setup_failure(&request, &error);
                        write_response(&mut *output, &request, &response).await?;
                        continue;
                    }
                    if browser_proxy.is_none() {
                        let connector = Arc::clone(&broker);
                        browser_proxy = match start_scoped_socks5_proxy(move || {
                            let connector = Arc::clone(&connector);
                            async move { connector.connect().await }
                        })
                        .await
                        {
                            Ok(proxy) => Some(proxy),
                            Err(error) => {
                                let response = setup_failure(&request, &error);
                                write_response(&mut *output, &request, &response).await?;
                                continue;
                            }
                        };
                    }
                    Some(format!(
                        "socks5h://{}",
                        browser_proxy.as_ref().expect("browser proxy was initialized").address()
                    ))
                };
                let config = parse_worker_config::<crate::worker::BrowserConfig>(&request)
                    .expect("validated browser worker config");
                let tool = browser_tool
                    .get_or_insert_with(|| {
                        let tool = BrowserTool::new(config.default_timeout_ms);
                        Arc::new(match proxy_url.as_deref() {
                            Some(proxy) => {
                                tool.with_worker_proxy(proxy.replacen("socks5h://", "socks5://", 1))
                            }
                            None => tool,
                        })
                    })
                    .clone();
                let tool = if direct_broker {
                    Arc::new(tool.as_ref().clone().with_worker_egress(
                        crate::worker_http::WorkerFetchEgress {
                            connector: Arc::clone(&broker),
                            execution_id: request.execution_id.clone(),
                            fence_generation: request.fence_generation,
                        },
                    ))
                } else {
                    tool
                };
                if let Err(error) = freeze_browser_tabs(&tool).await {
                    setup_failure(
                        &request,
                        &format!("cannot freeze inactive browser tabs: {error}"),
                    )
                } else if let Some(proxy) = browser_proxy.as_ref()
                    && let Err(error) = proxy
                        .set_scope(Some(request.execution_id.clone()), request.fence_generation)
                        .await
                {
                    setup_failure(&request, &error)
                } else {
                    let response = run_request_with_proxy(
                        request.clone(),
                        proxy_url,
                        Some(tool.clone()),
                        Arc::clone(&broker),
                        Arc::clone(&host),
                    )
                    .await;
                    let freeze_result = freeze_browser_tabs(&tool).await;
                    let revoke_result = match browser_proxy.as_ref() {
                        Some(proxy) => proxy.set_scope(None, 0).await,
                        None => Ok(()),
                    };
                    match (freeze_result, revoke_result) {
                        (_, Err(error)) => setup_failure(
                            &request,
                            &format!("cannot revoke browser egress scope: {error}"),
                        ),
                        (Err(error), Ok(())) => setup_failure(
                            &request,
                            &format!("cannot freeze browser tabs after call: {error}"),
                        ),
                        (Ok(()), Ok(())) => response,
                    }
                }
            } else {
                run_request_with_proxy(
                    request.clone(),
                    None,
                    None,
                    Arc::clone(&broker),
                    Arc::clone(&host),
                )
                .await
            }
        };
        write_response(&mut *output, &request, &response).await?;
    }
    if let Some(proxy) = browser_proxy {
        proxy.shutdown().await?;
    }
    Ok(())
}

/// Execute one allowlisted worker request. Exported for protocol tests and
/// alternate host launchers; it never accepts a host `ToolContext`.
pub async fn run_request(request: WorkerRequest) -> WorkerResponse {
    run_request_with_broker(request, Arc::new(UnavailableWorkerBrokerConnector)).await
}

/// Execute one request using a host-provided egress broker transport.
pub async fn run_request_with_broker(
    request: WorkerRequest,
    broker: Arc<dyn WorkerBrokerConnector>,
) -> WorkerResponse {
    run_request_with_proxy(request, None, None, broker, Arc::new(NoopWorkerRuntimeHost)).await
}

async fn run_request_with_proxy(
    request: WorkerRequest,
    persistent_proxy_url: Option<String>,
    persistent_browser_tool: Option<Arc<BrowserTool>>,
    broker: Arc<dyn WorkerBrokerConnector>,
    host: Arc<dyn WorkerRuntimeHost>,
) -> WorkerResponse {
    let response = |outcome| WorkerResponse {
        protocol: PROTOCOL_VERSION,
        execution_id: request.execution_id.clone(),
        fence_generation: request.fence_generation,
        call_id: request.call_id.clone(),
        outcome,
    };

    if let Err(error) = validate_builtin_worker_request(&request) {
        return response(WorkerOutcome::Failed { kind: WorkerFailureKind::Setup, message: error });
    }

    let network_tool = request.tool.id == crate::worker::BROWSER
        || (request.tool.id == crate::worker::SHELL && !request.capabilities.egress.is_empty());
    if network_tool
        && persistent_browser_tool.is_none()
        && !host.supports_intercepted_http_egress()
        && let Err(error) = host.prepare_broker_network()
    {
        return response(WorkerOutcome::Failed { kind: WorkerFailureKind::Setup, message: error });
    }

    let context = match worker_context(&request, host.as_ref()) {
        Ok(context) => context,
        Err(error) => {
            return response(WorkerOutcome::Failed {
                kind: WorkerFailureKind::Setup,
                message: error,
            });
        }
    };

    if request.tool.id == crate::worker::FORMATTER {
        let Ok(settings) = parse_worker_config::<crate::worker::FormatterConfig>(&request) else {
            return response(WorkerOutcome::Failed {
                kind: WorkerFailureKind::Setup,
                message: "formatter worker config is invalid".into(),
            });
        };
        let relative = request
            .input
            .get("path")
            .and_then(serde_json::Value::as_str)
            .expect("validated formatter target");
        let path = context.workspace_root.join(relative);
        let bom = request
            .input
            .get("bom")
            .and_then(serde_json::Value::as_bool)
            .expect("validated formatter marker state");
        let formatted = crate::tool::formatter::format_file(
            &settings.config,
            &path,
            &context.workspace_root,
            bom,
        );
        let output = match formatted {
            Some(formatted) => ToolOutput {
                text: format!("Reformatted by {}.", formatted.name),
                attachments: Vec::new(),
                metadata: serde_json::json!({
                    "formatted": formatted.name,
                    "content": formatted.content,
                }),
            },
            None => ToolOutput {
                text: "Formatter completed without changing the target.".to_owned(),
                attachments: Vec::new(),
                metadata: serde_json::json!({"formatted": null}),
            },
        };
        return response(WorkerOutcome::Completed { output });
    }

    let mut call_proxy = None;
    let broker_intercept =
        request.tool.id == crate::worker::BROWSER && host.supports_intercepted_http_egress();
    let proxy_url = if network_tool && !broker_intercept {
        if let Some(proxy_url) = persistent_proxy_url {
            Some(proxy_url)
        } else {
            match start_egress_proxy(&request, Arc::clone(&broker)).await {
                Ok(proxy) => {
                    let proxy_url = proxy.proxy_url.clone();
                    call_proxy = Some(proxy);
                    Some(proxy_url)
                }
                Err(error) => {
                    return response(WorkerOutcome::Failed {
                        kind: WorkerFailureKind::Setup,
                        message: error,
                    });
                }
            }
        }
    } else {
        None
    };

    let tool: Arc<dyn Tool> = match request.tool.id.as_str() {
        crate::worker::READ if request.tool.config.is_null() => Arc::new(ReadTool),
        crate::worker::GLOB if request.tool.config.is_null() => Arc::new(GlobTool),
        crate::worker::GREP if request.tool.config.is_null() => Arc::new(GrepTool),
        crate::worker::WRITE => {
            match parse_worker_config::<crate::worker::WrappedFormatterConfig>(&request) {
                Ok(config) => Arc::new(WriteTool::new(config.formatter)),
                Err(error) => {
                    return response(WorkerOutcome::Failed {
                        kind: WorkerFailureKind::Setup,
                        message: error,
                    });
                }
            }
        }
        crate::worker::EDIT => {
            match parse_worker_config::<crate::worker::WrappedFormatterConfig>(&request) {
                Ok(config) => Arc::new(EditTool::new(config.formatter)),
                Err(error) => {
                    return response(WorkerOutcome::Failed {
                        kind: WorkerFailureKind::Setup,
                        message: error,
                    });
                }
            }
        }
        crate::worker::PATCH => {
            match parse_worker_config::<crate::worker::WrappedFormatterConfig>(&request) {
                Ok(config) => Arc::new(PatchTool::new(config.formatter)),
                Err(error) => {
                    return response(WorkerOutcome::Failed {
                        kind: WorkerFailureKind::Setup,
                        message: error,
                    });
                }
            }
        }
        crate::worker::SHELL => {
            match parse_worker_config::<crate::worker::WrappedShellConfig>(&request) {
                Ok(config) => {
                    let tool = ShellTool::new(config.config);
                    Arc::new(match proxy_url {
                        Some(proxy) => tool.with_worker_proxy(proxy),
                        None => tool,
                    })
                }
                Err(error) => {
                    return response(WorkerOutcome::Failed {
                        kind: WorkerFailureKind::Setup,
                        message: error,
                    });
                }
            }
        }
        crate::worker::WEBFETCH => {
            match parse_worker_config::<crate::worker::WebFetchConfig>(&request) {
                Ok(config) => Arc::new(
                    WebFetchTool::new(config.default_timeout_ms, config.user_agent)
                        .with_worker_egress(
                            Arc::clone(&broker),
                            request.execution_id.clone(),
                            request.fence_generation,
                        ),
                ),
                Err(error) => {
                    return response(WorkerOutcome::Failed {
                        kind: WorkerFailureKind::Setup,
                        message: error,
                    });
                }
            }
        }
        crate::worker::WEBSEARCH => {
            match parse_worker_config::<crate::worker::WebSearchWorkerConfig>(&request) {
                Ok(config) => {
                    let registry = crate::search::from_worker_config_with_egress(
                        &config,
                        Arc::clone(&broker),
                        request.execution_id.clone(),
                        request.fence_generation,
                    );
                    Arc::new(WebSearchTool::new(registry))
                }
                Err(error) => {
                    return response(WorkerOutcome::Failed {
                        kind: WorkerFailureKind::Setup,
                        message: error,
                    });
                }
            }
        }
        crate::worker::BROWSER => {
            match parse_worker_config::<crate::worker::BrowserConfig>(&request) {
                Ok(config) => persistent_browser_tool.unwrap_or_else(|| {
                    Arc::new(BrowserTool::new(config.default_timeout_ms).with_worker_proxy(
                        proxy_url.as_ref().expect("network tool proxy").replacen(
                            "socks5h://",
                            "socks5://",
                            1,
                        ),
                    ))
                }),
                Err(error) => {
                    return response(WorkerOutcome::Failed {
                        kind: WorkerFailureKind::Setup,
                        message: error,
                    });
                }
            }
        }
        _ => {
            return response(WorkerOutcome::Failed {
                kind: WorkerFailureKind::Setup,
                message: format!(
                    "worker id `{}` is not registered by this runtime",
                    request.tool.id
                ),
            });
        }
    };
    if request.tool.id == crate::worker::READ
        && let Some(path) = request.input.get("path").and_then(serde_json::Value::as_str)
    {
        let resolved =
            neurust::tool::resolve_path(&context.cwd, context.identity.paths().home(), path);
        let relative = resolved
            .canonicalize()
            .unwrap_or_else(|_| neurust::tool::normalize(&resolved))
            .strip_prefix(
                context
                    .workspace_root
                    .canonicalize()
                    .unwrap_or_else(|_| neurust::tool::normalize(&context.workspace_root)),
            )
            .ok()
            .map(std::path::Path::to_path_buf);
        if neurust::tool::worker::is_sensitive_workspace_file(&context.workspace_root, &resolved)
            && !relative
                .as_ref()
                .is_some_and(|path| request.capabilities.sensitive_read_paths.contains(path))
        {
            return response(WorkerOutcome::Failed {
                kind: WorkerFailureKind::Tool,
                message: "reading this common secret file requires explicit approval".into(),
            });
        }
    }
    let hardlinked = match neurust::tool::worker::hardlinked_write_targets(
        tool.as_ref(),
        &context,
        &request.input,
    ) {
        Ok(paths) => paths,
        Err(error) => {
            if let Some(proxy) = call_proxy {
                proxy.abort();
            }
            return response(WorkerOutcome::Failed {
                kind: WorkerFailureKind::Setup,
                message: error,
            });
        }
    };
    if !hardlinked.is_empty() && !request.capabilities.allow_hardlink_writes {
        if let Some(proxy) = call_proxy {
            proxy.abort();
        }
        return response(WorkerOutcome::Failed {
            kind: WorkerFailureKind::Setup,
            message: format!(
                "workspace write blocked: target has hard links and may modify data outside the workspace: {}",
                hardlinked
                    .iter()
                    .map(|path| path.display().to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        });
    }
    let result = tool.execute(&context, request.input.clone()).await;

    if let Some(proxy) = call_proxy {
        proxy.abort();
    }

    match result {
        Ok(output) => response(WorkerOutcome::Completed { output }),
        Err(error) => response(WorkerOutcome::Failed {
            kind: WorkerFailureKind::Tool,
            message: bounded_error(error.to_string()),
        }),
    }
}

fn parse_worker_config<T: serde::de::DeserializeOwned>(
    request: &WorkerRequest,
) -> Result<T, String> {
    serde_json::from_value(request.tool.config.clone())
        .map_err(|error| format!("worker `{}` config is invalid: {error}", request.tool.id))
}

fn validate_builtin_worker_request(request: &WorkerRequest) -> Result<(), String> {
    crate::worker::validate_request(request)
}

fn setup_failure(request: &WorkerRequest, message: &str) -> WorkerResponse {
    WorkerResponse {
        protocol: PROTOCOL_VERSION,
        execution_id: request.execution_id.clone(),
        fence_generation: request.fence_generation,
        call_id: request.call_id.clone(),
        outcome: WorkerOutcome::Failed {
            kind: WorkerFailureKind::Setup,
            message: bounded_error(message.to_owned()),
        },
    }
}

struct EgressProxy {
    proxy_url: String,
    task: tokio::task::JoinHandle<()>,
}

impl EgressProxy {
    fn abort(self) {
        self.task.abort();
    }
}

impl Drop for EgressProxy {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn start_egress_proxy(
    request: &WorkerRequest,
    broker: Arc<dyn WorkerBrokerConnector>,
) -> Result<EgressProxy, String> {
    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .map_err(|error| format!("cannot start private egress listener: {error}"))?;
    let address = listener
        .local_addr()
        .map_err(|error| format!("cannot inspect private egress listener: {error}"))?;
    let execution_id = request.execution_id.clone();
    let fence_generation = request.fence_generation;
    let task = tokio::spawn(async move {
        loop {
            let Ok((client, _)) = listener.accept().await else { break };
            let execution_id = execution_id.clone();
            let broker = Arc::clone(&broker);
            tokio::spawn(async move {
                let Ok(broker) = broker.connect().await else { return };
                let _ = neurust::tool::worker::serve_socks5_connection(
                    client,
                    broker,
                    &execution_id,
                    fence_generation,
                )
                .await;
            });
        }
    });
    Ok(EgressProxy { proxy_url: format!("socks5h://{address}"), task })
}

fn worker_context(
    request: &WorkerRequest,
    host: &dyn WorkerRuntimeHost,
) -> Result<ToolContext, String> {
    #[cfg(windows)]
    let workspace_root = if request.capabilities.workspace == WorkspaceAccess::None {
        None
    } else {
        let root = host
            .worker_workspace_root()
            .or_else(|| std::env::var_os("NEURUST_WORKSPACE_ROOT").map(std::path::PathBuf::from))
            .ok_or_else(|| "host did not provide the restricted workspace root".to_owned())?;
        if !root.is_absolute() {
            return Err("host-provided workspace root must be absolute".into());
        }
        Some(root)
    };
    #[cfg(unix)]
    let workspace_root = host.worker_workspace_root();
    #[cfg(not(any(unix, windows)))]
    let workspace_root = None;
    let host_filesystem = host_workspace_filesystem(request, host, workspace_root.as_deref())?;
    #[cfg(windows)]
    if host_filesystem.is_none() && !request.capabilities.external_workspace_roots.is_empty() {
        return Err("external workspace roots require a host-provided filesystem capability".into());
    }

    #[cfg(unix)]
    let preopened_roots = if host_filesystem.is_some() {
        if std::env::var_os("NEURUST_WORKSPACE_FD").is_some()
            || std::env::var_os("NEURUST_EXTERNAL_WORKSPACE_FDS").is_some()
        {
            return Err(
                "host workspace filesystem cannot be combined with inherited workspace descriptors"
                    .into(),
            );
        }
        None
    } else if request.capabilities.workspace == WorkspaceAccess::None {
        if std::env::var_os("NEURUST_WORKSPACE_FD").is_some()
            || std::env::var_os("NEURUST_EXTERNAL_WORKSPACE_FDS").is_some()
        {
            return Err("workspace descriptors were supplied without workspace access".into());
        }
        None
    } else {
        let origin = request
            .capabilities
            .workspace_origin
            .as_deref()
            .ok_or_else(|| "worker request is missing its workspace identity".to_owned())?;
        inherited_workspace_roots(origin, &request.capabilities.external_workspace_roots)?
    };
    #[cfg(windows)]
    let preopened_roots = None;
    #[cfg(not(any(unix, windows)))]
    let preopened_roots = None;

    let (preopened_root, external_roots) =
        preopened_roots.map_or((None, Vec::new()), |(root, external)| (Some(root), external));
    worker_context_with_preopened_roots(
        request,
        preopened_root,
        external_roots,
        workspace_root,
        host.worker_scratch_directory(),
        host_filesystem,
    )
}

fn host_workspace_filesystem(
    request: &WorkerRequest,
    host: &dyn WorkerRuntimeHost,
    workspace_root: Option<&std::path::Path>,
) -> Result<Option<Arc<dyn neurust::tool::WorkspaceFs>>, String> {
    if request.capabilities.workspace == WorkspaceAccess::None {
        return Ok(None);
    }
    let workspace_root = workspace_root
        .ok_or_else(|| "host did not provide the workspace namespace path".to_owned())?;
    let workspace_origin = request
        .capabilities
        .workspace_origin
        .clone()
        .ok_or_else(|| "worker request is missing its workspace identity".to_owned())?;
    let target = match request.capabilities.workspace {
        WorkspaceAccess::TargetWrite => Some(
            neurust::tool::WorkspacePath::new(
                request
                    .input
                    .get("path")
                    .and_then(serde_json::Value::as_str)
                    .ok_or_else(|| "the formatter target is missing".to_owned())?,
            )
            .map_err(|error| format!("invalid formatter target capability: {error}"))?,
        ),
        WorkspaceAccess::None | WorkspaceAccess::ReadOnly | WorkspaceAccess::ReadWrite => None,
    };
    let sensitive_read_paths = request
        .capabilities
        .sensitive_read_paths
        .iter()
        .map(neurust::tool::WorkspacePath::new)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("invalid sensitive workspace capability: {error}"))?;
    let capability = WorkspaceFsRequest {
        workspace_root: workspace_root.to_path_buf(),
        workspace_origin,
        access: request.capabilities.workspace,
        target,
        sensitive_read_paths,
        external_roots: request.capabilities.external_workspace_roots.clone(),
        allow_hardlink_writes: request.capabilities.allow_hardlink_writes,
    };
    let filesystem = host.open_workspace_filesystem(&capability)?;
    #[cfg(windows)]
    if filesystem.is_none() {
        return Err(
            "Windows workers require a daemon-brokered workspace filesystem; direct workspace access is disabled"
                .into(),
        );
    }
    Ok(filesystem)
}

#[cfg(all(test, unix))]
fn worker_context_with_preopened_root(
    request: &WorkerRequest,
    preopened_root: Option<std::fs::File>,
) -> Result<ToolContext, String> {
    worker_context_with_preopened_roots(request, preopened_root, Vec::new(), None, None, None)
}

fn worker_context_with_preopened_roots(
    request: &WorkerRequest,
    preopened_root: Option<std::fs::File>,
    preopened_external_roots: PreopenedExternalRoots,
    workspace_root_override: Option<std::path::PathBuf>,
    scratch_directory_override: Option<std::path::PathBuf>,
    workspace_fs_override: Option<Arc<dyn neurust::tool::WorkspaceFs>>,
) -> Result<ToolContext, String> {
    if request.capabilities.workspace == WorkspaceAccess::None
        && (preopened_root.is_some()
            || !preopened_external_roots.is_empty()
            || workspace_fs_override.is_some())
    {
        return Err("workspace capability was supplied without workspace access".into());
    }
    if workspace_root_override.as_ref().is_some_and(|path| !path.is_absolute()) {
        return Err("host-provided workspace namespace path must be absolute".into());
    }
    if scratch_directory_override.as_ref().is_some_and(|path| !path.is_absolute()) {
        return Err("host-provided worker scratch path must be absolute".into());
    }
    #[cfg(unix)]
    {
        if let Some(root) = preopened_root.as_ref() {
            if preopened_external_roots.len() != request.capabilities.external_workspace_roots.len()
                || preopened_external_roots
                    .iter()
                    .zip(&request.capabilities.external_workspace_roots)
                    .any(|(opened, expected)| &opened.root != expected)
            {
                return Err(
                    "preopened external descriptors do not match the admitted workspace roots"
                        .into(),
                );
            }
            if !root.metadata().map_err(|error| error.to_string())?.is_dir() {
                return Err("preopened workspace descriptor is not a directory".into());
            }
        } else if !preopened_external_roots.is_empty() {
            return Err("external workspace descriptors require the workspace descriptor".into());
        }
    }
    #[cfg(windows)]
    if preopened_root.is_some() || !preopened_external_roots.is_empty() {
        return Err("Windows worker does not accept inherited workspace descriptors".into());
    }

    let sensitive_read_paths = request
        .capabilities
        .sensitive_read_paths
        .iter()
        .map(neurust::tool::WorkspacePath::new)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("invalid sensitive workspace capability: {error}"))?;
    let filesystem_confined = worker_filesystem_is_confined(
        std::env::var_os("NEURUST_WORKER_NO_AMBIENT_FILESYSTEM").as_deref(),
    );
    let scratch = if filesystem_confined && cfg!(unix) {
        // The host has confined the worker's ambient filesystem. The workspace
        // path is presentation-only; tools use the injected descriptor-backed
        // WorkspaceFs for all project access.
        workspace_root_override.clone().unwrap_or_else(|| std::path::PathBuf::from("/workspace"))
    } else if let Some(scratch) = scratch_directory_override {
        scratch
    } else {
        #[cfg(windows)]
        {
            let scratch = std::env::var_os("NEURUST_WORKER_SCRATCH")
                .map(std::path::PathBuf::from)
                .ok_or_else(|| "host did not provide a restricted worker scratch directory")?;
            if !scratch.is_absolute() {
                return Err("host-provided worker scratch directory must be absolute".into());
            }
            scratch
        }
        #[cfg(not(windows))]
        {
            std::env::var_os("TMPDIR")
                .map(std::path::PathBuf::from)
                .unwrap_or_else(|| std::path::PathBuf::from("/tmp"))
                .join("neurust-worker")
        }
    };
    if !filesystem_confined {
        std::fs::create_dir_all(&scratch)
            .map_err(|error| format!("cannot create private worker scratch directory: {error}"))?;
    }
    let identity = neurust::identity::Identity::under(
        "neurust-worker",
        env!("CARGO_PKG_VERSION"),
        &scratch,
        &scratch,
    );
    let (workspace, workspace_fs) = match request.capabilities.workspace {
        WorkspaceAccess::None => (scratch.clone(), None),
        WorkspaceAccess::ReadOnly | WorkspaceAccess::ReadWrite => {
            let path = workspace_root_override
                .clone()
                .unwrap_or_else(|| std::path::PathBuf::from("/workspace"));
            let workspace_origin = request
                .capabilities
                .workspace_origin
                .as_deref()
                .ok_or_else(|| "worker request is missing its workspace identity".to_owned())?;
            let workspace_fs = match workspace_fs_override {
                Some(filesystem) => filesystem,
                None => open_request_workspace_fs(
                    &path,
                    workspace_origin,
                    request.capabilities.workspace,
                    None,
                    sensitive_read_paths.clone(),
                    request.capabilities.external_workspace_roots.clone(),
                    request.capabilities.allow_hardlink_writes,
                    preopened_root,
                    preopened_external_roots,
                )
                .map_err(|error| format!("cannot open descriptor-backed workspace: {error}"))?,
            };
            (path, Some(workspace_fs))
        }
        WorkspaceAccess::TargetWrite => {
            let path = workspace_root_override
                .clone()
                .unwrap_or_else(|| std::path::PathBuf::from("/workspace"));
            let target = request
                .input
                .get("path")
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| "the formatter target is missing".to_owned())?;
            let target = neurust::tool::WorkspacePath::new(target)
                .map_err(|error| format!("invalid formatter target capability: {error}"))?;
            let workspace_origin =
                request.capabilities.workspace_origin.as_deref().ok_or_else(|| {
                    "formatter request is missing its workspace identity".to_owned()
                })?;
            let workspace_fs = match workspace_fs_override {
                Some(filesystem) => filesystem,
                None => open_request_workspace_fs(
                    &path,
                    workspace_origin,
                    WorkspaceAccess::TargetWrite,
                    Some(target),
                    sensitive_read_paths,
                    request.capabilities.external_workspace_roots.clone(),
                    request.capabilities.allow_hardlink_writes,
                    preopened_root,
                    preopened_external_roots,
                )
                .map_err(|error| {
                    format!("cannot open descriptor-backed formatter workspace: {error}")
                })?,
            };
            (path, Some(workspace_fs))
        }
    };
    Ok(ToolContext {
        workspace_fs,
        session_id: request.session_id.clone(),
        message_id: request.call_id.clone(),
        call_id: request.call_id.clone(),
        agent: neurust::agent::Agent::fallback(),
        cwd: workspace.clone(),
        workspace_root: workspace,
        bus: neurust::bus::Bus::new(16),
        permissions: None,
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        identity: Arc::new(identity),
    })
}

fn worker_filesystem_is_confined(value: Option<&std::ffi::OsStr>) -> bool {
    value == Some(std::ffi::OsStr::new("1"))
}

async fn freeze_browser_tabs(tool: &BrowserTool) -> Result<(), String> {
    #[cfg(unix)]
    {
        tool.freeze_tabs().await.map_err(|error| error.to_string())
    }
    #[cfg(not(unix))]
    {
        let _ = tool;
        Err("persistent browser tab suspension is unavailable on this platform".into())
    }
}

fn open_request_workspace_fs(
    root: &std::path::Path,
    origin: &std::path::Path,
    access: WorkspaceAccess,
    target: Option<neurust::tool::WorkspacePath>,
    sensitive_read_paths: Vec<neurust::tool::WorkspacePath>,
    external_roots: Vec<neurust::tool::worker::ExternalWorkspaceRoot>,
    allow_hardlink_writes: bool,
    preopened_root: Option<std::fs::File>,
    preopened_external_roots: PreopenedExternalRoots,
) -> std::io::Result<Arc<dyn neurust::tool::WorkspaceFs>> {
    #[cfg(unix)]
    {
        let _ = allow_hardlink_writes;
        if let Some(root_descriptor) = preopened_root {
            return crate::tool::workspace_fs_from_open_roots(
                root_descriptor,
                root,
                origin,
                access,
                target,
                sensitive_read_paths,
                preopened_external_roots,
            );
        }
        if !preopened_external_roots.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "external workspace descriptors require the workspace descriptor",
            ));
        }
        if !root.is_dir() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "the granted workspace is not mounted",
            ));
        }
        let rights = match (access, target) {
            (WorkspaceAccess::ReadOnly, None) => super::tool::workspace_fs::Rights::ReadOnly,
            (WorkspaceAccess::ReadWrite, None) => super::tool::workspace_fs::Rights::ReadWrite,
            (WorkspaceAccess::TargetWrite, Some(target)) => {
                super::tool::workspace_fs::Rights::TargetWrite(target)
            }
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "workspace access and target do not match",
                ));
            }
        };
        super::tool::workspace_fs::open_with_roots(
            root,
            origin,
            rights,
            sensitive_read_paths,
            external_roots,
        )
    }
    #[cfg(windows)]
    {
        if preopened_root.is_some() || !preopened_external_roots.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "Windows worker filesystem uses the host-supplied workspace root, not inherited descriptors",
            ));
        }
        crate::tool::open_workspace_fs(
            root,
            origin,
            access,
            target,
            sensitive_read_paths,
            external_roots,
            allow_hardlink_writes,
        )
    }
}

fn bounded_error(mut message: String) -> String {
    const LIMIT: usize = 12 * 1024;
    if message.len() > LIMIT {
        let mut end = LIMIT;
        while !message.is_char_boundary(end) {
            end -= 1;
        }
        message.truncate(end);
    }
    message
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust::tool::NetworkDestination;
    use neurust::tool::worker::{
        CapabilityManifest, DefaultResourceLimits, WorkerSpec, read_response, write_request,
    };

    #[test]
    fn host_filesystem_confinement_flag_is_exact() {
        assert!(worker_filesystem_is_confined(Some(std::ffi::OsStr::new("1"))));
        assert!(!worker_filesystem_is_confined(None));
        assert!(!worker_filesystem_is_confined(Some(std::ffi::OsStr::new("true"))));
        assert!(!worker_filesystem_is_confined(Some(std::ffi::OsStr::new("0"))));
    }

    fn request(workspace: WorkspaceAccess) -> WorkerRequest {
        WorkerRequest {
            protocol: PROTOCOL_VERSION,
            execution_id: "exec_test".into(),
            fence_generation: 4,
            session_id: "ses_test".into(),
            call_id: "call_test".into(),
            tool: WorkerSpec::new(
                crate::worker::WEBFETCH,
                serde_json::json!({
                    "default_timeout_ms": 30_000,
                    "user_agent": "test-agent/1",
                }),
                workspace,
                DefaultResourceLimits {
                    memory_bytes: 256 * 1024 * 1024,
                    process_count: 1,
                    output_bytes: 256 * 1024,
                },
                30_000,
                120_000,
            ),
            input: serde_json::json!({"url": "https://example.test/"}),
            policy_generation: 2,
            capabilities: CapabilityManifest {
                workspace,
                workspace_origin: None,
                sensitive_read_paths: Vec::new(),
                external_workspace_roots: Vec::new(),
                allow_hardlink_writes: false,
                egress: vec![NetworkDestination { host: "example.test".into(), port: 443 }],
                timeout_ms: 30_000,
                memory_bytes: 256 * 1024 * 1024,
                process_count: 1,
                output_bytes: 256 * 1024,
            },
        }
    }

    struct ExplicitRuntimePaths {
        workspace_root: std::path::PathBuf,
        scratch_directory: std::path::PathBuf,
        workspace_request: std::sync::Arc<std::sync::Mutex<Option<WorkspaceFsRequest>>>,
    }

    impl WorkerRuntimeHost for ExplicitRuntimePaths {
        fn prepare_broker_network(&self) -> Result<(), String> {
            Ok(())
        }

        fn open_workspace_filesystem(
            &self,
            request: &WorkspaceFsRequest,
        ) -> Result<Option<Arc<dyn neurust::tool::WorkspaceFs>>, String> {
            if request.access != WorkspaceAccess::ReadOnly || request.target.is_some() {
                return Err("test host received an unexpected workspace scope".into());
            }
            *self.workspace_request.lock().expect("workspace request lock") = Some(request.clone());
            let filesystem = crate::tool::open_read_only_workspace_fs(&request.workspace_root)
                .map_err(|error| format!("cannot open test workspace capability: {error}"))?;
            Ok(Some(filesystem))
        }

        fn worker_workspace_root(&self) -> Option<std::path::PathBuf> {
            Some(self.workspace_root.clone())
        }

        fn worker_scratch_directory(&self) -> Option<std::path::PathBuf> {
            Some(self.scratch_directory.clone())
        }
    }

    #[test]
    fn worker_context_uses_host_supplied_workspace_and_scratch_paths() {
        let workspace = tempfile::tempdir().expect("workspace directory");
        let origin = workspace.path().canonicalize().expect("canonical workspace");
        std::fs::write(origin.join("visible.txt"), b"visible").expect("visible workspace file");
        std::fs::write(origin.join(".env"), b"secret").expect("secret workspace file");
        let scratch = tempfile::tempdir().expect("scratch directory");
        let host = ExplicitRuntimePaths {
            workspace_root: origin.clone(),
            scratch_directory: scratch.path().to_path_buf(),
            workspace_request: std::sync::Arc::default(),
        };
        let mut request = request(WorkspaceAccess::ReadOnly);
        request.capabilities.workspace_origin = Some(origin.clone());
        request.capabilities.sensitive_read_paths = vec![std::path::PathBuf::from(".env")];

        let context = worker_context(&request, &host).expect("worker context");

        assert_eq!(context.workspace_root, origin);
        assert_eq!(context.identity.paths().config_dir, scratch.path().join("config"));
        let workspace_fs = context.workspace_fs.as_ref().expect("host filesystem capability");
        assert_eq!(
            workspace_fs
                .read_file(&neurust::tool::WorkspacePath::new("visible.txt").unwrap())
                .expect("read through host filesystem capability"),
            b"visible"
        );
        assert_eq!(
            workspace_fs
                .read_file(&neurust::tool::WorkspacePath::new(".env").unwrap())
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::PermissionDenied
        );
        let capability = host
            .workspace_request
            .lock()
            .expect("workspace request lock")
            .clone()
            .expect("host receives a scoped workspace request");
        assert_eq!(capability.workspace_root, origin);
        assert_eq!(capability.workspace_origin, origin);
        assert_eq!(capability.access, WorkspaceAccess::ReadOnly);
        assert!(capability.target.is_none());
        assert_eq!(capability.sensitive_read_paths.len(), 1);
        assert_eq!(capability.sensitive_read_paths[0].as_path(), std::path::Path::new(".env"));
        assert!(capability.external_roots.is_empty());
        assert!(!capability.allow_hardlink_writes);
    }

    #[cfg(windows)]
    #[test]
    fn windows_external_workspace_roots_require_a_host_filesystem() {
        struct RuntimePaths {
            workspace: std::path::PathBuf,
            scratch: std::path::PathBuf,
        }

        impl WorkerRuntimeHost for RuntimePaths {
            fn prepare_broker_network(&self) -> Result<(), String> {
                Ok(())
            }

            fn worker_workspace_root(&self) -> Option<std::path::PathBuf> {
                Some(self.workspace.clone())
            }

            fn worker_scratch_directory(&self) -> Option<std::path::PathBuf> {
                Some(self.scratch.clone())
            }
        }

        let workspace = tempfile::tempdir().expect("workspace directory");
        let scratch = tempfile::tempdir().expect("scratch directory");
        let outside = tempfile::tempdir().expect("external directory");
        let workspace_root = workspace.path().canonicalize().expect("canonical workspace");
        let mut request = request(WorkspaceAccess::ReadOnly);
        request.capabilities.workspace_origin = Some(workspace_root.clone());
        request.capabilities.external_workspace_roots.push(
            neurust::tool::worker::ExternalWorkspaceRoot {
                origin: outside.path().canonicalize().expect("canonical external root"),
                alias: ".external".into(),
                exact_file: false,
            },
        );
        let host =
            RuntimePaths { workspace: workspace_root, scratch: scratch.path().to_path_buf() };

        let error = match worker_context(&request, &host) {
            Ok(_) => panic!("default Windows filesystem must not expose external roots"),
            Err(error) => error,
        };

        assert!(error.contains("require a daemon-brokered workspace filesystem"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_workspace_access_requires_a_host_broker() {
        struct RuntimePaths {
            workspace: std::path::PathBuf,
            scratch: std::path::PathBuf,
        }

        impl WorkerRuntimeHost for RuntimePaths {
            fn prepare_broker_network(&self) -> Result<(), String> {
                Ok(())
            }

            fn worker_workspace_root(&self) -> Option<std::path::PathBuf> {
                Some(self.workspace.clone())
            }

            fn worker_scratch_directory(&self) -> Option<std::path::PathBuf> {
                Some(self.scratch.clone())
            }
        }

        let workspace = tempfile::tempdir().expect("workspace directory");
        let scratch = tempfile::tempdir().expect("scratch directory");
        let workspace_root = workspace.path().canonicalize().expect("canonical workspace");
        let mut request = request(WorkspaceAccess::ReadOnly);
        request.capabilities.workspace_origin = Some(workspace_root.clone());
        let host =
            RuntimePaths { workspace: workspace_root, scratch: scratch.path().to_path_buf() };

        let error = match worker_context(&request, &host) {
            Ok(_) => panic!("Windows worker must not open workspace paths directly"),
            Err(error) => error,
        };

        assert!(error.contains("require a daemon-brokered workspace filesystem"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_worker_workspace_fs_enforces_read_only_access() {
        use neurust::tool::WorkspacePath;

        let directory = tempfile::tempdir().expect("workspace directory");
        let origin = directory.path().canonicalize().expect("canonical workspace");
        std::fs::write(origin.join("input.txt"), b"readable").expect("workspace file");
        let workspace = open_request_workspace_fs(
            &origin,
            &origin,
            WorkspaceAccess::ReadOnly,
            None,
            Vec::new(),
            Vec::new(),
            false,
            None,
            Vec::new(),
        )
        .expect("read-only workspace capability");
        let input = WorkspacePath::new("input.txt").expect("workspace-relative path");

        assert_eq!(workspace.read_file(&input).expect("read admitted file"), b"readable");
        assert!(workspace.write_atomic(&input, b"changed").is_err());
        assert_eq!(std::fs::read(origin.join("input.txt")).unwrap(), b"readable");
    }

    fn browser_request(execution_id: &str, call_id: &str) -> WorkerRequest {
        let mut request = request(WorkspaceAccess::None);
        request.execution_id = execution_id.to_owned();
        request.call_id = call_id.to_owned();
        request.tool = WorkerSpec::new(
            crate::worker::BROWSER,
            serde_json::json!({"default_timeout_ms": 5_000}),
            WorkspaceAccess::None,
            DefaultResourceLimits {
                memory_bytes: 1024 * 1024 * 1024,
                process_count: 64,
                output_bytes: 1024 * 1024,
            },
            5_000,
            120_000,
        );
        request.input = serde_json::json!({"url": "file:///private"});
        request.capabilities.egress.clear();
        request.capabilities.memory_bytes = 1024 * 1024 * 1024;
        request.capabilities.process_count = 64;
        request
    }

    struct RejectingBrokerConnector(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl WorkerBrokerConnector for RejectingBrokerConnector {
        fn connect<'a>(&'a self) -> BoxFuture<'a, Result<BoxedWorkerBrokerIo, String>> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async { Err("test broker unavailable".into()) })
        }
    }

    #[tokio::test]
    async fn one_shot_proxy_uses_the_host_broker_connector() {
        use tokio::io::AsyncReadExt;

        let connections = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let broker = Arc::new(RejectingBrokerConnector(Arc::clone(&connections)));
        let proxy = start_egress_proxy(&request(WorkspaceAccess::None), broker)
            .await
            .expect("worker proxy starts");
        let address: std::net::SocketAddr = proxy
            .proxy_url
            .strip_prefix("socks5h://")
            .expect("SOCKS proxy URL")
            .parse()
            .expect("SOCKS proxy address");
        let mut client = tokio::net::TcpStream::connect(address).await.expect("connect to proxy");
        let mut response = [0_u8; 1];
        let closed =
            tokio::time::timeout(std::time::Duration::from_secs(2), client.read(&mut response))
                .await
                .expect("proxy closes when its host connector rejects the channel")
                .expect("read proxy close");

        assert_eq!(closed, 0);
        assert_eq!(connections.load(std::sync::atomic::Ordering::SeqCst), 1);
        drop(proxy);
    }

    #[cfg(unix)]
    #[test]
    fn worker_context_uses_the_preopened_workspace_descriptor() {
        let parent = tempfile::tempdir().expect("parent directory");
        let original = parent.path().join("workspace");
        let moved = parent.path().join("workspace-moved");
        std::fs::create_dir(&original).expect("workspace directory");
        std::fs::write(original.join("file.txt"), b"pinned runtime root").expect("workspace file");
        std::os::unix::fs::symlink(original.join("file.txt"), original.join("absolute-link"))
            .expect("absolute internal symlink");
        let root = std::fs::File::open(&original).expect("preopen workspace directory");
        std::fs::rename(&original, &moved).expect("move workspace path");

        let mut request = request(WorkspaceAccess::ReadWrite);
        request.capabilities.workspace_origin = Some(original);
        let context = worker_context_with_preopened_roots(
            &request,
            Some(root),
            Vec::new(),
            Some(std::path::PathBuf::from("/sandbox/session")),
            None,
            None,
        )
        .expect("worker context");
        assert_eq!(context.workspace_root, std::path::PathBuf::from("/sandbox/session"));
        let workspace_fs = context.workspace_fs.as_ref().expect("workspace capability");
        assert_eq!(
            workspace_fs
                .read_file(&neurust::tool::WorkspacePath::new("absolute-link").unwrap())
                .unwrap(),
            b"pinned runtime root"
        );
        workspace_fs
            .write_atomic(
                &neurust::tool::WorkspacePath::new("updated.txt").unwrap(),
                b"write through descriptor",
            )
            .expect("write through the preopened root");
        assert_eq!(std::fs::read(moved.join("updated.txt")).unwrap(), b"write through descriptor");
    }

    #[test]
    fn worker_context_rejects_relative_host_workspace_paths() {
        let request = request(WorkspaceAccess::None);
        let error = worker_context_with_preopened_roots(
            &request,
            None,
            Vec::new(),
            Some(std::path::PathBuf::from("workspace")),
            None,
            None,
        )
        .err()
        .expect("workspace namespace paths must be absolute");

        assert!(error.contains("must be absolute"));
    }

    #[cfg(unix)]
    #[test]
    fn worker_context_rejects_external_roots_without_descriptors() {
        let parent = tempfile::tempdir().expect("parent directory");
        let workspace = parent.path().join("workspace");
        let outside = parent.path().join("outside");
        std::fs::create_dir(&workspace).expect("workspace directory");
        std::fs::create_dir(&outside).expect("outside directory");
        let root = std::fs::File::open(&workspace).expect("preopen workspace directory");
        let mut request = request(WorkspaceAccess::ReadOnly);
        request.capabilities.workspace_origin = Some(workspace);
        request.capabilities.external_workspace_roots.push(
            neurust::tool::worker::ExternalWorkspaceRoot {
                origin: outside,
                alias: "approved".into(),
                exact_file: false,
            },
        );

        let error = match worker_context_with_preopened_root(&request, Some(root)) {
            Ok(_) => panic!("external roots must fail closed without descriptors"),
            Err(error) => error,
        };
        assert!(error.contains("do not match the admitted workspace roots"));
    }

    #[cfg(unix)]
    #[test]
    fn worker_context_adopts_each_preopened_external_root_by_its_manifest_identity() {
        let parent = tempfile::tempdir().expect("parent directory");
        let workspace = parent.path().join("workspace");
        let outside = parent.path().join("outside.txt");
        std::fs::create_dir(&workspace).expect("workspace directory");
        std::fs::write(&outside, b"external content").expect("external file");
        std::os::unix::fs::symlink(&outside, workspace.join("external-link"))
            .expect("external symlink");
        let root = std::fs::File::open(&workspace).expect("preopen workspace directory");
        let mut request = request(WorkspaceAccess::ReadWrite);
        request.capabilities.workspace_origin = Some(workspace.clone());
        let external_root = neurust::tool::worker::ExternalWorkspaceRoot {
            origin: outside.clone(),
            alias: ".external/approved.txt".into(),
            exact_file: true,
        };
        request.capabilities.external_workspace_roots.push(external_root.clone());

        let context = worker_context_with_preopened_roots(
            &request,
            Some(root),
            vec![crate::tool::OpenedWorkspaceRoot {
                descriptor: std::fs::File::open(&outside).expect("preopen external file"),
                root: external_root,
            }],
            None,
            None,
            None,
        )
        .expect("worker context with external root");
        let workspace_fs = context.workspace_fs.as_ref().expect("workspace capability");
        let external_alias = neurust::tool::WorkspacePath::new(".external/approved.txt").unwrap();
        assert_eq!(workspace_fs.read_file(&external_alias).unwrap(), b"external content");
        assert_eq!(
            workspace_fs
                .read_file(&neurust::tool::WorkspacePath::new("external-link").unwrap())
                .unwrap(),
            b"external content"
        );
        workspace_fs
            .write_atomic(&external_alias, b"updated")
            .expect("write through exact external root");
        assert_eq!(std::fs::read(&outside).unwrap(), b"updated");
    }

    #[tokio::test]
    async fn worker_runtime_rejects_workspace_capabilities_before_setup() {
        let response = run_request(request(WorkspaceAccess::ReadWrite)).await;
        assert!(matches!(
            response.outcome,
            WorkerOutcome::Failed { kind: WorkerFailureKind::Setup, .. }
        ));
    }

    struct RejectBrokerNetworkSetup;

    impl WorkerRuntimeHost for RejectBrokerNetworkSetup {
        fn prepare_broker_network(&self) -> Result<(), String> {
            Err("host setup probe".into())
        }
    }

    #[tokio::test]
    async fn direct_broker_webfetch_skips_worker_socket_setup() {
        let response = run_request_with_proxy(
            request(WorkspaceAccess::None),
            None,
            None,
            Arc::new(UnavailableWorkerBrokerConnector),
            Arc::new(RejectBrokerNetworkSetup),
        )
        .await;
        assert!(!format!("{:?}", response.outcome).contains("host setup probe"));
    }

    #[tokio::test]
    async fn persistent_runtime_returns_one_response_per_request() {
        use tokio::io::AsyncWriteExt;

        let first = request(WorkspaceAccess::ReadWrite);
        let mut second = request(WorkspaceAccess::ReadWrite);
        second.execution_id = "exec_second".into();
        second.call_id = "call_second".into();
        let (mut host, worker) = tokio::io::duplex(4096);
        write_request(&mut host, &first).await.unwrap();
        write_request(&mut host, &second).await.unwrap();
        host.shutdown().await.unwrap();
        let (mut worker_input, mut worker_output) = tokio::io::split(worker);

        run_worker_stream(
            &mut worker_input,
            &mut worker_output,
            Arc::new(UnavailableWorkerBrokerConnector),
            Arc::new(NoopWorkerRuntimeHost),
        )
        .await
        .unwrap();

        let first_response = read_response(&mut host, &first).await.unwrap();
        let second_response = read_response(&mut host, &second).await.unwrap();
        assert!(matches!(first_response.outcome, WorkerOutcome::Failed { .. }));
        assert!(matches!(second_response.outcome, WorkerOutcome::Failed { .. }));
    }

    #[tokio::test]
    async fn persistent_browser_runtime_accepts_sequential_call_fences() {
        use tokio::io::AsyncWriteExt;

        let first = browser_request("exec_browser_1", "call_browser_1");
        let second = browser_request("exec_browser_2", "call_browser_2");
        let (mut host, worker) = tokio::io::duplex(4096);
        write_request(&mut host, &first).await.unwrap();
        write_request(&mut host, &second).await.unwrap();
        host.shutdown().await.unwrap();
        let (mut worker_input, mut worker_output) = tokio::io::split(worker);

        run_worker_stream(
            &mut worker_input,
            &mut worker_output,
            Arc::new(UnavailableWorkerBrokerConnector),
            Arc::new(NoopWorkerRuntimeHost),
        )
        .await
        .unwrap();

        let first_response = read_response(&mut host, &first).await.unwrap();
        let second_response = read_response(&mut host, &second).await.unwrap();
        for response in [first_response, second_response] {
            assert!(matches!(
                response.outcome,
                WorkerOutcome::Failed { kind: WorkerFailureKind::Tool, .. }
                    | WorkerOutcome::Failed { kind: WorkerFailureKind::Setup, .. }
            ));
        }
    }

    #[test]
    fn worker_errors_are_bounded_on_utf8_boundaries() {
        let message = bounded_error("🦀".repeat(4_000));
        assert!(message.len() <= 12 * 1024);
        assert!(message.is_char_boundary(message.len()));
    }
}
