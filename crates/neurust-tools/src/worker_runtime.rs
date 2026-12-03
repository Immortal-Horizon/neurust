//! Restricted entry point for tools that run in Picogent's OS sandbox.
//!
//! This runtime deliberately builds a tiny context and a closed tool registry.
//! It has no provider, store, permission manager, shell, workspace, or daemon
//! client. Network access exists only through the per-execution SOCKS bridge.

use crate::tool::{
    Tool, browser::BrowserTool, edit::EditTool, glob::GlobTool, grep::GrepTool, patch::PatchTool,
    read::ReadTool, shell::ShellTool, webfetch::WebFetchTool, write::WriteTool,
};
use neurust::tool::ToolContext;
use neurust::tool::worker::{
    PROTOCOL_VERSION, ScopedSocks5Proxy, WorkerFailureKind, WorkerOutcome, WorkerRequest,
    WorkerResponse, WorkspaceAccess, read_request_or_eof, start_scoped_socks5_proxy,
    write_response,
};
use std::sync::Arc;
use tokio::net::{TcpListener, UnixStream};

const BROKER_SOCKET: &str = "/run/picogent/broker.sock";

/// Run bounded requests until the host closes a persistent worker channel.
pub async fn run_stdio() -> Result<(), String> {
    use tokio::io::{stdin, stdout};

    let mut input = stdin();
    let mut output = stdout();
    run_worker_stream(&mut input, &mut output).await
}

/// Run one admitted background shell request and stream its output directly to
/// the daemon-owned job spool. The outer supervisor owns this process's
/// lifetime and resource cgroup.
#[cfg(target_os = "linux")]
pub async fn run_shell_job_stdio() -> Result<i32, String> {
    use std::process::Stdio;
    use tokio::io::{stderr, stdin, stdout};
    use tokio::process::Command;

    let mut input = stdin();
    let request = neurust::tool::worker::read_request(&mut input).await?;
    let neurust::tool::worker::WorkerTool::Shell { config } = &request.tool else {
        return Err("shell job launcher received a non-shell request".into());
    };
    if !request.input.get("background").and_then(serde_json::Value::as_bool).unwrap_or(false) {
        return Err("shell job launcher requires background=true".into());
    }
    if request.capabilities.workspace != request.tool.workspace_access() {
        return Err("shell job workspace rights do not match the worker contract".into());
    }
    #[cfg(target_os = "linux")]
    bring_loopback_up()?;
    let proxy = start_egress_proxy(&request).await?;
    let context = worker_context(&request)?;
    let shell_tool: Arc<dyn Tool> = Arc::new(ShellTool::new(config.clone()));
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
        let mut command = Command::new(neurust_tools_shell_program(config));
        command.args(neurust_tools_shell_args(config, text));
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
            .fetch_update(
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

async fn run_worker_stream<R, W>(input: &mut R, output: &mut W) -> Result<(), String>
where
    R: tokio::io::AsyncRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin,
{
    let mut session_id: Option<String> = None;
    let mut browser_proxy: Option<ScopedSocks5Proxy> = None;
    let mut browser_tool: Option<Arc<BrowserTool>> = None;
    while let Some(request) = read_request_or_eof(&mut input).await? {
        let response =
            if session_id.as_ref().is_some_and(|session_id| session_id != &request.session_id) {
                setup_failure(&request, "worker channel cannot change its host-assigned session")
            } else {
                session_id.get_or_insert_with(|| request.session_id.clone());
                if matches!(&request.tool, neurust::tool::worker::WorkerTool::Browser { .. }) {
                    if browser_proxy.is_none() {
                        browser_proxy = match start_scoped_socks5_proxy(|| async {
                            UnixStream::connect(BROKER_SOCKET).await.map_err(|error| {
                                format!("cannot reach the daemon egress broker: {error}")
                            })
                        })
                        .await
                        {
                            Ok(proxy) => Some(proxy),
                            Err(error) => {
                                let response = setup_failure(&request, &error);
                                write_response(&mut output, &request, &response).await?;
                                continue;
                            }
                        };
                    }
                    let proxy = browser_proxy.as_ref().expect("browser proxy was initialized");
                    let proxy_url = format!("socks5h://{}", proxy.address());
                    let tool = browser_tool
                        .get_or_insert_with(|| {
                            Arc::new(
                                BrowserTool::new(match &request.tool {
                                    neurust::tool::worker::WorkerTool::Browser {
                                        default_timeout_ms,
                                    } => *default_timeout_ms,
                                    _ => unreachable!(
                                        "browser tool only initialized for browser requests"
                                    ),
                                })
                                .with_worker_proxy(
                                    proxy_url.replacen("socks5h://", "socks5://", 1),
                                ),
                            )
                        })
                        .clone();
                    if let Err(error) = tool.freeze_tabs().await {
                        setup_failure(
                            &request,
                            &format!("cannot freeze inactive browser tabs: {error}"),
                        )
                    } else if let Err(error) = proxy
                        .set_scope(Some(request.execution_id.clone()), request.fence_generation)
                        .await
                    {
                        setup_failure(&request, &error)
                    } else {
                        let response = run_request_with_proxy(
                            request.clone(),
                            Some(proxy_url),
                            Some(tool.clone()),
                        )
                        .await;
                        let freeze_result = tool.freeze_tabs().await;
                        let revoke_result = proxy.set_scope(None, 0).await;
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
                    run_request(request.clone()).await
                }
            };
        write_response(&mut output, &request, &response).await?;
    }
    if let Some(proxy) = browser_proxy {
        proxy.shutdown().await?;
    }
    Ok(())
}

/// Execute one allowlisted worker request. Exported for protocol tests and
/// alternate host launchers; it never accepts a host `ToolContext`.
pub async fn run_request(request: WorkerRequest) -> WorkerResponse {
    run_request_with_proxy(request, None, None).await
}

async fn run_request_with_proxy(
    request: WorkerRequest,
    persistent_proxy_url: Option<String>,
    persistent_browser_tool: Option<Arc<BrowserTool>>,
) -> WorkerResponse {
    let response = |outcome| WorkerResponse {
        protocol: PROTOCOL_VERSION,
        execution_id: request.execution_id.clone(),
        fence_generation: request.fence_generation,
        call_id: request.call_id.clone(),
        outcome,
    };

    if request.capabilities.workspace != request.tool.workspace_access() {
        return response(WorkerOutcome::Failed {
            kind: WorkerFailureKind::Setup,
            message: "workspace rights do not match the compiled worker tool".into(),
        });
    }

    let network_tool = matches!(
        &request.tool,
        neurust::tool::worker::WorkerTool::WebFetch { .. }
            | neurust::tool::worker::WorkerTool::Browser { .. }
            | neurust::tool::worker::WorkerTool::Shell { .. }
    );
    #[cfg(target_os = "linux")]
    if network_tool && let Err(error) = bring_loopback_up() {
        return response(WorkerOutcome::Failed { kind: WorkerFailureKind::Setup, message: error });
    }

    let context = match worker_context(&request) {
        Ok(context) => context,
        Err(error) => {
            return response(WorkerOutcome::Failed {
                kind: WorkerFailureKind::Setup,
                message: error,
            });
        }
    };

    let mut call_proxy = None;
    let proxy_url = if network_tool {
        if let Some(proxy_url) = persistent_proxy_url {
            Some(proxy_url)
        } else {
            match start_egress_proxy(&request).await {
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

    let tool: Arc<dyn Tool> = match &request.tool {
        neurust::tool::worker::WorkerTool::Read => Arc::new(ReadTool),
        neurust::tool::worker::WorkerTool::Glob => Arc::new(GlobTool),
        neurust::tool::worker::WorkerTool::Grep => Arc::new(GrepTool),
        neurust::tool::worker::WorkerTool::Write { formatter } => {
            Arc::new(WriteTool::new(formatter.clone()))
        }
        neurust::tool::worker::WorkerTool::Edit { formatter } => {
            Arc::new(EditTool::new(formatter.clone()))
        }
        neurust::tool::worker::WorkerTool::Patch { formatter } => {
            Arc::new(PatchTool::new(formatter.clone()))
        }
        neurust::tool::worker::WorkerTool::Shell { config } => {
            let tool = ShellTool::new(config.clone());
            Arc::new(match proxy_url {
                Some(proxy) => tool.with_worker_proxy(proxy),
                None => tool,
            })
        }
        neurust::tool::worker::WorkerTool::WebFetch { default_timeout_ms, user_agent } => Arc::new(
            WebFetchTool::new(*default_timeout_ms, user_agent.clone())
                .with_worker_proxy(proxy_url.as_ref().expect("network tool proxy").clone()),
        ),
        neurust::tool::worker::WorkerTool::Browser { default_timeout_ms } => {
            persistent_browser_tool.unwrap_or_else(|| {
                Arc::new(BrowserTool::new(*default_timeout_ms).with_worker_proxy(
                    proxy_url.as_ref().expect("network tool proxy").replacen(
                        "socks5h://",
                        "socks5://",
                        1,
                    ),
                ))
            })
        }
    };
    if matches!(&request.tool, neurust::tool::worker::WorkerTool::Read)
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
        if let Some(proxy) = proxy {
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

/// Bubblewrap creates an isolated network namespace with `lo` down. Bring up
/// only that namespace's loopback interface so tools can reach the local SOCKS
/// bridge; the namespace still has no external interfaces or routes.
#[cfg(target_os = "linux")]
fn bring_loopback_up() -> Result<(), String> {
    use std::ffi::CStr;

    let fd = unsafe { libc::socket(libc::AF_INET, libc::SOCK_DGRAM | libc::SOCK_CLOEXEC, 0) };
    if fd < 0 {
        return Err("cannot open a socket to configure sandbox loopback".into());
    }
    let result = (|| {
        let mut request: libc::ifreq = unsafe { std::mem::zeroed() };
        let interface = CStr::from_bytes_with_nul(b"lo\0").expect("static interface name");
        unsafe {
            std::ptr::copy_nonoverlapping(
                interface.as_ptr(),
                request.ifr_name.as_mut_ptr(),
                interface.to_bytes_with_nul().len(),
            );
        }
        if unsafe { libc::ioctl(fd, libc::SIOCGIFFLAGS, &mut request) } < 0 {
            return Err("cannot inspect sandbox loopback interface".into());
        }
        request.ifr_ifru.ifru_flags |= (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short;
        if unsafe { libc::ioctl(fd, libc::SIOCSIFFLAGS, &request) } < 0 {
            return Err("cannot enable sandbox loopback interface".into());
        }
        Ok(())
    })();
    unsafe { libc::close(fd) };
    result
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

async fn start_egress_proxy(request: &WorkerRequest) -> Result<EgressProxy, String> {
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
            tokio::spawn(async move {
                let Ok(broker) = UnixStream::connect(BROKER_SOCKET).await else { return };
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

fn worker_context(request: &WorkerRequest) -> Result<ToolContext, String> {
    let scratch = std::env::var_os("TMPDIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/tmp"))
        .join("picogent-worker");
    std::fs::create_dir_all(&scratch)
        .map_err(|error| format!("cannot create private worker scratch directory: {error}"))?;
    let identity = neurust::identity::Identity::under(
        "picogent-worker",
        env!("CARGO_PKG_VERSION"),
        &scratch,
        &scratch,
    );
    let workspace = match request.capabilities.workspace {
        WorkspaceAccess::None => scratch.clone(),
        WorkspaceAccess::ReadOnly | WorkspaceAccess::ReadWrite => {
            let path = std::path::PathBuf::from("/workspace");
            if !path.is_dir() {
                return Err("the granted workspace is not mounted".into());
            }
            path
        }
    };
    Ok(ToolContext {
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
    use neurust::tool::worker::{CapabilityManifest, WorkerTool, read_response, write_request};

    fn request(workspace: WorkspaceAccess) -> WorkerRequest {
        WorkerRequest {
            protocol: PROTOCOL_VERSION,
            execution_id: "exec_test".into(),
            fence_generation: 4,
            session_id: "ses_test".into(),
            call_id: "call_test".into(),
            tool: WorkerTool::WebFetch {
                default_timeout_ms: 30_000,
                user_agent: "picogent-test/1".into(),
            },
            input: serde_json::json!({"url": "https://example.test/"}),
            policy_generation: 2,
            capabilities: CapabilityManifest {
                workspace,
                sensitive_read_paths: Vec::new(),
                allow_hardlink_writes: false,
                egress: vec![NetworkDestination { host: "example.test".into(), port: 443 }],
                timeout_ms: 30_000,
                memory_bytes: 256 * 1024 * 1024,
                process_count: 1,
                output_bytes: 256 * 1024,
            },
        }
    }

    fn browser_request(execution_id: &str, call_id: &str) -> WorkerRequest {
        let mut request = request(WorkspaceAccess::None);
        request.execution_id = execution_id.to_owned();
        request.call_id = call_id.to_owned();
        request.tool = WorkerTool::Browser { default_timeout_ms: 5_000 };
        request.input = serde_json::json!({"url": "file:///private"});
        request.capabilities.egress.clear();
        request.capabilities.memory_bytes = 1024 * 1024 * 1024;
        request.capabilities.process_count = 64;
        request
    }

    #[tokio::test]
    async fn worker_runtime_rejects_workspace_capabilities_before_setup() {
        let response = run_request(request(WorkspaceAccess::ReadWrite)).await;
        assert!(matches!(
            response.outcome,
            WorkerOutcome::Failed { kind: WorkerFailureKind::Setup, .. }
        ));
    }

    #[tokio::test]
    async fn persistent_runtime_returns_one_response_per_request() {
        use tokio::io::AsyncWriteExt;

        let first = request(WorkspaceAccess::ReadWrite);
        let mut second = request(WorkspaceAccess::ReadWrite);
        second.execution_id = "exec_second".into();
        second.call_id = "call_second".into();
        let (mut host, mut worker) = tokio::io::duplex(4096);
        write_request(&mut host, &first).await.unwrap();
        write_request(&mut host, &second).await.unwrap();
        host.shutdown().await.unwrap();

        run_worker_stream(&mut worker, &mut host).await.unwrap();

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
        let (mut host, mut worker) = tokio::io::duplex(4096);
        write_request(&mut host, &first).await.unwrap();
        write_request(&mut host, &second).await.unwrap();
        host.shutdown().await.unwrap();

        run_worker_stream(&mut worker, &mut host).await.unwrap();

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
