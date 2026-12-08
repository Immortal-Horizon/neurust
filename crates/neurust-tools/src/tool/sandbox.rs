//! `sandbox`: run code inside a container with real containment.
//!
//! ## Why this refuses to run code locally
//!
//! Spawning `sh -c` on the host and calling it a sandbox is unconfined execution
//! wearing the name, which is worse than no sandbox because the name is the
//! promise. There is no fallback: with no container runtime this returns an
//! error naming what is missing and executes nothing.
//!
//! ## What containment is applied
//!
//! Every run reports the containment it got, in `metadata` and in the text the
//! model sees; a sandbox you cannot audit is a claim, not a guarantee.
//!
//! - No network unless explicitly asked for.
//! - Read-only root filesystem, with a small writable tmpfs at `/tmp`.
//! - All Linux capabilities dropped, `no-new-privileges` set.
//! - Memory, CPU and PID ceilings.
//! - Workspace mounted read-only unless `readWriteWorkspace` is set.
//! - Non-root user inside the container.
//! - Wall-clock timeout, and a hard cap on captured output.
//!
//! Container isolation is the boundary, not a perfect one: kernel and runtime
//! vulnerabilities exist, and the output says so rather than claiming an
//! absolute.

use super::{Tool, ToolContext, ToolOutput, object_schema};
use futures_util::future::BoxFuture;
use neurust::config::SandboxConfig;
use neurust::config::SandboxLimits as Limits;
use neurust::error::{Error, Result};
use serde_json::{Value, json};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::process::Command;

const MAX_OUTPUT_BYTES: usize = 64 * 1024;
const CONTAINER_WORKDIR: &str = "/workspace";

/// How long the preflight steps may take.
///
/// `kill_on_drop` stops the *process*, not a runtime that has already hung on a
/// socket. `docker info` against a daemon that is starting, and `docker pull` of
/// a large image, both blocked here indefinitely with no error and no output.
const RUNTIME_CHECK_TIMEOUT: Duration = Duration::from_secs(15);
const IMAGE_PULL_TIMEOUT: Duration = Duration::from_secs(300);
const CONTAINER_CLEANUP_TIMEOUT: Duration = Duration::from_secs(20);

/// Runtimes we will use, in preference order.
const KNOWN_RUNTIMES: &[&str] = &["docker", "podman"];

/// Permission actions for the two escalations, so each is its own decision
/// rather than something folded into a blanket allow on the tool.
pub const ACTION_SANDBOX_NETWORK: &str = "sandbox_network";
pub const ACTION_SANDBOX_READ_WRITE_WORKSPACE: &str = "sandbox_read_write_workspace";

/// Resources for the same two escalations, so a rule can be about one of them
/// without naming the other.
pub const RESOURCE_NETWORK: &str = "network";
pub const RESOURCE_READ_WRITE_WORKSPACE: &str = "readWriteWorkspace";

/// The one interpreter invocation, per language, inside the container.
///
/// These are argv, never a shell string: the code is handed to the interpreter
/// as a single argument, so nothing in it can be reinterpreted by another
/// shell on the way in.
fn interpreter(language: &str) -> Result<Vec<String>> {
    let argv: Vec<&str> = match language {
        "sh" | "shell" | "bash" => vec!["/bin/sh", "-c"],
        "python" | "python3" | "py" => vec!["python3", "-c"],
        "node" | "nodejs" | "js" => vec!["node", "-e"],
        "ruby" | "rb" => vec!["ruby", "-e"],
        other => {
            return Err(Error::tool(
                "sandbox",
                format!("unknown language `{other}`; use one of sh, python, node, ruby"),
            ));
        }
    };
    Ok(argv.into_iter().map(str::to_string).collect())
}

/// Finds a container runtime, or explains precisely what is missing.
///
/// A configured runtime that is not installed is the same situation as no
/// runtime at all, so both say the same thing, including the refusal to run
/// unconfined.
async fn find_runtime(
    configured: Option<&str>,
    identity: &neurust::identity::Identity,
) -> Result<(String, PathBuf)> {
    if let Some(name) = configured {
        let path = lookup(name).ok_or_else(|| {
            Error::tool(
                "sandbox",
                format!(
                    "`{name}` is configured as the container runtime but is not on PATH. {}",
                    no_runtime(identity)
                        .to_string()
                        .trim_start_matches("no container runtime found, so ")
                ),
            )
        })?;
        return Ok((name.to_string(), path));
    }
    for candidate in KNOWN_RUNTIMES {
        if let Some(path) = lookup(candidate) {
            return Ok(((*candidate).to_string(), path));
        }
    }
    Err(no_runtime(identity))
}

/// The refusal, naming the host's own configuration file.
///
/// The file is the host's to name, so the message says `<name>.toml` rather
/// than naming one product's configuration: a message that points at a file
/// the reader does not have is a message that sends them looking for it.
fn no_runtime(identity: &neurust::identity::Identity) -> Error {
    Error::tool(
        "sandbox",
        format!(
            "no container runtime found, so no isolation is available. \
             `sandbox` will not run code on the host unconfined — that is not a sandbox. \
             Install Docker or Podman, or set `sandbox.runtime` in {}.toml.",
            identity.name()
        ),
    )
}

fn lookup(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(name))
        .find(|candidate| std::fs::metadata(candidate).map(|meta| !meta.is_dir()).unwrap_or(false))
}

#[derive(Default)]
pub struct SandboxTool {
    config: SandboxConfig,
}

impl SandboxTool {
    #[must_use]
    pub fn new(config: SandboxConfig) -> Self {
        SandboxTool { config }
    }

    /// The configuration this tool was actually built with.
    ///
    /// Exists so a test can tell a configured registry from a default one. The
    /// bug it guards against was invisible from outside: the registry built
    /// `SandboxTool::default()`, so every field was read correctly, from the
    /// wrong value.
    #[must_use]
    pub fn config(&self) -> &SandboxConfig {
        &self.config
    }

    /// Resolves a model input into a closed request that the host can validate
    /// and execute through its own sandbox service.
    pub fn run_request(&self, input: &Value) -> Result<neurust::tool::ContainerRunRequest> {
        let code = super::required_param("sandbox", input, "code")?;
        if code.trim().is_empty() {
            return Err(Error::tool("sandbox", "`code` is empty; nothing to run"));
        }
        let language = input
            .get("language")
            .and_then(Value::as_str)
            .unwrap_or(&self.config.language)
            .to_string();
        let mut argv = interpreter(&language)?;
        argv.push(code);

        let configured = self.config.limits();
        let network = input.get("network").and_then(Value::as_bool).unwrap_or(configured.network);
        let read_write_workspace = input
            .get("readWriteWorkspace")
            .and_then(Value::as_bool)
            .unwrap_or(configured.read_write);
        let memory_mb = input
            .get("memoryMb")
            .and_then(Value::as_u64)
            .unwrap_or(configured.memory_mb)
            .clamp(64, 65_536);
        let cpu_cores = input
            .get("cpus")
            .and_then(Value::as_f64)
            .filter(|value| value.is_finite())
            .unwrap_or(configured.cpus)
            .clamp(0.1, 64.0);
        let process_count =
            input.get("pids").and_then(Value::as_u64).unwrap_or(configured.pids).clamp(8, 65_536)
                as u32;
        let timeout_ms = input
            .get("timeout")
            .and_then(Value::as_u64)
            .unwrap_or(self.config.timeout_ms)
            .clamp(1_000, 600_000);

        Ok(neurust::tool::ContainerRunRequest {
            runtime: self.config.runtime.clone(),
            image: self.config.image.clone(),
            language,
            argv,
            network,
            read_write_workspace,
            memory_mb,
            cpu_cores,
            process_count,
            timeout_ms,
        })
    }

    /// Checks the runtime can actually start containers, not just that the
    /// binary exists. Docker installed with the daemon stopped is the common
    /// case, and "cannot connect to the Docker daemon" is not an isolation
    /// failure the model can do anything about.
    async fn check_runtime(runtime: &str, path: &Path) -> Result<()> {
        let output =
            run_bounded(path, ["info", "--format", "{{.ServerVersion}}"], RUNTIME_CHECK_TIMEOUT)
                .await
                .map_err(|err| {
                    Error::tool("sandbox", format!("could not run `{runtime} info`: {err}"))
                })?;
        if output.status.success() {
            return Ok(());
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        let lower = stderr.to_ascii_lowercase();
        let detail = if lower.contains("cannot connect") || lower.contains("daemon") {
            format!("`{runtime}` is installed but not running, so there is no isolation available")
        } else {
            format!("`{runtime} info` failed, so there is no isolation available: {stderr}")
        };
        // Same shape as every other refusal: what is missing, and the fact that
        // the code is not going to run on the host instead.
        Err(Error::tool(
            "sandbox",
            format!(
                "{detail}. Start it and try again; this tool will not run code on the host instead."
            ),
        ))
    }

    /// Ensures the image exists locally, pulling it once and saying so.
    async fn ensure_image(path: &Path, image: &str) -> Result<bool> {
        let present =
            run_bounded(path, ["image", "inspect", image], RUNTIME_CHECK_TIMEOUT).await.map_err(
                |err| Error::tool("sandbox", format!("could not inspect `{image}`: {err}")),
            )?;
        if present.status.success() {
            return Ok(false);
        }
        tracing::info!(target: "engine::sandbox", "pulling sandbox image {image}");
        let pull = run_bounded(path, ["pull", image], IMAGE_PULL_TIMEOUT)
            .await
            .map_err(|err| Error::tool("sandbox", format!("could not pull `{image}`: {err}")))?;
        if !pull.status.success() {
            return Err(Error::tool(
                "sandbox",
                format!(
                    "image `{image}` is not available and could not be pulled: {}",
                    String::from_utf8_lossy(&pull.stderr).trim()
                ),
            ));
        }
        Ok(true)
    }

    /// Builds the full `run` invocation.
    ///
    /// Pure and public so the containment can be asserted directly. A sandbox
    /// whose flags are only visible in production is a sandbox nobody checked.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn build_run(
        &self,
        runtime: &str,
        image: &str,
        workspace: &str,
        argv: &[String],
        limits: &Limits,
        container: &str,
        identity: &neurust::identity::Identity,
    ) -> Vec<String> {
        let mut args: Vec<String> = vec!["run".into(), "--rm".into()];
        if !limits.network {
            // The single most important flag. Without it, "sandboxed" code can
            // exfiltrate everything it can read.
            args.push("--network".into());
            args.push("none".into());
        }
        // So a timeout can stop the container, not just the client talking to it.
        args.push("--name".into());
        args.push(container.into());
        args.push("--label".into());
        args.push(format!("{}.sandbox=true", identity.name()));
        args.push("--read-only".into());
        args.push("--cap-drop".into());
        args.push("ALL".into());
        args.push("--security-opt".into());
        args.push("no-new-privileges".into());
        args.push("--pids-limit".into());
        args.push(limits.pids.to_string());
        args.push("--memory".into());
        args.push(format!("{}m", limits.memory_mb));
        args.push("--cpus".into());
        args.push(format!("{:.2}", limits.cpus));
        // A writable tmpfs, because a read-only root breaks most toolchains.
        args.push("--tmpfs".into());
        args.push("/tmp:rw,noexec,nosuid,size=64m".into());
        args.push("--user".into());
        args.push("65534:65534".into());
        args.push("-w".into());
        args.push(CONTAINER_WORKDIR.into());
        args.push("-v".into());
        args.push(format!(
            "{}:{CONTAINER_WORKDIR}:{}",
            workspace,
            if limits.read_write { "rw" } else { "ro" }
        ));
        args.push(image.into());
        args.extend(argv.iter().cloned());
        let _ = runtime;
        args
    }
}

/// Runs a container-runtime command with a deadline.
///
/// Every preflight step goes through here. `kill_on_drop` reaps the process we
/// spawned, but a runtime blocked on a daemon socket just stops responding, and
/// a caller waiting on `output()` waits forever with no error and no output.
async fn run_bounded<const N: usize>(
    path: &Path,
    args: [&str; N],
    limit: Duration,
) -> std::io::Result<std::process::Output> {
    match tokio::time::timeout(limit, Command::new(path).args(args).kill_on_drop(true).output())
        .await
    {
        Ok(result) => result,
        Err(_) => Err(std::io::Error::new(
            std::io::ErrorKind::TimedOut,
            format!("`{}` did not finish within {}s", path.display(), limit.as_secs()),
        )),
    }
}

/// Kills and removes a container by name.
///
/// `rm -f` rather than `kill`: a timed-out run must not leave the container
/// running, and must not leave a stopped one either.
///
/// The failure is reported rather than swallowed. This call is the only thing
/// standing between a timed-out run and a container still executing with
/// whatever network and mounts it was given, so discarding the outcome meant the
/// tool could report a bare timeout while the thing it exists to contain kept
/// running, and a bare timeout reads, to both the model and the user, as
/// "stopped". A runtime that will not remove it is not a reason to relabel the
/// failure as something other than a timeout, but it is a reason to say so.
async fn remove_container(runtime: &Path, container: &str) -> std::result::Result<(), String> {
    let attempt = tokio::time::timeout(
        CONTAINER_CLEANUP_TIMEOUT,
        Command::new(runtime).args(["rm", "-f", container]).kill_on_drop(true).output(),
    )
    .await;
    match attempt {
        Ok(Ok(output)) if output.status.success() => Ok(()),
        Ok(Ok(output)) => Err(format!(
            "`{container}` is still running: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )),
        Ok(Err(err)) => Err(format!("could not run `rm -f {container}`: {err}")),
        Err(_) => Err(format!(
            "`{container}` was not removed within {}s",
            CONTAINER_CLEANUP_TIMEOUT.as_secs()
        )),
    }
}

impl Tool for SandboxTool {
    fn name(&self) -> &'static str {
        "sandbox"
    }

    fn boundary_paths(&self, context: &ToolContext, _input: &Value) -> Vec<PathBuf> {
        const MAX_ENTRIES: usize = 250_000;
        const MAX_DEPTH: usize = 128;

        let Ok(root) = context.workspace_root.canonicalize() else {
            return vec![context.workspace_root.clone()];
        };
        let mut pending = vec![(root.clone(), 0usize)];
        let mut boundaries = Vec::new();
        let mut visited = 0usize;
        while let Some((directory, depth)) = pending.pop() {
            if depth > MAX_DEPTH {
                return vec![directory];
            }
            let Ok(entries) = std::fs::read_dir(&directory) else {
                return vec![directory];
            };
            for entry in entries {
                visited = visited.saturating_add(1);
                if visited > MAX_ENTRIES {
                    return vec![directory];
                }
                let Ok(entry) = entry else { return vec![directory] };
                let path = entry.path();
                let Ok(metadata) = std::fs::symlink_metadata(&path) else {
                    return vec![path];
                };
                if metadata.file_type().is_symlink() {
                    match path.canonicalize() {
                        Ok(target) if !target.starts_with(&root) => boundaries.push(path),
                        Ok(_) | Err(_) => {}
                    }
                } else if metadata.is_dir() {
                    pending.push((path, depth + 1));
                }
            }
        }
        boundaries.sort();
        boundaries.dedup();
        boundaries
    }

    fn description(&self) -> &'static str {
        "Run code inside a container with no network, a read-only filesystem and resource limits. \
         Refuses to run if no container runtime is available."
    }

    fn guidance(&self) -> &'static str {
        "Run code in a container: no network, read-only root, memory/cpu/pid limits, workspace \
         mounted read-only. Use `shell` instead for ordinary commands in the workspace. \
         Asking for `network` or `readWriteWorkspace` relaxes containment and is the user's \
         decision to make, not yours."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "code": {"type": "string", "description": "The code to run inside the container."},
                "language": {"type": "string", "enum": ["sh", "python", "node", "ruby"], "default": "sh"},
                "timeout": {"type": "integer", "minimum": 1000, "maximum": 600000, "default": 60000},
                "network": {"type": "boolean", "description": "Allow network access. Off by default.", "default": false},
                "readWriteWorkspace": {"type": "boolean", "description": "Mount the workspace writable. Off by default.", "default": false},
                "memoryMb": {"type": "integer", "minimum": 64, "maximum": 8192, "default": 512},
                "cpus": {"type": "number", "minimum": 0.1, "maximum": 8, "default": 1},
                "pids": {"type": "integer", "minimum": 8, "maximum": 4096, "default": 128}
            }),
            &["code"],
        )
    }

    /// Network and a writable workspace turn a sandbox into an ordinary shell, so
    /// they are separate actions, not extra resources: `*` matches every resource,
    /// and a rule written as `("sandbox", "*", Allow)` would otherwise wave
    /// through a container with no network namespace and the workspace
    /// read-write. The action is what a rule is matched against.
    ///
    /// A run that leaves the defaults alone is unchanged; one that asks for
    /// either has to be allowed that specifically.
    fn escalation_checks(&self, _ctx: &ToolContext, input: &Value) -> Vec<(String, Vec<String>)> {
        // Reads the same source as `execute`, the call's value falling back to
        // the configured default, so the check sees what the container gets.
        let configured = self.config.limits();
        let mut checks = Vec::new();
        if input.get("network").and_then(Value::as_bool).unwrap_or(configured.network) {
            checks.push((ACTION_SANDBOX_NETWORK.to_string(), vec![RESOURCE_NETWORK.to_string()]));
        }
        if input.get("readWriteWorkspace").and_then(Value::as_bool).unwrap_or(configured.read_write)
        {
            checks.push((
                ACTION_SANDBOX_READ_WRITE_WORKSPACE.to_string(),
                vec![RESOURCE_READ_WRITE_WORKSPACE.to_string()],
            ));
        }
        checks
    }

    fn may_write_workspace(&self, input: &Value) -> bool {
        input
            .get("readWriteWorkspace")
            .and_then(Value::as_bool)
            .unwrap_or(self.config.limits().read_write)
    }

    fn network_access(&self, _ctx: &ToolContext, input: &Value) -> neurust::tool::NetworkAccess {
        match self.run_request(input) {
            Ok(request) if request.network => neurust::tool::NetworkAccess::Unrestricted,
            Ok(_) => neurust::tool::NetworkAccess::None,
            Err(_) => neurust::tool::NetworkAccess::Unrestricted,
        }
    }

    fn egress_policy_scope(&self) -> neurust::tool::EgressPolicyScope {
        neurust::tool::EgressPolicyScope::BrokerAllowlist
    }

    fn container_run_request(
        &self,
        input: &Value,
    ) -> Option<std::result::Result<neurust::tool::ContainerRunRequest, String>> {
        Some(self.run_request(input).map_err(|error| error.to_string()))
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let request = self.run_request(&input)?;
            let limits = Limits {
                network: request.network,
                read_write: request.read_write_workspace,
                memory_mb: request.memory_mb,
                cpus: request.cpu_cores,
                pids: u64::from(request.process_count),
            };

            let (runtime, path) = find_runtime(request.runtime.as_deref(), &ctx.identity).await?;
            SandboxTool::check_runtime(&runtime, &path).await?;
            let pulled = SandboxTool::ensure_image(&path, &request.image).await?;

            let workspace = ctx.workspace_root.to_string_lossy().to_string();
            // Named so a timeout can reach the container itself. `docker run`
            // only stops what it started when the *client* asks; killing the
            // client leaves the container running.
            let container = format!("{}-{}", ctx.identity.name(), neurust::id::shell());
            let args = self.build_run(
                &runtime,
                &request.image,
                &workspace,
                &request.argv,
                &limits,
                &container,
                &ctx.identity,
            );

            let started = std::time::Instant::now();
            let mut child = Command::new(&path)
                .args(&args)
                .stdin(std::process::Stdio::null())
                // Both streams must be piped, or `.take()` hands back `None` and
                // the tool reports an empty success, which is exactly what it did
                // the first time this was written.
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .kill_on_drop(true)
                .spawn()
                .map_err(|err| {
                    Error::tool("sandbox", format!("could not start `{runtime}`: {err}"))
                })?;

            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            // Drain both concurrently. Docker reports progress, and on a first
            // run an entire image pull, on stderr, so filling that pipe blocks
            // the daemon, and a blocked daemon looks exactly like a hang.
            let read = async {
                let (out, err_out) = tokio::join!(
                    async {
                        match stdout {
                            Some(stream) => super::collect_capped(stream, MAX_OUTPUT_BYTES).await,
                            None => super::CappedBuffer::new(MAX_OUTPUT_BYTES),
                        }
                    },
                    async {
                        match stderr {
                            Some(stream) => super::collect_capped(stream, MAX_OUTPUT_BYTES).await,
                            None => super::CappedBuffer::new(MAX_OUTPUT_BYTES),
                        }
                    }
                );
                (out, err_out)
            };
            let mut cleanup: Option<String> = None;
            let (stdout_buf, stderr_buf) = tokio::select! {
                result = read => result,
                _ = tokio::time::sleep(Duration::from_millis(request.timeout_ms)) => {
                    let _ = child.kill().await;
                    // Killing the client does not stop the container. `docker run`
                    // only tears it down when the client asks, so a timed-out run
                    // kept executing with its containment intact but nobody
                    // watching. Remove it by name, the one operation that
                    // reaches the container rather than the CLI.
                    if let Err(err) = remove_container(&path, &container).await {
                        tracing::warn!(target: "engine::sandbox", "{err}");
                        cleanup = Some(err);
                    }
                    (
                        super::CappedBuffer::new(MAX_OUTPUT_BYTES),
                        super::CappedBuffer::new(MAX_OUTPUT_BYTES),
                    )
                }
            };
            let stdout_text = stdout_buf.finish();
            let stderr_text = stderr_buf.finish();
            let status = child.wait().await.ok();
            let exit_code = status.and_then(|status| status.code());
            let elapsed = started.elapsed().as_millis() as u64;

            let mut body = String::new();
            if !stdout_text.trim().is_empty() {
                body.push_str(stdout_text.trim_end());
                body.push('\n');
            }
            if !stderr_text.trim().is_empty() {
                if !body.is_empty() {
                    body.push('\n');
                }
                body.push_str(stderr_text.trim_end());
                body.push('\n');
            }
            match exit_code {
                Some(code) => {
                    write!(body, "\n[exit code {code}]\n").ok();
                }
                None => body.push_str("\n[killed before it exited]\n"),
            }

            // The containment, stated where the model will read it.
            let containment = json!({
                "runtime": runtime,
                "image": request.image,
                "network": limits.network,
                "workspace": if limits.read_write { "read-write" } else { "read-only" },
                "rootfs": "read-only",
                "capabilities": "all dropped",
                "noNewPrivileges": true,
                "memoryMb": limits.memory_mb,
                "cpus": limits.cpus,
                "pids": limits.pids,
                "user": "65534:65534",
            });
            let spilled = neurust::spill::bounded(
                &neurust::spill::root(&ctx.identity),
                &body,
                MAX_OUTPUT_BYTES,
                &ctx.session_id,
                &ctx.call_id,
            );
            let mut text = spilled.text.clone();
            if let Some(note) = spilled.note() {
                text.push_str(&note);
            }

            // Appended after truncation so it cannot be trimmed away: this is the
            // one line that changes what the reader should do next.
            let (text, cleanup_failed) = match &cleanup {
                Some(err) => (
                    format!(
                        "{text}\n\n# cleanup failed\n{err}\nRemove it with `{runtime} rm -f {container}`."
                    ),
                    true,
                ),
                None => (text, false),
            };

            let mut metadata = json!({
                "language": request.language,
                "exitCode": exit_code,
                "durationMs": elapsed,
                "truncated": spilled.path.is_some(),
                "imagePulled": pulled,
                "containment": containment,
                "stdout": stdout_text,
                "stderr": stderr_text,
                "containerCleanupFailed": cleanup_failed,
                "containerCleanupError": cleanup,
            });
            if let (Value::Object(map), Some(spilled)) =
                (&mut metadata, spilled.metadata().and_then(|value| value.as_object().cloned()))
            {
                for (key, value) in spilled {
                    map.insert(key, value);
                }
            }

            Ok(ToolOutput {
                text: format!(
                    "# isolation in force\n```json\n{}\n```\n\n# output\n{}",
                    serde_json::to_string_pretty(&containment).unwrap_or_default(),
                    text
                ),
                attachments: Vec::new(),
                metadata,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust::agent::Agent;
    use neurust::bus::Bus;
    use std::path::Path;

    fn context(dir: &Path) -> ToolContext {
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

    fn tool() -> SandboxTool {
        SandboxTool::default()
    }

    #[test]
    fn workspace_hardlink_scan_is_enabled_only_for_writable_runs() {
        let tool = tool();
        assert!(!tool.may_write_workspace(&json!({"code": "print(1)"})));
        assert!(tool.may_write_workspace(&json!({"code": "print(1)", "readWriteWorkspace": true})));

        let configured_writable =
            SandboxTool::new(SandboxConfig { read_write: true, ..SandboxConfig::default() });
        assert!(configured_writable.may_write_workspace(&json!({"code": "print(1)"})));
        assert!(
            !configured_writable
                .may_write_workspace(&json!({"code": "print(1)", "readWriteWorkspace": false}))
        );
    }

    #[test]
    fn sandbox_request_is_closed_data_for_the_host_executor() {
        let tool = SandboxTool::new(SandboxConfig {
            runtime: Some("podman".into()),
            image: "example.test/runner:stable".into(),
            memory_mb: 2048,
            cpus: 2.5,
            pids: 32,
            ..SandboxConfig::default()
        });
        let request = tool
            .run_request(&json!({"code": "print(2)", "language": "python", "timeout": 9000}))
            .expect("valid sandbox invocation");
        assert_eq!(request.runtime.as_deref(), Some("podman"));
        assert_eq!(request.image, "example.test/runner:stable");
        assert_eq!(request.language, "python");
        assert_eq!(request.argv, ["python3", "-c", "print(2)"]);
        assert!(!request.network);
        assert!(!request.read_write_workspace);
        assert_eq!(request.memory_mb, 2048);
        assert_eq!(request.cpu_cores, 2.5);
        assert_eq!(request.process_count, 32);
        assert_eq!(request.timeout_ms, 9000);
        assert!(matches!(tool.container_run_request(&json!({"code": "print(2)"})), Some(Ok(_))));
        assert!(matches!(
            tool.container_run_request(&json!({"code": "print(2)", "language": "perl"})),
            Some(Err(_))
        ));
        let context = context(std::path::Path::new("."));
        assert_eq!(
            tool.network_access(&context, &json!({"code": "print(2)"})),
            neurust::tool::NetworkAccess::None
        );
        assert_eq!(
            tool.network_access(&context, &json!({"code": "print(2)", "network": true})),
            neurust::tool::NetworkAccess::Unrestricted
        );
    }

    #[cfg(unix)]
    #[test]
    fn writable_sandbox_calls_include_whole_workspace_hardlinks() {
        let workspace = tempfile::tempdir().expect("workspace exists");
        let target = workspace.path().join("shared.txt");
        std::fs::write(&target, "shared").expect("target written");
        let alias = workspace.path().join("alias.txt");
        std::fs::hard_link(&target, &alias).expect("workspace alias created");
        let context = context(workspace.path());
        let tool = tool();

        let read_only = json!({"code": "print(1)"});
        assert!(
            neurust::tool::worker::hardlinked_write_targets(&tool, &context, &read_only)
                .expect("read-only call has no write targets")
                .is_empty()
        );

        let writable = json!({"code": "print(1)", "readWriteWorkspace": true});
        let found = neurust::tool::worker::hardlinked_write_targets(&tool, &context, &writable)
            .expect("writable call scans the full workspace");
        assert_eq!(found, vec![alias, target]);

        let approved = neurust::tool::worker::hardlinked_write_approval_snapshot(
            &tool,
            &context,
            &writable,
            &[],
        )
        .expect("writable call captures hard-link identities");
        assert_eq!(approved.iter().map(|target| target.path.clone()).collect::<Vec<_>>(), found);
        assert!(approved.iter().all(|target| target.identity.link_count == 2));
        assert_eq!(approved[0].identity.device, approved[1].identity.device);
        assert_eq!(approved[0].identity.inode, approved[1].identity.inode);
    }

    #[cfg(unix)]
    #[test]
    fn external_workspace_symlinks_are_reported_for_permission_admission() {
        let workspace = tempfile::tempdir().expect("workspace exists");
        let external = tempfile::tempdir().expect("external directory exists");
        let target = external.path().join("shared.txt");
        std::fs::write(&target, "external").expect("external target written");
        let link = workspace.path().join("shared.txt");
        std::os::unix::fs::symlink(&target, &link).expect("external symlink created");
        let context = context(workspace.path());
        let tool = tool();

        assert_eq!(tool.boundary_paths(&context, &Value::Null), vec![link]);
    }

    fn arg_of<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
        args.iter().position(|arg| arg == flag).and_then(|i| args.get(i + 1)).map(String::as_str)
    }

    /// The containment is the entire value of this tool. Assert it directly:
    /// a sandbox nobody checked is a claim, not a guarantee.
    #[test]
    fn a_run_is_networkless_read_only_and_unprivileged() {
        let tool = tool();
        let args = tool.build_run(
            "docker",
            "alpine:3.20",
            "/w",
            &["/bin/sh".into(), "-c".into(), "echo hi".into()],
            &Limits::default(),
            "test-container",
            &neurust::identity::Identity::anonymous(),
        );
        let joined = args.join(" ");

        assert!(joined.contains("--network none"), "no isolation without this: {joined}");
        assert!(joined.contains("--read-only"));
        assert!(joined.contains("--cap-drop ALL"));
        assert!(joined.contains("--security-opt no-new-privileges"));
        assert!(joined.contains("--user 65534:65534"));
        assert!(joined.contains("--pids-limit 128"));
        assert!(joined.contains("--memory 512m"));
        assert!(joined.contains("--tmpfs /tmp:rw,noexec,nosuid,size=64m"));
        assert!(joined.contains("--rm"));
    }

    /// The workspace is mounted read-only unless asked otherwise, so a tool
    /// call cannot quietly rewrite the user's source.
    #[test]
    fn the_workspace_is_read_only_by_default() {
        let tool = tool();
        let argv = vec!["/bin/sh".into(), "-c".into(), "echo hi".into()];
        let args = tool.build_run(
            "docker",
            "img",
            "/w",
            &argv,
            &Limits::default(),
            "test-container",
            &neurust::identity::Identity::anonymous(),
        );
        assert_eq!(arg_of(&args, "-v"), Some("/w:/workspace:ro"));
    }

    #[test]
    fn read_write_workspace_must_be_asked_for() {
        let tool = tool();
        let argv = vec!["/bin/sh".into(), "-c".into(), "echo hi".into()];
        let limits = Limits { read_write: true, ..Limits::default() };
        let args = tool.build_run(
            "docker",
            "img",
            "/w",
            &argv,
            &limits,
            "test-container",
            &neurust::identity::Identity::anonymous(),
        );
        assert_eq!(arg_of(&args, "-v"), Some("/w:/workspace:rw"));
    }

    /// The code is handed to the interpreter as one argv entry, so nothing in
    /// it is reinterpreted by a shell on the way in.
    #[test]
    fn code_is_a_single_argument_not_a_shell_string() {
        let tool = tool();
        let argv = vec!["/bin/sh".into(), "-c".into(), "rm -rf / ; echo $(whoami)".into()];
        let args = tool.build_run(
            "docker",
            "img",
            "/w",
            &argv,
            &Limits::default(),
            "test-container",
            &neurust::identity::Identity::anonymous(),
        );
        let position = args.len() - 1;
        assert_eq!(args[position], "rm -rf / ; echo $(whoami)");
    }

    #[test]
    fn languages_map_to_real_interpreters() {
        assert_eq!(interpreter("sh").unwrap()[0], "/bin/sh");
        assert_eq!(interpreter("python").unwrap()[0], "python3");
        assert_eq!(interpreter("node").unwrap()[0], "node");
        assert!(interpreter("brainfuck").is_err(), "an unknown language must not be guessed at");
    }

    /// A timeout kills the docker *client*. `docker run` only stops what it
    /// started when the client asks, so without a name the container keeps
    /// running, with its containment intact and nobody watching.
    #[test]
    fn a_run_is_named_so_a_timeout_can_reach_the_container() {
        let argv = vec!["/bin/sh".into(), "-c".into(), "sleep 999".into()];
        let args = tool().build_run(
            "docker",
            "img",
            "/w",
            &argv,
            &Limits::default(),
            "abc",
            &neurust::identity::Identity::anonymous(),
        );
        assert_eq!(arg_of(&args, "--name"), Some("abc"));
        assert!(
            args.windows(2).any(|w| w == ["--label", "engine.sandbox=true"]),
            "the container is not labelled with the host: {args:?}"
        );
    }

    /// The escalations a run asks for, under their own actions.
    #[test]
    fn the_containment_escapes_are_their_own_permission_actions() {
        let tool = tool();
        let context = context(std::path::Path::new("/w"));
        let checks = |input: serde_json::Value| tool.escalation_checks(&context, &input);

        // A default run needs nothing extra: the tool's own rule covers it.
        assert!(checks(json!({"code": "echo hi"})).is_empty());
        assert_eq!(checks(json!({"code": "x", "network": false})).len(), 0);

        assert_eq!(
            checks(json!({"code": "x", "network": true})),
            vec![(ACTION_SANDBOX_NETWORK.to_string(), vec![RESOURCE_NETWORK.to_string()])]
        );
        assert_eq!(
            checks(json!({"code": "x", "readWriteWorkspace": true})),
            vec![(
                ACTION_SANDBOX_READ_WRITE_WORKSPACE.to_string(),
                vec![RESOURCE_READ_WRITE_WORKSPACE.to_string()]
            )]
        );
        assert_eq!(
            checks(json!({"code": "x", "network": true, "readWriteWorkspace": true})).len(),
            2,
            "both escalations must be named, not merged into one"
        );
    }

    /// The escape is refused unless it is asked for *and* allowed.
    ///
    /// This is the case a resource-based split would have failed. `("sandbox",
    /// "*", Allow)` matches every resource, so naming the escalation `"network"`
    /// and listing it alongside the tool's own resources leaves it exactly as
    /// permissive as before, which is what the first attempt at this fix did.
    /// Only a separate **action** separates them, because the action is what a
    /// rule is matched against.
    #[test]
    fn a_blanket_sandbox_allow_does_not_concede_the_escapes() {
        let tool = tool();
        let context = context(std::path::Path::new("/w"));
        let rules = [("sandbox", "*", neurust::config::Effect::Allow)];
        let effect = |action: &str, resource: &str| {
            let mut effect = neurust::config::Effect::Ask;
            for (pattern_action, pattern_resource, rule_effect) in rules {
                if crate::util::wildcard_match(action, pattern_action)
                    && crate::util::wildcard_match(resource, pattern_resource)
                {
                    effect = rule_effect;
                }
            }
            effect
        };

        // The tool itself is allowed, and stays allowed, with no escalation asked for.
        assert_eq!(effect("sandbox", "*"), neurust::config::Effect::Allow);
        let plain = tool.escalation_checks(&context, &json!({"code": "echo hi"}));
        assert!(plain.is_empty(), "a default run asks for no escalation");

        // Asking for network reaches an action the blanket rule does not name.
        let network = tool.escalation_checks(&context, &json!({"code": "x", "network": true}));
        assert_eq!(network.len(), 1);
        let (action, resources) = &network[0];
        assert_eq!(action, ACTION_SANDBOX_NETWORK);
        assert_eq!(
            effect(action, &resources[0]),
            neurust::config::Effect::Ask,
            "`(\"sandbox\", \"*\", allow)` must not concede a network-enabled container"
        );

        // And it is permitted when a rule names that action.
        let explicit = [("sandbox", "*"), (ACTION_SANDBOX_NETWORK, "network")];
        let permitted = explicit.iter().any(|(a, r)| {
            crate::util::wildcard_match(ACTION_SANDBOX_NETWORK, a)
                && crate::util::wildcard_match(RESOURCE_NETWORK, r)
        });
        assert!(permitted, "naming the escalation must be able to grant it");

        // The writable workspace is gated the same way and separately.
        let writable =
            tool.escalation_checks(&context, &json!({"code": "x", "readWriteWorkspace": true}));
        assert_eq!(writable[0].0, ACTION_SANDBOX_READ_WRITE_WORKSPACE);
        assert_ne!(writable[0].0, network[0].0, "the two escalations must not share an action");
        assert_eq!(
            effect(&writable[0].0, &writable[0].1[0]),
            neurust::config::Effect::Ask,
            "a blanket allow must not concede a read-write workspace mount either"
        );
    }

    /// Empty input must be rejected before anything is spawned. This is the
    /// guard that keeps the restored tool honest.
    #[tokio::test]
    async fn empty_input_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let result = tool().execute(&context(dir.path()), json!({})).await;
        assert!(result.is_err(), "a sandbox run with no code must not succeed");
        assert!(result.unwrap_err().to_string().contains("sandbox"));
    }

    #[tokio::test]
    async fn whitespace_only_code_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let result = tool().execute(&context(dir.path()), json!({"code": "   \n  "})).await;
        assert!(result.is_err(), "whitespace is not code");
    }

    /// The defining property: with no runtime configured and none found, the
    /// tool refuses. It must never quietly run the code on the host instead.
    #[tokio::test]
    async fn a_missing_runtime_refuses_rather_than_running_unconfined() {
        let dir = tempfile::tempdir().unwrap();
        let tool = SandboxTool::new(SandboxConfig {
            runtime: Some("no-such-runtime-xyz".into()),
            ..SandboxConfig::default()
        });
        let err = tool
            .execute(&context(dir.path()), json!({"code": "echo hi"}))
            .await
            .expect_err("a missing runtime must not fall back to local execution");
        let message = err.to_string();
        assert!(message.contains("not on PATH"), "{message}");
        assert!(
            message.contains("will not run code on the host"),
            "a configured-but-missing runtime is the same refusal as no runtime: {message}"
        );
    }

    /// The message has to tell the user what to do, not merely refuse.
    #[test]
    fn the_refusal_explains_how_to_fix_it() {
        let message = no_runtime(&neurust::identity::Identity::anonymous()).to_string();
        assert!(message.contains("Docker"));
        assert!(message.contains("Podman"));
        assert!(message.contains("sandbox.runtime"));
    }
}
