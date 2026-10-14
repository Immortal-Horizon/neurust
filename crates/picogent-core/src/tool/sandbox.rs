//! `sandbox` — run code inside a container with real containment.
//!
//! ## Why this refuses to run code locally
//!
//! The version that was deleted in Phase 1 returned a successful
//! `ToolOutput` while doing nothing. The obvious "cheap" way to bring it back —
//! spawn `sh -c` on the host and call it a sandbox — is the same lie in a new
//! outfit. Unconfined execution wearing the name of a sandbox is *worse* than
//! no sandbox, because the name is the whole promise.
//!
//! So there is no fallback. If no container runtime is available, this returns
//! an error naming what is missing and executes nothing. That is the honest
//! outcome, and it is the reason the guard test below can pass at all.
//!
//! ## What containment is actually applied
//!
//! Every run reports the containment it got, in `metadata` and in the text the
//! model sees. A sandbox you cannot audit is a claim, not a guarantee.
//!
//! - No network unless explicitly asked for.
//! - Read-only root filesystem, with a small writable tmpfs at `/tmp`.
//! - All Linux capabilities dropped, `no-new-privileges` set.
//! - Memory, CPU and PID ceilings.
//! - Workspace mounted **read-only** unless `readWriteWorkspace` is set.
//! - Non-root user inside the container.
//! - Wall-clock timeout, and a hard cap on captured output.
//!
//! Container isolation is the containment boundary. It is not a perfect one —
//! kernel and runtime vulnerabilities exist — and the tool's output says so
//! rather than claiming an absolute.

use super::{Tool, ToolContext, ToolOutput, object_schema};
use crate::config::SandboxConfig;
use crate::error::{Error, Result};
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

const DEFAULT_TIMEOUT_MS: u64 = 60_000;
const MAX_OUTPUT_BYTES: usize = 64 * 1024;
const DEFAULT_MEMORY_MB: u64 = 512;
const DEFAULT_CPUS: f64 = 1.0;
const DEFAULT_PIDS: u64 = 128;
const CONTAINER_WORKDIR: &str = "/workspace";

/// Runtimes we will use, in preference order.
const KNOWN_RUNTIMES: &[&str] = &["docker", "podman"];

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
/// runtime at all, so both say the same thing — including the refusal to run
/// unconfined.
async fn find_runtime(configured: Option<&str>) -> Result<(String, PathBuf)> {
    if let Some(name) = configured {
        let path = lookup(name).ok_or_else(|| {
            Error::tool(
                "sandbox",
                format!(
                    "`{name}` is configured as the container runtime but is not on PATH. {}",
                    no_runtime().to_string().trim_start_matches("no container runtime found, so ")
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
    Err(no_runtime())
}

fn no_runtime() -> Error {
    Error::tool(
        "sandbox",
        "no container runtime found, so no isolation is available. \
         `sandbox` will not run code on the host unconfined — that is not a sandbox. \
         Install Docker or Podman, or set `sandbox.runtime` in picogent.json.",
    )
}

fn lookup(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(name))
        .find(|candidate| std::fs::metadata(candidate).map(|meta| !meta.is_dir()).unwrap_or(false))
}

pub struct SandboxTool {
    config: SandboxConfig,
}

impl Default for SandboxTool {
    fn default() -> Self {
        SandboxTool { config: SandboxConfig::default() }
    }
}

impl SandboxTool {
    pub fn new(config: SandboxConfig) -> Self {
        SandboxTool { config }
    }

    /// Checks the runtime can actually start containers, not just that the
    /// binary exists. Docker installed with the daemon stopped is the common
    /// case, and "cannot connect to the Docker daemon" is not an isolation
    /// failure the model can do anything about.
    async fn check_runtime(runtime: &str, path: &PathBuf) -> Result<()> {
        let output = Command::new(path)
            .arg("info")
            .arg("--format")
            .arg("{{.ServerVersion}}")
            .kill_on_drop(true)
            .output()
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
    async fn ensure_image(path: &PathBuf, image: &str) -> Result<bool> {
        let present = Command::new(path)
            .args(["image", "inspect", image])
            .kill_on_drop(true)
            .output()
            .await
            .map_err(|err| Error::tool("sandbox", format!("could not inspect `{image}`: {err}")))?;
        if present.status.success() {
            return Ok(false);
        }
        tracing::info!(target: "picogent::sandbox", "pulling sandbox image {image}");
        let pull =
            Command::new(path).args(["pull", image]).kill_on_drop(true).output().await.map_err(
                |err| Error::tool("sandbox", format!("could not pull `{image}`: {err}")),
            )?;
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
    pub fn build_run(
        &self,
        runtime: &str,
        image: &str,
        workspace: &str,
        argv: &[String],
        limits: &Limits,
    ) -> Vec<String> {
        let mut args: Vec<String> = vec!["run".into(), "--rm".into()];
        if !limits.network {
            // The single most important flag. Without it, "sandboxed" code can
            // exfiltrate everything it can read.
            args.push("--network".into());
            args.push("none".into());
        }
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

/// The knobs a single run may change.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub network: bool,
    pub read_write: bool,
    pub memory_mb: u64,
    pub cpus: f64,
    pub pids: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            network: false,
            read_write: false,
            memory_mb: DEFAULT_MEMORY_MB,
            cpus: DEFAULT_CPUS,
            pids: DEFAULT_PIDS,
        }
    }
}

impl Tool for SandboxTool {
    fn name(&self) -> &'static str {
        "sandbox"
    }

    fn description(&self) -> &'static str {
        "Run code inside a container with no network, a read-only filesystem and resource limits. \
         Refuses to run if no container runtime is available."
    }

    fn guidance(&self) -> &'static str {
        "Run code in a container: no network, read-only root, memory/cpu/pid limits, workspace \
         mounted read-only. Use `shell` instead for ordinary commands in the workspace."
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

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let code = super::required_param("sandbox", &input, "code")?;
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

            let mut limits = Limits::default();
            limits.network = input.get("network").and_then(Value::as_bool).unwrap_or(false);
            limits.read_write =
                input.get("readWriteWorkspace").and_then(Value::as_bool).unwrap_or(false);
            limits.memory_mb = input
                .get("memoryMb")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_MEMORY_MB)
                .clamp(64, 8192);
            limits.cpus =
                input.get("cpus").and_then(Value::as_f64).unwrap_or(DEFAULT_CPUS).clamp(0.1, 8.0);
            limits.pids =
                input.get("pids").and_then(Value::as_u64).unwrap_or(DEFAULT_PIDS).clamp(8, 4096);
            let timeout_ms = input
                .get("timeout")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_TIMEOUT_MS)
                .clamp(1000, 600_000);

            let (runtime, path) = find_runtime(self.config.runtime.as_deref()).await?;
            SandboxTool::check_runtime(&runtime, &path).await?;
            let pulled = SandboxTool::ensure_image(&path, &self.config.image).await?;

            let workspace = ctx.workspace_root.to_string_lossy().to_string();
            let args = self.build_run(&runtime, &self.config.image, &workspace, &argv, &limits);

            let started = std::time::Instant::now();
            let mut child = Command::new(&path)
                .args(&args)
                .stdin(std::process::Stdio::null())
                // Both streams must be piped, or `.take()` hands back `None` and
                // the tool reports an empty success — which is exactly what it did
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
            // Drain both concurrently. Docker reports progress — and on a first
            // run an entire image pull — on stderr, so filling that pipe blocks
            // the daemon, and a blocked daemon looks exactly like a hang.
            let read = async {
                let (out, err_out) = tokio::join!(
                    async {
                        match stdout {
                            Some(stream) => collect(stream).await,
                            None => String::new(),
                        }
                    },
                    async {
                        match stderr {
                            Some(stream) => collect(stream).await,
                            None => String::new(),
                        }
                    }
                );
                (out, err_out)
            };
            let (stdout_text, stderr_text) = tokio::select! {
                result = read => result,
                _ = tokio::time::sleep(Duration::from_millis(timeout_ms)) => {
                    let _ = child.kill().await;
                    (
                        String::new(),
                        format!("sandboxed code timed out after {timeout_ms}ms"),
                    )
                }
            };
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
                Some(code) => body.push_str(&format!("\n[exit code {code}]\n")),
                None => body.push_str("\n[killed before it exited]\n"),
            }

            // The containment, stated where the model will read it.
            let containment = json!({
                "runtime": runtime,
                "image": self.config.image,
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
            let (text, truncated) = crate::util::truncate_bytes(&body, MAX_OUTPUT_BYTES);

            Ok(ToolOutput {
                text: format!(
                    "# isolation in force\n```json\n{}\n```\n\n# output\n{}",
                    serde_json::to_string_pretty(&containment).unwrap_or_default(),
                    text
                ),
                attachments: Vec::new(),
                metadata: json!({
                    "language": language,
                    "exitCode": exit_code,
                    "durationMs": elapsed,
                    "truncated": truncated,
                    "imagePulled": pulled,
                    "containment": containment,
                    "stdout": stdout_text,
                    "stderr": stderr_text,
                }),
            })
        })
    }
}

async fn collect<S>(stream: S) -> String
where
    S: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    let mut lines = BufReader::new(stream).lines();
    let mut out = String::new();
    while let Ok(Some(line)) = lines.next_line().await {
        out.push_str(&line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::Agent;
    use crate::bus::Bus;
    use std::path::Path;

    fn context(dir: &Path) -> ToolContext {
        ToolContext {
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
        let args = tool.build_run("docker", "img", "/w", &argv, &Limits::default());
        assert_eq!(arg_of(&args, "-v"), Some("/w:/workspace:ro"));
    }

    #[test]
    fn read_write_workspace_must_be_asked_for() {
        let tool = tool();
        let argv = vec!["/bin/sh".into(), "-c".into(), "echo hi".into()];
        let limits = Limits { read_write: true, ..Limits::default() };
        let args = tool.build_run("docker", "img", "/w", &argv, &limits);
        assert_eq!(arg_of(&args, "-v"), Some("/w:/workspace:rw"));
    }

    /// The code is handed to the interpreter as one argv entry, so nothing in
    /// it is reinterpreted by a shell on the way in.
    #[test]
    fn code_is_a_single_argument_not_a_shell_string() {
        let tool = tool();
        let argv = vec!["/bin/sh".into(), "-c".into(), "rm -rf / ; echo $(whoami)".into()];
        let args = tool.build_run("docker", "img", "/w", &argv, &Limits::default());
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
            runtime: Some("picogent-no-such-runtime-xyz".into()),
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
        let message = no_runtime().to_string();
        assert!(message.contains("Docker"));
        assert!(message.contains("Podman"));
        assert!(message.contains("sandbox.runtime"));
    }
}
