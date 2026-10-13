//! `shell` — run a command in the workspace.

use super::{object_schema, resolve_path, Tool, ToolContext, ToolOutput};
use crate::error::{Error, Result};
use futures_util::future::BoxFuture;
use serde_json::{json, Value};
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::Command;

pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;
const MAX_OUTPUT_BYTES: usize = 64 * 1024;

pub struct ShellTool;

impl Tool for ShellTool {
    fn name(&self) -> &'static str {
        "shell"
    }

    fn description(&self) -> &'static str {
        "Run a shell command in the working directory. Output beyond the tail is written to a file."
    }

    fn guidance(&self) -> &'static str {
        "Run a shell command. Set `background: true` for long-running processes; they keep running and notify on completion."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "command": {"type": "string", "description": "The command line to run."},
                "workdir": {"type": "string", "description": "Directory to run in. Defaults to the working directory."},
                "timeout": {"type": "integer", "description": "Timeout in milliseconds.", "minimum": 1, "maximum": 600000, "default": 120000},
                "background": {"type": "boolean", "description": "Run without waiting for completion.", "default": false}
            }),
            &["command"],
        )
    }

    fn permission_resources(&self, input: &Value) -> Vec<String> {
        input
            .get("command")
            .and_then(Value::as_str)
            .map(|command| vec![shell_permission_resource(command)])
            .unwrap_or_default()
    }

    fn execute<'a>(&'a self, ctx: &'a ToolContext, input: Value) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let command = super::required_param("shell", &input, "command")?;
            let workdir = match input.get("workdir").and_then(Value::as_str) {
                Some(dir) => resolve_path(&ctx.cwd, dir),
                None => ctx.cwd.clone(),
            };
            let timeout = input
                .get("timeout")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_TIMEOUT_MS)
                .clamp(1, 600_000);
            if input.get("background").and_then(Value::as_bool).unwrap_or(false) {
                return Err(Error::tool("shell", "background execution is not supported yet"));
            }

            let program = shell_program();
            let args = shell_args(program, &command);
            let mut child = Command::new(program)
                .args(&args)
                .current_dir(&workdir)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .stdin(Stdio::null())
                .kill_on_drop(true)
                .spawn()
                .map_err(|err| Error::tool("shell", format!("failed to start `{command}`: {err}")))?;

            let stdout = child.stdout.take();
            let stderr = child.stderr.take();
            let started = Instant::now();

            let stdout_stream = async {
                match stdout {
                    Some(stream) => collect(stream).await,
                    None => String::new(),
                }
            };
            let stderr_stream = async {
                match stderr {
                    Some(stream) => collect(stream).await,
                    None => String::new(),
                }
            };
            let (stdout_text, stderr_text, timed_out) = tokio::select! {
                result = async { tokio::join!(stdout_stream, stderr_stream) } => {
                    let (stdout, stderr) = result;
                    (stdout, stderr, false)
                },
                _ = tokio::time::sleep(Duration::from_millis(timeout)) => {
                    let _ = child.kill().await;
                    (String::new(), format!("command timed out after {timeout}ms"), true)
                }
            };
            let status = child.wait().await.ok();
            let elapsed = started.elapsed().as_millis() as u64;

            let mut combined = String::new();
            if !stdout_text.trim().is_empty() {
                combined.push_str(stdout_text.trim_end());
                combined.push('\n');
            }
            if !stderr_text.trim().is_empty() {
                if !combined.is_empty() {
                    combined.push('\n');
                }
                combined.push_str("stderr: ");
                combined.push_str(stderr_text.trim_end());
                combined.push('\n');
            }
            let exit_code = status.and_then(|status| status.code());
            let _success = exit_code == Some(0) && !timed_out;
            if timed_out {
                combined.push_str(&format!("\n[timed out after {timeout}ms]\n"));
            } else if let Some(code) = exit_code {
                combined.push_str(&format!("\n[exit code {code}]\n"));
            }

            let (text, truncated) = crate::util::truncate_bytes(&combined, MAX_OUTPUT_BYTES);
            Ok(ToolOutput {
                text,
                attachments: Vec::new(),
                metadata: json!({
                    "command": command,
                    "exitCode": exit_code,
                    "timedOut": timed_out,
                    "durationMs": elapsed,
                    "truncated": truncated,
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

/// The permission resource: the first two words of the command, so `git *`
/// covers every git invocation.
pub fn shell_permission_resource(command: &str) -> String {
    let mut words = command.split_whitespace();
    let first = words.next().unwrap_or_default();
    match words.next() {
        Some(second) if !second.starts_with('-') => format!("{first} {second}"),
        _ => first.to_string(),
    }
}

pub fn shell_program() -> &'static str {
    if cfg!(windows) {
        "powershell.exe"
    } else {
        "sh"
    }
}

pub fn shell_args(program: &str, command: &str) -> Vec<String> {
    if program.contains("powershell") {
        vec!["-NoProfile".to_string(), "-Command".to_string(), command.to_string()]
    } else {
        vec!["-lc".to_string(), command.to_string()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolContext;

    fn ctx(cwd: &std::path::Path) -> ToolContext {
        ToolContext {
            subagent: None,
            interaction: None,
            interrupt: None,
            session_id: "ses_1".to_string(),
            message_id: "msg_1".to_string(),
            call_id: "call_1".to_string(),
            agent: crate::agent::builtins().into_iter().next().unwrap(),
            cwd: cwd.to_path_buf(),
            workspace_root: cwd.to_path_buf(),
            bus: crate::bus::Bus::new(8),
            permissions: None,
        }
    }

    #[tokio::test]
    async fn runs_a_command_and_reports_the_exit_code() {
        let dir = tempfile::tempdir().unwrap();
        let context = ctx(dir.path());
        let output = ShellTool.execute(&context, json!({"command": "echo hello"})).await.unwrap();
        assert!(output.text.contains("hello"));
        assert_eq!(output.metadata["exitCode"], 0);
    }

    #[tokio::test]
    async fn captures_non_zero_exit_codes() {
        let dir = tempfile::tempdir().unwrap();
        let context = ctx(dir.path());
        let command = if cfg!(windows) { "exit 3" } else { "exit 3" };
        let output = ShellTool.execute(&context, json!({"command": command})).await.unwrap();
        assert_eq!(output.metadata["exitCode"], 3);
        assert!(output.text.contains("exit code 3"));
    }

    #[tokio::test]
    async fn captures_stderr() {
        let dir = tempfile::tempdir().unwrap();
        let context = ctx(dir.path());
        let command = if cfg!(windows) {
            "Write-Error 'boom'; exit 1"
        } else {
            "echo boom 1>&2; exit 1"
        };
        let output = ShellTool.execute(&context, json!({"command": command})).await.unwrap();
        assert!(output.metadata["stderr"].as_str().unwrap().contains("boom"));
    }

    #[tokio::test]
    async fn honors_the_workdir() {
        let dir = tempfile::tempdir().unwrap();
        let nested = dir.path().join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(nested.join("marker.txt"), "x").unwrap();
        let context = ctx(dir.path());
        let command = if cfg!(windows) { "Get-ChildItem -Name" } else { "ls" };
        let output = ShellTool
            .execute(&context, json!({"command": command, "workdir": "nested"}))
            .await
            .unwrap();
        assert!(output.text.contains("marker.txt"));
    }

    #[tokio::test]
    async fn background_execution_is_rejected_for_now() {
        let dir = tempfile::tempdir().unwrap();
        let context = ctx(dir.path());
        assert!(ShellTool.execute(&context, json!({"command": "sleep 5", "background": true})).await.is_err());
    }

    #[test]
    fn permission_resources_use_the_command_and_subcommand() {
        assert_eq!(shell_permission_resource("git status"), "git status");
        assert_eq!(shell_permission_resource("cargo test --all"), "cargo test");
        assert_eq!(shell_permission_resource("ls"), "ls");
        assert_eq!(shell_permission_resource("  git   diff  "), "git diff");
    }

    #[test]
    fn shell_args_match_the_program() {
        assert_eq!(shell_args("sh", "echo hi"), vec!["-lc".to_string(), "echo hi".to_string()]);
        assert_eq!(
            shell_args("powershell.exe", "echo hi"),
            vec!["-NoProfile".to_string(), "-Command".to_string(), "echo hi".to_string()]
        );
    }
}