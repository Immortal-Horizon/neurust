//! Model-facing schema and request construction for a container sandbox.
//!
//! This crate does not launch a runtime. The host must consume the closed
//! request through its verified container service; in-process execution fails
//! closed.

use super::{Tool, ToolContext, ToolOutput, object_schema};
use futures_util::future::BoxFuture;
use neurust_core::config::SandboxConfig;
use neurust_core::error::{Error, Result};
use serde_json::{Value, json};
use std::path::PathBuf;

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
    pub fn run_request(&self, input: &Value) -> Result<neurust_core::tool::ContainerRunRequest> {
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

        Ok(neurust_core::tool::ContainerRunRequest {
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
        "Submit code to the host's verified container service. The call fails if the host has no isolated route."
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

    fn network_access(
        &self,
        _ctx: &ToolContext,
        input: &Value,
    ) -> neurust_core::tool::NetworkAccess {
        match self.run_request(input) {
            Ok(request) if request.network => neurust_core::tool::NetworkAccess::Unrestricted,
            Ok(_) => neurust_core::tool::NetworkAccess::None,
            Err(_) => neurust_core::tool::NetworkAccess::Unrestricted,
        }
    }

    fn egress_policy_scope(&self) -> neurust_core::tool::EgressPolicyScope {
        neurust_core::tool::EgressPolicyScope::BrokerAllowlist
    }

    fn container_run_request(
        &self,
        input: &Value,
    ) -> Option<std::result::Result<neurust_core::tool::ContainerRunRequest, String>> {
        Some(self.run_request(input).map_err(|error| error.to_string()))
    }

    fn execute<'a>(
        &'a self,
        _ctx: &'a ToolContext,
        _input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            Err(Error::tool(
                "sandbox",
                "requires a host-provided container service; no runtime was launched",
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust_core::agent::Agent;
    use neurust_core::bus::Bus;
    use std::path::Path;

    fn context(dir: &Path) -> ToolContext {
        ToolContext {
            workspace_fs: None,
            identity: std::sync::Arc::new(neurust_core::identity::Identity::anonymous()),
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
            image: "example.test/runner:stable".into(),
            memory_mb: 2048,
            cpus: 2.5,
            pids: 32,
            ..SandboxConfig::default()
        });
        let request = tool
            .run_request(&json!({"code": "print(2)", "language": "python", "timeout": 9000}))
            .expect("valid sandbox invocation");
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
            neurust_core::tool::NetworkAccess::None
        );
        assert_eq!(
            tool.network_access(&context, &json!({"code": "print(2)", "network": true})),
            neurust_core::tool::NetworkAccess::Unrestricted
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
            neurust_core::tool::worker::hardlinked_write_targets(&tool, &context, &read_only)
                .expect("read-only call has no write targets")
                .is_empty()
        );

        let writable = json!({"code": "print(1)", "readWriteWorkspace": true});
        let found =
            neurust_core::tool::worker::hardlinked_write_targets(&tool, &context, &writable)
                .expect("writable call scans the full workspace");
        assert_eq!(found, vec![alias, target]);

        let approved = neurust_core::tool::worker::hardlinked_write_approval_snapshot(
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

    #[test]
    fn languages_map_to_real_interpreters() {
        assert_eq!(interpreter("sh").unwrap()[0], "/bin/sh");
        assert_eq!(interpreter("python").unwrap()[0], "python3");
        assert_eq!(interpreter("node").unwrap()[0], "node");
        assert!(interpreter("brainfuck").is_err(), "an unknown language must not be guessed at");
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
        let rules = [("sandbox", "*", neurust_core::config::Effect::Allow)];
        let effect = |action: &str, resource: &str| {
            let mut effect = neurust_core::config::Effect::Ask;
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
        assert_eq!(effect("sandbox", "*"), neurust_core::config::Effect::Allow);
        let plain = tool.escalation_checks(&context, &json!({"code": "echo hi"}));
        assert!(plain.is_empty(), "a default run asks for no escalation");

        // Asking for network reaches an action the blanket rule does not name.
        let network = tool.escalation_checks(&context, &json!({"code": "x", "network": true}));
        assert_eq!(network.len(), 1);
        let (action, resources) = &network[0];
        assert_eq!(action, ACTION_SANDBOX_NETWORK);
        assert_eq!(
            effect(action, &resources[0]),
            neurust_core::config::Effect::Ask,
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
            neurust_core::config::Effect::Ask,
            "a blanket allow must not concede a read-write workspace mount either"
        );
    }

    #[test]
    fn empty_input_is_refused_before_host_admission() {
        assert!(tool().run_request(&json!({})).is_err());
    }

    #[test]
    fn whitespace_only_code_is_refused_before_host_admission() {
        assert!(tool().run_request(&json!({"code": "   \n  "})).is_err());
    }

    #[tokio::test]
    async fn in_process_execution_requires_a_host_container_service() {
        let dir = tempfile::tempdir().unwrap();
        let error = tool()
            .execute(&context(dir.path()), json!({"code": "echo hi"}))
            .await
            .expect_err("the in-process path must not launch a runtime");
        assert!(error.to_string().contains("host-provided container service"));
    }
}
