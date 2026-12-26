//! The engine's seam between admitted tool calls and their implementation.
//!
//! The compatibility executor calls tools in process only when they do not
//! declare a worker contract. A supervised executor must use a bounded worker
//! protocol and must never serialize [`super::ToolContext`]. In-process calls
//! do not provide process isolation or sandboxing.

use super::{NetworkAccess, NetworkDestination, ToolContext, ToolOutput, ToolRegistration};
use crate::error::Result;
use crate::permission::{EgressGrant, SystemToolCeiling, ToolAccessPolicy};
use crate::tool::worker::HardlinkWriteApproval;
use futures_util::future::BoxFuture;
use serde_json::Value;
use std::sync::Arc;

/// Identifiers captured for one admitted worker execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkerCallIdentity {
    pub execution_id: String,
    pub fence_generation: u64,
    pub session_id: String,
    pub policy_generation: u64,
    pub call_id: String,
}

/// Execution-scoped network authority captured after session admission.
///
/// A worker executor uses this snapshot to configure the daemon broker. Task
/// policy remains authoritative for scheduled calls; interactive calls receive
/// only the exact destinations declared by the selected tool call.
#[derive(Clone, Debug, Default)]
pub struct ToolExecutionCapabilities {
    pub network_access: NetworkAccess,
    pub task_policy: Option<Arc<ToolAccessPolicy>>,
    /// Per-capability selections captured when the interactive prompt was
    /// admitted. Task policy selections remain in `task_policy`.
    pub sandbox_modes: std::collections::BTreeMap<String, crate::permission::SandboxSelection>,
    /// Administrator policy captured when this turn was admitted.
    pub system_tool_ceiling: Arc<SystemToolCeiling>,
    /// Host-configured interactive destinations for a tool that declares the
    /// broker allowlist scope. Ignored whenever task policy is set.
    pub session_egress_allowlist: Option<Vec<NetworkDestination>>,
    /// Durable session policy version captured when this turn was admitted.
    pub policy_generation: u64,
    /// Host-approved exception for workspace targets with external hard links.
    pub allow_hardlink_writes: bool,
    /// Exact hard-linked write targets admitted during permission preflight.
    /// Host-only state for executors to revalidate before starting the tool.
    pub approved_hardlink_paths: Vec<HardlinkWriteApproval>,
    /// Host-approved relative secret paths named by this exact read call.
    pub sensitive_read_paths: Vec<std::path::PathBuf>,
    /// Canonical external files explicitly approved by this session. This is
    /// host-only launcher state and is never serialized in `WorkerRequest`.
    pub approved_external_paths: Vec<ApprovedExternalPath>,
}

/// A host-resolved target and the path through which the admitted tool will
/// access it inside the worker's filesystem view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApprovedExternalPath {
    pub host_path: std::path::PathBuf,
    pub tool_path: std::path::PathBuf,
}

impl ToolExecutionCapabilities {
    /// The host-side egress policy for this call. This value must never be
    /// serialized to the worker; it configures daemon-side broker admission.
    #[must_use]
    pub fn egress_policy(&self, tool: &str) -> ToolAccessPolicy {
        let mut policy = if let Some(policy) = &self.task_policy {
            policy.as_ref().clone()
        } else {
            let egress = if let Some(destinations) = &self.session_egress_allowlist {
                destinations
                    .iter()
                    .map(|destination| EgressGrant {
                        tool: tool.to_owned(),
                        host: destination.host.clone(),
                        ports: vec![destination.port],
                    })
                    .collect()
            } else {
                match &self.network_access {
                    NetworkAccess::Destinations(destinations) => destinations
                        .iter()
                        .map(|destination: &NetworkDestination| EgressGrant {
                            tool: tool.to_owned(),
                            host: destination.host.clone(),
                            ports: vec![destination.port],
                        })
                        .collect(),
                    NetworkAccess::None | NetworkAccess::Unrestricted => Vec::new(),
                }
            };
            ToolAccessPolicy {
                tools: Vec::new(),
                egress,
                sandbox_modes: Default::default(),
                allow_hardlink_writes: false,
            }
        };
        if let Some(ceiling) = &self.system_tool_ceiling.egress {
            for grant in &mut policy.egress {
                grant.ports.retain(|port| {
                    ceiling.iter().any(|allowed| {
                        allowed.tool == tool
                            && allowed.host.eq_ignore_ascii_case(&grant.host)
                            && allowed.ports.contains(port)
                    })
                });
            }
            policy.egress.retain(|grant| grant.tool == tool && !grant.ports.is_empty());
        }
        policy
    }

    /// Effective worker ceilings after the call's permissions are admitted.
    /// Task grants set memory and process bounds explicitly; interactive calls
    /// use the worker type's compiled defaults.
    #[must_use]
    pub fn resource_limits(
        &self,
        tool: &str,
        worker: &super::worker::WorkerSpec,
    ) -> super::worker::DefaultResourceLimits {
        let mut limits = worker.default_resources;
        if let Some(grant) = self
            .task_policy
            .as_ref()
            .and_then(|policy| policy.tools.iter().find(|grant| grant.name == tool))
        {
            limits.memory_bytes = grant.memory_bytes;
            limits.process_count = grant.process_count;
        }
        if let Some(maximum) = self.system_tool_ceiling.max_memory_bytes {
            limits.memory_bytes = limits.memory_bytes.min(maximum);
        }
        if let Some(maximum) = self.system_tool_ceiling.max_process_count {
            limits.process_count = limits.process_count.min(maximum);
        }
        limits
    }

    /// Construct the closed worker envelope from a call that has already
    /// passed session permission admission. Host authority stays here; only
    /// the exact destination list and numeric ceilings enter the envelope.
    pub fn worker_request(
        &self,
        tool: &ToolRegistration,
        input: Value,
        identity: WorkerCallIdentity,
    ) -> std::result::Result<super::worker::WorkerRequest, String> {
        use super::worker::{CapabilityManifest, PROTOCOL_VERSION, WorkerRequest};
        use crate::permission::{NetworkScope, SandboxMode, SandboxSelection};

        let WorkerCallIdentity {
            execution_id,
            fence_generation,
            session_id,
            policy_generation,
            call_id,
        } = identity;

        let spec = tool
            .worker_spec()
            .ok_or_else(|| format!("tool `{}` has no worker contract", tool.name()))?;
        let capability = spec.sandbox_capability();
        let selection = self
            .task_policy
            .as_ref()
            .and_then(|policy| policy.sandbox_modes.get(capability))
            .or_else(|| self.sandbox_modes.get(capability))
            .copied()
            .unwrap_or(SandboxSelection::default());
        if selection.mode != SandboxMode::Secure && !selection.acknowledged {
            return Err(format!(
                "sandbox mode for capability `{capability}` requires explicit acknowledgement"
            ));
        }
        if !self.system_tool_ceiling.allows_sandbox_mode(capability, selection.mode) {
            return Err(format!(
                "administrator policy does not allow the selected sandbox mode for capability `{capability}`"
            ));
        }
        if let Some(scope) = selection.network_scope {
            if scope == NetworkScope::Unrestricted && !selection.network_scope_acknowledged {
                return Err(format!(
                    "unrestricted network scope for capability `{capability}` requires explicit acknowledgement"
                ));
            }
            if !self.system_tool_ceiling.allows_network_scope(capability, scope) {
                return Err(format!(
                    "administrator policy does not allow network scope `{scope:?}` for capability `{capability}`"
                ));
            }
        } else if selection.network_scope_acknowledged {
            return Err(format!(
                "network-scope acknowledgement for capability `{capability}` has no selected scope"
            ));
        }
        let defaults = self.resource_limits(tool.name(), &spec);
        let timeout_ms = input
            .get("timeout")
            .and_then(serde_json::Value::as_u64)
            .map(|timeout| timeout.clamp(1_000, spec.max_timeout_ms))
            .unwrap_or(spec.default_timeout_ms);
        let egress: Vec<NetworkDestination> = if selection
            .network_scope
            .is_some_and(|scope| scope != NetworkScope::BrokeredDestinations)
        {
            Vec::new()
        } else if let Some(policy) = &self.task_policy {
            policy
                .egress
                .iter()
                .filter(|grant| grant.tool == tool.name())
                .flat_map(|grant| {
                    grant
                        .ports
                        .iter()
                        .map(|port| NetworkDestination { host: grant.host.clone(), port: *port })
                })
                .collect()
        } else if let Some(destinations) = &self.session_egress_allowlist {
            destinations.clone()
        } else {
            match &self.network_access {
                NetworkAccess::Destinations(destinations) => destinations.clone(),
                NetworkAccess::None | NetworkAccess::Unrestricted => Vec::new(),
            }
        };
        let egress = if let Some(ceiling) = &self.system_tool_ceiling.egress {
            egress
                .into_iter()
                .filter(|destination| {
                    ceiling.iter().any(|grant| {
                        grant.tool == tool.name()
                            && grant.host.eq_ignore_ascii_case(&destination.host)
                            && grant.ports.contains(&destination.port)
                    })
                })
                .collect()
        } else {
            egress
        };
        let workspace = spec.workspace;
        let worker_input = tool.worker_input(&input)?;
        let request = WorkerRequest {
            protocol: PROTOCOL_VERSION,
            execution_id,
            fence_generation,
            session_id,
            call_id,
            tool: spec,
            input: worker_input,
            policy_generation,
            capabilities: CapabilityManifest {
                workspace,
                sandbox_mode: selection.mode,
                network_scope: selection.network_scope,
                workspace_origin: None,
                external_workspace_roots: Vec::new(),
                sensitive_read_paths: self.sensitive_read_paths.clone(),
                allow_hardlink_writes: self.allow_hardlink_writes
                    || self.task_policy.as_ref().is_some_and(|policy| policy.allow_hardlink_writes),
                egress,
                timeout_ms,
                memory_bytes: defaults.memory_bytes,
                process_count: defaults.process_count,
                output_bytes: defaults.output_bytes,
            },
        };
        super::worker::serialize_request(&request)?;
        Ok(request)
    }
}

/// Runs one tool call after the session runner has admitted its permissions.
///
/// Keeping this after admission leaves tool visibility, policy checks,
/// permission prompts, and durable result recording under session control.
pub trait ToolExecutor: Send + Sync {
    /// Execute a selected tool. Implementations must return one bounded result
    /// or an error; the runner remains responsible for recording the outcome.
    fn execute<'a>(
        &'a self,
        tool: Arc<ToolRegistration>,
        context: &'a ToolContext,
        input: Value,
        capabilities: ToolExecutionCapabilities,
    ) -> BoxFuture<'a, Result<ToolOutput>>;

    /// Release resources owned by one durable session, such as a persistent
    /// sandbox worker. Executors without session-scoped resources need not
    /// override this hook.
    fn close_session<'a>(&'a self, _session_id: &'a str) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    /// Release every long-lived resource before the host shuts down.
    fn shutdown<'a>(&'a self) -> BoxFuture<'a, Result<()>> {
        Box::pin(async { Ok(()) })
    }
}

/// Compatibility executor for tools without a worker contract.
///
/// Tools with a worker contract fail closed until the host installs an
/// executor that runs them through an isolated worker. This executor makes no
/// isolation claim for tools that remain in process.
#[derive(Default)]
pub struct InProcessToolExecutor;

impl ToolExecutor for InProcessToolExecutor {
    fn execute<'a>(
        &'a self,
        tool: Arc<ToolRegistration>,
        context: &'a ToolContext,
        input: Value,
        capabilities: ToolExecutionCapabilities,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            if capabilities.system_tool_ceiling.require_strong_sandbox
                && !tool.runs_in_daemon_for_input(&input)
            {
                return Err(crate::error::Error::tool(
                    tool.name(),
                    "administrator policy requires a verified OS sandbox, but this execution route is in process",
                ));
            }
            reject_unisolated_worker(tool.as_ref(), &input)?;
            tool.execute(context, input, capabilities).await
        })
    }
}

fn reject_unisolated_worker(tool: &ToolRegistration, input: &Value) -> Result<()> {
    if tool.worker_spec().is_some() && !tool.runs_in_daemon_for_input(input) {
        return Err(crate::error::Error::tool(
            tool.name(),
            "requires an isolated worker, but this host has not configured one",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::worker::{DefaultResourceLimits, WorkerSpec, WorkspaceAccess};
    use crate::tool::{NetworkAccess, Tool, ToolContext};
    use serde_json::{Value, json};
    use std::collections::BTreeMap;

    struct WorkerToolFixture(Arc<std::sync::atomic::AtomicBool>);

    impl crate::tool::Tool for WorkerToolFixture {
        fn name(&self) -> &'static str {
            "worker_fixture"
        }
        fn description(&self) -> &'static str {
            "fixture"
        }
        fn schema(&self) -> Value {
            json!({"type": "object"})
        }
        fn execute<'a>(
            &'a self,
            _ctx: &'a ToolContext,
            _input: Value,
        ) -> BoxFuture<'a, Result<ToolOutput>> {
            Box::pin(async move {
                self.0.store(true, std::sync::atomic::Ordering::Relaxed);
                Ok(ToolOutput::default())
            })
        }
    }

    struct WorkerToolFixturePolicy;
    impl crate::tool::ToolPolicy for WorkerToolFixturePolicy {
        fn network_access(
            &self,
            _tool: &dyn Tool,
            _ctx: &ToolContext,
            _input: &Value,
        ) -> NetworkAccess {
            NetworkAccess::None
        }
    }

    struct WorkerToolFixtureExecution {
        worker: bool,
        daemon: bool,
    }
    impl crate::tool::ToolExecution for WorkerToolFixtureExecution {
        fn worker_spec(&self) -> Option<WorkerSpec> {
            self.worker.then(|| {
                WorkerSpec::new(
                    "fixture.fetch",
                    json!({"user_agent": "fixture"}),
                    WorkspaceAccess::None,
                    DefaultResourceLimits {
                        memory_bytes: 256 * 1024 * 1024,
                        process_count: 1,
                        output_bytes: 256 * 1024,
                    },
                    5_000,
                    120_000,
                )
            })
        }
        fn worker_input(&self, input: &Value) -> std::result::Result<Value, String> {
            Ok(json!({"adapted": input}))
        }
        fn runs_in_daemon(&self) -> bool {
            self.daemon
        }
    }

    fn fixture(
        worker: bool,
        executed: Arc<std::sync::atomic::AtomicBool>,
        daemon: bool,
    ) -> Arc<ToolRegistration> {
        Arc::new(
            ToolRegistration::new(Arc::new(WorkerToolFixture(executed)))
                .with_policy(Arc::new(WorkerToolFixturePolicy))
                .with_execution(Arc::new(WorkerToolFixtureExecution { worker, daemon })),
        )
    }

    fn context() -> ToolContext {
        ToolContext {
            workspace_fs: None,
            output_store: None,
            identity: Arc::new(crate::identity::Identity::anonymous()),
            subagent: None,
            interaction: None,
            interrupt: None,
            session_id: "ses_test".into(),
            message_id: "msg_test".into(),
            call_id: "call_test".into(),
            agent: crate::agent::Agent::fallback(),
            cwd: std::env::temp_dir(),
            workspace_root: std::env::temp_dir(),
            bus: crate::bus::Bus::new(8),
            permissions: None,
        }
    }

    fn test_worker(memory_bytes: u64, process_count: u32) -> WorkerSpec {
        WorkerSpec::new(
            "fixture.worker",
            Value::Null,
            WorkspaceAccess::None,
            DefaultResourceLimits { memory_bytes, process_count, output_bytes: 1024 * 1024 },
            45_000,
            120_000,
        )
    }

    #[tokio::test]
    async fn worker_contract_cannot_fall_back_to_in_process_execution() {
        let executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let tool = fixture(true, Arc::clone(&executed), false);
        let error = InProcessToolExecutor
            .execute(tool, &context(), Value::Null, ToolExecutionCapabilities::default())
            .await
            .unwrap_err();
        assert!(error.to_string().contains("requires an isolated worker"));
        assert!(!executed.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[tokio::test]
    async fn tools_without_worker_contract_remain_compatible() {
        let executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let tool = fixture(false, Arc::clone(&executed), false);
        InProcessToolExecutor
            .execute(tool, &context(), Value::Null, ToolExecutionCapabilities::default())
            .await
            .unwrap();
        assert!(executed.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[tokio::test]
    async fn strong_system_policy_rejects_unisolated_in_process_tools() {
        let executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let tool = fixture(false, Arc::clone(&executed), false);
        let capabilities = ToolExecutionCapabilities {
            system_tool_ceiling: Arc::new(SystemToolCeiling {
                require_strong_sandbox: true,
                ..SystemToolCeiling::default()
            }),
            ..ToolExecutionCapabilities::default()
        };
        let error = InProcessToolExecutor
            .execute(tool, &context(), Value::Null, capabilities)
            .await
            .unwrap_err();

        assert!(error.to_string().contains("requires a verified OS sandbox"));
        assert!(!executed.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[tokio::test]
    async fn strong_system_policy_allows_declared_daemon_services() {
        let executed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let tool = fixture(false, Arc::clone(&executed), true);
        let capabilities = ToolExecutionCapabilities {
            system_tool_ceiling: Arc::new(SystemToolCeiling {
                require_strong_sandbox: true,
                ..SystemToolCeiling::default()
            }),
            ..ToolExecutionCapabilities::default()
        };
        InProcessToolExecutor.execute(tool, &context(), Value::Null, capabilities).await.unwrap();
        assert!(executed.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn interactive_execution_is_limited_to_tool_declared_destinations() {
        let capabilities = ToolExecutionCapabilities {
            network_access: NetworkAccess::Destinations(vec![NetworkDestination {
                host: "docs.example.test".into(),
                port: 443,
            }]),
            task_policy: None,
            sandbox_modes: BTreeMap::new(),
            system_tool_ceiling: Arc::new(SystemToolCeiling::default()),
            session_egress_allowlist: None,
            policy_generation: 0,
            allow_hardlink_writes: false,
            approved_hardlink_paths: Vec::new(),
            sensitive_read_paths: Vec::new(),
            approved_external_paths: Vec::new(),
        };
        let policy = capabilities.egress_policy("webfetch");
        assert_eq!(policy.egress.len(), 1);
        assert_eq!(policy.egress[0].tool, "webfetch");
        assert_eq!(policy.egress[0].host, "docs.example.test");
        assert_eq!(policy.egress[0].ports, [443]);
    }

    #[test]
    fn task_execution_keeps_the_complete_task_egress_snapshot() {
        let policy = Arc::new(ToolAccessPolicy {
            tools: Vec::new(),
            egress: vec![EgressGrant {
                tool: "custom.worker".into(),
                host: "assets.example.test".into(),
                ports: vec![443, 8443],
            }],
            allow_hardlink_writes: false,
            sandbox_modes: Default::default(),
        });
        let capabilities = ToolExecutionCapabilities {
            network_access: NetworkAccess::None,
            task_policy: Some(Arc::clone(&policy)),
            sandbox_modes: BTreeMap::new(),
            system_tool_ceiling: Arc::new(SystemToolCeiling::default()),
            session_egress_allowlist: Some(vec![NetworkDestination {
                host: "ignored.example".into(),
                port: 443,
            }]),
            policy_generation: 0,
            allow_hardlink_writes: false,
            approved_hardlink_paths: Vec::new(),
            sensitive_read_paths: Vec::new(),
            approved_external_paths: Vec::new(),
        };
        assert_eq!(capabilities.egress_policy("custom.worker"), *policy);
        assert!(
            capabilities
                .egress_policy("shell")
                .egress
                .iter()
                .all(|grant| grant.host != "ignored.example")
        );
    }

    #[test]
    fn interactive_broker_allowlist_applies_to_any_tool_id() {
        let capabilities = ToolExecutionCapabilities {
            network_access: NetworkAccess::Unrestricted,
            session_egress_allowlist: Some(vec![NetworkDestination {
                host: "build.example.test".into(),
                port: 443,
            }]),
            ..ToolExecutionCapabilities::default()
        };
        let policy = capabilities.egress_policy("custom_network_tool");
        assert_eq!(policy.egress.len(), 1);
        assert_eq!(policy.egress[0].host, "build.example.test");
        assert_eq!(policy.egress[0].ports, [443]);
        assert_eq!(policy.egress[0].tool, "custom_network_tool");
    }

    #[test]
    fn scheduled_worker_limits_override_compiled_defaults_per_tool() {
        let policy = Arc::new(ToolAccessPolicy {
            tools: vec![crate::permission::ToolResourceGrant {
                name: "custom.worker".into(),
                resources: vec!["https://docs.example.test/**".into()],
                commands: Vec::new(),
                memory_bytes: 2 * 1024 * 1024 * 1024,
                process_count: 96,
                allow_sensitive_reads: false,
            }],
            egress: Vec::new(),
            allow_hardlink_writes: false,
            sandbox_modes: Default::default(),
        });
        let capabilities = ToolExecutionCapabilities {
            network_access: NetworkAccess::None,
            task_policy: Some(policy),
            sandbox_modes: BTreeMap::new(),
            system_tool_ceiling: Arc::new(SystemToolCeiling::default()),
            session_egress_allowlist: None,
            policy_generation: 0,
            allow_hardlink_writes: false,
            approved_hardlink_paths: Vec::new(),
            sensitive_read_paths: Vec::new(),
            approved_external_paths: Vec::new(),
        };
        let worker = test_worker(1024 * 1024 * 1024, 64);

        let limits = capabilities.resource_limits("custom.worker", &worker);

        assert_eq!(limits.memory_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(limits.process_count, 96);
        assert_eq!(limits.output_bytes, 1024 * 1024);
    }

    #[test]
    fn interactive_worker_uses_compiled_process_tree_limits() {
        let capabilities = ToolExecutionCapabilities::default();
        let worker = test_worker(1024 * 1024 * 1024, 64);

        let limits = capabilities.resource_limits("custom.worker", &worker);

        assert_eq!(limits.memory_bytes, 1024 * 1024 * 1024);
        assert_eq!(limits.process_count, 64);
    }

    #[test]
    fn system_ceiling_intersects_resources_and_per_tool_egress() {
        let capabilities = ToolExecutionCapabilities {
            network_access: NetworkAccess::Destinations(vec![
                NetworkDestination { host: "docs.example.test".into(), port: 443 },
                NetworkDestination { host: "other.example.test".into(), port: 443 },
            ]),
            system_tool_ceiling: Arc::new(SystemToolCeiling {
                allowed_tools: Some(vec!["webfetch".into()]),
                egress: Some(vec![EgressGrant {
                    tool: "webfetch".into(),
                    host: "DOCS.EXAMPLE.TEST".into(),
                    ports: vec![443],
                }]),
                max_memory_bytes: Some(128 * 1024 * 1024),
                max_process_count: Some(2),
                require_strong_sandbox: true,
                sandbox_mode_max: None,
                network_scope_allow: None,
            }),
            ..ToolExecutionCapabilities::default()
        };
        let worker = test_worker(1024 * 1024 * 1024, 64);

        let limits = capabilities.resource_limits("custom.worker", &worker);
        let egress = capabilities.egress_policy("webfetch");

        assert_eq!(limits.memory_bytes, 128 * 1024 * 1024);
        assert_eq!(limits.process_count, 2);
        assert_eq!(egress.egress.len(), 1);
        assert_eq!(egress.egress[0].host, "docs.example.test");
    }

    #[test]
    fn worker_request_contains_only_admitted_destinations_and_compiled_caps() {
        let tool = fixture(true, Arc::new(std::sync::atomic::AtomicBool::new(false)), false);
        let capabilities = ToolExecutionCapabilities {
            network_access: NetworkAccess::Destinations(vec![NetworkDestination {
                host: "docs.example.test".into(),
                port: 443,
            }]),
            task_policy: None,
            sandbox_modes: BTreeMap::new(),
            system_tool_ceiling: Arc::new(SystemToolCeiling::default()),
            session_egress_allowlist: None,
            policy_generation: 3,
            allow_hardlink_writes: false,
            approved_hardlink_paths: vec![HardlinkWriteApproval {
                path: std::path::PathBuf::from("/workspace/private.txt"),
                identity: crate::tool::worker::HardlinkFileIdentity {
                    device: 1,
                    inode: 2,
                    link_count: 2,
                },
            }],
            sensitive_read_paths: Vec::new(),
            approved_external_paths: Vec::new(),
        };

        let request = capabilities
            .worker_request(
                &tool,
                json!({"url": "https://docs.example.test/", "timeout": 90_000}),
                WorkerCallIdentity {
                    execution_id: "exec_01".into(),
                    fence_generation: 8,
                    session_id: "ses_01".into(),
                    policy_generation: 3,
                    call_id: "call_01".into(),
                },
            )
            .expect("worker request validates");

        assert_eq!(request.execution_id, "exec_01");
        assert_eq!(request.fence_generation, 8);
        assert_eq!(request.session_id, "ses_01");
        assert_eq!(request.call_id, "call_01");
        assert_eq!(request.policy_generation, 3);
        assert_eq!(request.capabilities.workspace, super::super::worker::WorkspaceAccess::None);
        assert_eq!(
            request.capabilities.egress,
            [NetworkDestination { host: "docs.example.test".into(), port: 443 }]
        );
        assert_eq!(request.capabilities.timeout_ms, 90_000);
        assert_eq!(request.capabilities.memory_bytes, 256 * 1024 * 1024);
        let serialized = serde_json::to_value(&request).expect("worker request serializes");
        assert!(!serialized.to_string().contains("private.txt"));
    }

    #[test]
    fn worker_request_captures_acknowledged_capability_mode_and_checks_ceiling() {
        use crate::permission::{SandboxMode, SandboxSelection};

        let tool = fixture(true, Arc::new(std::sync::atomic::AtomicBool::new(false)), false);
        let mut access = ToolAccessPolicy::default();
        access.sandbox_modes.insert(
            "fixture.fetch".into(),
            SandboxSelection {
                mode: SandboxMode::Minimal,
                acknowledged: true,
                ..Default::default()
            },
        );
        let capabilities = ToolExecutionCapabilities {
            task_policy: Some(Arc::new(access)),
            sandbox_modes: BTreeMap::new(),
            system_tool_ceiling: Arc::new(SystemToolCeiling {
                sandbox_mode_max: Some(BTreeMap::from([(
                    "fixture.fetch".into(),
                    SandboxMode::Minimal,
                )])),
                ..SystemToolCeiling::default()
            }),
            ..ToolExecutionCapabilities::default()
        };
        let request = capabilities
            .worker_request(
                &tool,
                serde_json::Value::Null,
                WorkerCallIdentity {
                    execution_id: "exec_mode".into(),
                    fence_generation: 1,
                    session_id: "ses_mode".into(),
                    policy_generation: 2,
                    call_id: "call_mode".into(),
                },
            )
            .expect("acknowledged task mode is admitted");
        assert_eq!(request.capabilities.sandbox_mode, SandboxMode::Minimal);

        let interactive = ToolExecutionCapabilities {
            sandbox_modes: BTreeMap::from([(
                "fixture.fetch".into(),
                SandboxSelection {
                    mode: SandboxMode::Minimal,
                    acknowledged: true,
                    ..Default::default()
                },
            )]),
            ..ToolExecutionCapabilities::default()
        }
        .worker_request(
            &tool,
            serde_json::Value::Null,
            WorkerCallIdentity {
                execution_id: "exec_interactive_mode".into(),
                fence_generation: 1,
                session_id: "ses_mode".into(),
                policy_generation: 3,
                call_id: "call_interactive_mode".into(),
            },
        )
        .expect("interactive turn snapshot is admitted");
        assert_eq!(interactive.capabilities.sandbox_mode, SandboxMode::Minimal);

        let denied = ToolExecutionCapabilities {
            task_policy: Some(Arc::new(ToolAccessPolicy {
                sandbox_modes: BTreeMap::from([(
                    "fixture.fetch".into(),
                    SandboxSelection {
                        mode: SandboxMode::Off,
                        acknowledged: true,
                        ..Default::default()
                    },
                )]),
                ..ToolAccessPolicy::default()
            })),
            sandbox_modes: BTreeMap::new(),
            system_tool_ceiling: Arc::new(SystemToolCeiling {
                sandbox_mode_max: Some(BTreeMap::from([(
                    "fixture.fetch".into(),
                    SandboxMode::Minimal,
                )])),
                ..SystemToolCeiling::default()
            }),
            ..ToolExecutionCapabilities::default()
        };
        assert!(
            denied
                .worker_request(
                    &tool,
                    serde_json::Value::Null,
                    WorkerCallIdentity {
                        execution_id: "exec_denied".into(),
                        fence_generation: 1,
                        session_id: "ses_mode".into(),
                        policy_generation: 2,
                        call_id: "call_denied".into(),
                    },
                )
                .is_err()
        );
    }

    #[test]
    fn worker_request_captures_network_scope_and_requires_unrestricted_acknowledgement() {
        use crate::permission::{NetworkScope, SandboxSelection};

        let tool = fixture(true, Arc::new(std::sync::atomic::AtomicBool::new(false)), false);
        let mut modes = BTreeMap::new();
        modes.insert(
            "fixture.fetch".into(),
            SandboxSelection {
                network_scope: Some(NetworkScope::PrivateOnly),
                ..Default::default()
            },
        );
        let capabilities = ToolExecutionCapabilities {
            sandbox_modes: modes,
            session_egress_allowlist: Some(vec![NetworkDestination {
                host: "example.test".into(),
                port: 443,
            }]),
            system_tool_ceiling: Arc::new(SystemToolCeiling {
                network_scope_allow: Some(BTreeMap::from([(
                    "fixture.fetch".into(),
                    vec![NetworkScope::PrivateOnly, NetworkScope::Unrestricted],
                )])),
                ..Default::default()
            }),
            ..Default::default()
        };
        let request = capabilities
            .worker_request(
                &tool,
                serde_json::Value::Null,
                WorkerCallIdentity {
                    execution_id: "exec_private".into(),
                    fence_generation: 1,
                    session_id: "ses_network".into(),
                    policy_generation: 1,
                    call_id: "call_private".into(),
                },
            )
            .expect("private-only scope is permitted");
        assert_eq!(request.capabilities.network_scope, Some(NetworkScope::PrivateOnly));
        assert_eq!(request.input, json!({"adapted": null}));
        assert!(request.capabilities.egress.is_empty());

        let mut unrestricted_modes = BTreeMap::new();
        unrestricted_modes.insert(
            "fixture.fetch".into(),
            SandboxSelection {
                network_scope: Some(NetworkScope::Unrestricted),
                ..Default::default()
            },
        );
        let unrestricted = ToolExecutionCapabilities {
            sandbox_modes: unrestricted_modes.clone(),
            system_tool_ceiling: Arc::clone(&capabilities.system_tool_ceiling),
            ..Default::default()
        };
        assert!(
            unrestricted
                .worker_request(
                    &tool,
                    serde_json::Value::Null,
                    WorkerCallIdentity {
                        execution_id: "exec_unacknowledged".into(),
                        fence_generation: 1,
                        session_id: "ses_network".into(),
                        policy_generation: 1,
                        call_id: "call_unacknowledged".into(),
                    },
                )
                .is_err()
        );

        unrestricted_modes.insert(
            "fixture.fetch".into(),
            SandboxSelection {
                network_scope: Some(NetworkScope::Unrestricted),
                network_scope_acknowledged: true,
                ..Default::default()
            },
        );
        let unrestricted = ToolExecutionCapabilities {
            sandbox_modes: unrestricted_modes,
            system_tool_ceiling: Arc::clone(&capabilities.system_tool_ceiling),
            ..Default::default()
        };
        let request = unrestricted
            .worker_request(
                &tool,
                serde_json::Value::Null,
                WorkerCallIdentity {
                    execution_id: "exec_unrestricted".into(),
                    fence_generation: 1,
                    session_id: "ses_network".into(),
                    policy_generation: 1,
                    call_id: "call_unrestricted".into(),
                },
            )
            .expect("acknowledged unrestricted scope is permitted");
        assert_eq!(request.capabilities.network_scope, Some(NetworkScope::Unrestricted));

        let denied_by_ceiling = ToolExecutionCapabilities {
            sandbox_modes: BTreeMap::from([(
                "fixture.fetch".into(),
                SandboxSelection {
                    network_scope: Some(NetworkScope::DirectPublic),
                    ..Default::default()
                },
            )]),
            system_tool_ceiling: Arc::new(SystemToolCeiling {
                network_scope_allow: Some(BTreeMap::from([(
                    "fixture.fetch".into(),
                    vec![NetworkScope::BrokeredDestinations],
                )])),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            denied_by_ceiling
                .worker_request(
                    &tool,
                    serde_json::Value::Null,
                    WorkerCallIdentity {
                        execution_id: "exec_denied_scope".into(),
                        fence_generation: 1,
                        session_id: "ses_network".into(),
                        policy_generation: 1,
                        call_id: "call_denied_scope".into(),
                    },
                )
                .is_err()
        );
    }
}
