//! Host-neutral sandbox launch contracts and backend verification.
//!
//! Neurust defines the controls a worker requires and checks a backend's
//! attestation. A host supplies the operating-system launcher and must report
//! only controls it established and verified for the execution.
//!
//! Hosts own worker ID registries, executable selection, and dispatch by
//! implementing [`SandboxBackend`] and [`SandboxedWorker`].
//!
//! They build [`SandboxLaunchSpec`] from trusted settings; [`SandboxWorkerLease`]
//! verifies launch attestations and fences typed calls with Neurust's generic
//! protocol and verification primitives.

use crate::tool::NetworkDestination;
use crate::tool::worker::{
    CapabilityManifest, McpServerSpec, McpWorkerRequest, McpWorkerResponse, WorkerRequest,
    WorkerResponse, WorkerSpec, WorkspaceAccess,
};
use futures_util::future::BoxFuture;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// Schema for the post-launch controls snapshot carried on tool output.
///
/// This is deliberately separate from [`crate::permission::PERMISSION_REQUEST_METADATA_SCHEMA`].
/// Permission metadata describes the boundary requested before a call starts;
/// this snapshot describes controls the backend established and verified after
/// launch.
pub const VERIFIED_CONTROLS_METADATA_SCHEMA: &str = "neurust.verified-controls.v1";

/// Independently verifiable properties a sandbox backend can enforce.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxControl {
    /// The worker cannot access paths outside its declared workspace roots.
    WorkspaceBoundary,
    /// Common secret paths are hidden unless the request grants an exact read.
    SecretMasking,
    /// The worker and its descendants cannot open direct network connections.
    NoDirectNetwork,
    /// Network connections can be opened only through the host's egress broker.
    BrokeredEgress,
    /// Direct connections are restricted to globally routable addresses.
    DirectPublicNetwork,
    /// Direct connections are restricted to private, loopback, and link-local addresses.
    PrivateNetwork,
    /// Direct connections have no destination-class restriction.
    UnrestrictedNetwork,
    /// Memory use is capped for the complete worker process tree.
    MemoryLimit,
    /// Process creation is capped for the complete worker process tree.
    ProcessLimit,
    /// The worker is stopped after its admitted wall-clock deadline.
    Timeout,
    /// The host can stop and reap every descendant before releasing the call.
    ProcessTreeTermination,
    /// Worker output is limited before it is retained by the host.
    OutputLimit,
    /// Hard-linked writes are rejected unless the request explicitly approves them.
    HardlinkWriteGuard,
}

/// Requested effective rights and limits for one sandboxed worker.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxRequirements {
    pub controls: BTreeSet<SandboxControl>,
    /// Controls this host profile explicitly permits the backend to report as
    /// unavailable. The attestation must name exactly the controls it cannot
    /// enforce; network exceptions cannot carry brokered egress.
    #[serde(default)]
    pub allowed_unavailable_controls: BTreeSet<SandboxControl>,
    pub workspace: WorkspaceAccess,
    pub workspace_origin: Option<PathBuf>,
    pub external_workspace_roots: Vec<crate::tool::worker::ExternalWorkspaceRoot>,
    pub sensitive_read_paths: Vec<PathBuf>,
    pub allow_hardlink_writes: bool,
    pub memory_bytes: u64,
    pub process_count: u32,
    pub timeout_ms: u64,
    pub output_bytes: u32,
}

/// Backend-established facts for one execution. A backend must construct this
/// only after setting up and checking the OS controls, never from request data.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxAttestation {
    pub backend_id: String,
    pub controls: BTreeSet<SandboxControl>,
    /// Controls this backend cannot enforce for this worker. The verifier only
    /// permits `ProcessLimit` when the launch policy explicitly allows it.
    #[serde(default)]
    pub unavailable_controls: BTreeSet<SandboxControl>,
    pub workspace: WorkspaceAccess,
    pub workspace_origin: Option<PathBuf>,
    pub external_workspace_roots: Vec<crate::tool::worker::ExternalWorkspaceRoot>,
    pub sensitive_read_paths: Vec<PathBuf>,
    pub allow_hardlink_writes: bool,
    pub memory_bytes: u64,
    /// Effective per-worker process limit, or `None` when that control is
    /// explicitly reported unavailable.
    pub process_count: Option<u32>,
    pub timeout_ms: u64,
    pub output_bytes: u32,
}

/// Per-call network and execution fence established inside a worker lease.
///
/// The backend creates this after replacing the previous call grant and before
/// writing the request to the worker. It binds the grant to one durable call
/// identity so a delayed worker cannot reuse a later call's authority.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxCallAttestation {
    pub backend_id: String,
    pub session_id: String,
    pub execution_id: String,
    pub fence_generation: u64,
    pub call_id: String,
    pub tool: String,
    pub controls: BTreeSet<SandboxControl>,
    pub egress: Vec<NetworkDestination>,
    pub timeout_ms: u64,
    pub output_bytes: u32,
}

/// Call-scoped controls checked independently from the persistent lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxCallRequirements {
    pub session_id: String,
    pub execution_id: String,
    pub fence_generation: u64,
    pub call_id: String,
    pub tool: String,
    pub controls: BTreeSet<SandboxControl>,
    /// Controls inherited from the worker lease that this backend cannot
    /// enforce for an otherwise offline call.
    pub allowed_unavailable_controls: BTreeSet<SandboxControl>,
    pub egress: Vec<NetworkDestination>,
    pub timeout_ms: u64,
    pub output_bytes: u32,
}

/// Host-selected executable and launch settings for a compiled Neurust worker
/// lease. A lease may serve one call or persist across calls for a session.
///
/// The host must construct this value from its worker registry and validated
/// configuration. Model input must never select the executable, arguments,
/// environment, or working directory.
#[derive(Clone, Debug)]
pub struct SandboxLaunchSpec {
    pub kind: SandboxWorkerKind,
    /// Maximum capabilities available during this lease. Each individual call
    /// still requires its own grant and call attestation.
    pub capabilities: CapabilityManifest,
    pub executable: PathBuf,
    pub arguments: Vec<String>,
    pub environment: Vec<(String, String)>,
    /// Additional host-pinned executable files visible to the worker, such as
    /// a tool-specific formatter or shell program. The backend must validate
    /// and mount only these exact files.
    pub executable_paths: Vec<PathBuf>,
    pub working_directory: Option<PathBuf>,
    /// Host-approved sandbox controls the selected backend must report as
    /// unavailable, even though the worker may still run with other limits.
    pub allowed_unavailable_controls: BTreeSet<SandboxControl>,
}

/// Protocol and durable identity selected by the host when creating a lease.
///
/// Each variant has a matching typed call method. A lease cannot switch
/// protocols or change its selected worker/server configuration mid-run.
#[derive(Clone, Debug, PartialEq)]
pub enum SandboxWorkerKind {
    Tool { session_id: String, worker: WorkerSpec },
    McpServer { server: McpServerSpec },
}

/// Immutable upper bound captured when a sandboxed worker lease is launched.
/// Every request sent through that lease must be checked against this value,
/// even if the worker accepts dynamically changing per-call grants.
#[derive(Clone, Debug, PartialEq)]
pub struct SandboxLeaseRequirements {
    pub kind: SandboxWorkerKind,
    pub capabilities: CapabilityManifest,
    pub allowed_unavailable_controls: BTreeSet<SandboxControl>,
}

impl From<&SandboxLaunchSpec> for SandboxLeaseRequirements {
    fn from(spec: &SandboxLaunchSpec) -> Self {
        Self {
            kind: spec.kind.clone(),
            capabilities: spec.capabilities.clone(),
            allowed_unavailable_controls: spec.allowed_unavailable_controls.clone(),
        }
    }
}

impl SandboxLeaseRequirements {
    fn verify_launch(&self) -> Result<(), String> {
        let required = SandboxRequirements::for_capabilities(&self.capabilities);
        if !self.allowed_unavailable_controls.is_subset(&required.controls) {
            return Err("sandbox lease allows unavailable controls it does not require".to_owned());
        }
        if self.capabilities.sandbox_mode == crate::permission::SandboxMode::Off
            && self.allowed_unavailable_controls != required.allowed_unavailable_controls
        {
            return Err("off-mode lease must disclose every unavailable sandbox control".into());
        }
        if self.allowed_unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
            && required.controls.contains(&SandboxControl::BrokeredEgress)
        {
            return Err(
                "sandbox lease cannot allow direct networking and brokered egress together"
                    .to_owned(),
            );
        }
        for control in [SandboxControl::DirectPublicNetwork, SandboxControl::PrivateNetwork] {
            if self.allowed_unavailable_controls.contains(&control)
                && self.capabilities.sandbox_mode != crate::permission::SandboxMode::Minimal
            {
                return Err(
                    "unavailable direct-network filtering requires minimal sandbox mode".to_owned()
                );
            }
        }
        if self
            .capabilities
            .network_scope
            .is_some_and(|scope| scope != crate::permission::NetworkScope::BrokeredDestinations)
            && !self.capabilities.egress.is_empty()
        {
            return Err("direct network scopes cannot also carry brokered egress grants".into());
        }
        match &self.kind {
            SandboxWorkerKind::Tool { session_id, worker }
                if !session_id.is_empty() && !worker.id.is_empty() =>
            {
                Ok(())
            }
            SandboxWorkerKind::Tool { .. } => {
                Err("sandbox worker lease identity is empty".to_owned())
            }
            SandboxWorkerKind::McpServer { server }
                if !server.server_id.is_empty()
                    && server.workspace == self.capabilities.workspace
                    && server.memory_bytes <= self.capabilities.memory_bytes
                    && server.process_count <= self.capabilities.process_count
                    && server.timeout_ms <= self.capabilities.timeout_ms =>
            {
                crate::tool::worker::validate_mcp_server_spec(server)
            }
            SandboxWorkerKind::McpServer { .. } => {
                Err("MCP server identity or limits do not match the worker lease".to_owned())
            }
        }
    }

    /// Reject a call that changes the lease identity or requests wider rights.
    pub fn verify_call(&self, request: &WorkerRequest) -> Result<(), String> {
        match &self.kind {
            SandboxWorkerKind::Tool { session_id, worker }
                if request.session_id == *session_id && request.tool == *worker => {}
            SandboxWorkerKind::Tool { .. } => {
                return Err("sandbox call does not match the worker lease identity".to_owned());
            }
            SandboxWorkerKind::McpServer { .. } => {
                return Err("sandbox lease requires a typed MCP call".to_owned());
            }
        }
        let maximum = &self.capabilities;
        let requested = &request.capabilities;
        if !workspace_covers(maximum.workspace, requested.workspace)
            || requested.network_scope != maximum.network_scope
            || requested.memory_bytes > maximum.memory_bytes
            || requested.process_count > maximum.process_count
            || requested.timeout_ms > maximum.timeout_ms
            || requested.output_bytes > maximum.output_bytes
            || requested.allow_hardlink_writes && !maximum.allow_hardlink_writes
            || requested
                .sensitive_read_paths
                .iter()
                .any(|path| !maximum.sensitive_read_paths.contains(path))
            || requested
                .external_workspace_roots
                .iter()
                .any(|root| !maximum.external_workspace_roots.contains(root))
            || requested.workspace_origin != maximum.workspace_origin
        {
            return Err("sandbox call exceeds the worker lease capabilities".to_owned());
        }
        if self.allowed_unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
            && !requested.egress.is_empty()
        {
            return Err(
                "worker leases without direct-network blocking cannot receive egress grants"
                    .to_owned(),
            );
        }
        if requested
            .network_scope
            .is_some_and(|scope| scope != crate::permission::NetworkScope::BrokeredDestinations)
            && !requested.egress.is_empty()
        {
            return Err("direct network scopes cannot receive brokered egress grants".into());
        }
        // Egress is an independently fenced per-call capability. Persistent
        // workers may receive different destinations on later calls; the
        // call attestation and host broker verify each active grant.
        Ok(())
    }

    /// Reject an MCP request that changes the persistent server identity or
    /// exceeds the workspace and resource ceilings captured by the lease.
    pub fn verify_mcp_call(&self, request: &McpWorkerRequest) -> Result<(), String> {
        let SandboxWorkerKind::McpServer { server } = &self.kind else {
            return Err("sandbox lease requires a typed tool call".to_owned());
        };
        if &request.server != server {
            return Err("MCP call does not match the server lease identity".to_owned());
        }
        if server.workspace != self.capabilities.workspace
            || server.memory_bytes > self.capabilities.memory_bytes
            || server.process_count > self.capabilities.process_count
            || server.timeout_ms > self.capabilities.timeout_ms
            || request.call.timeout_ms > server.timeout_ms
            || request.call.output_bytes > self.capabilities.output_bytes
        {
            return Err("MCP server exceeds the worker lease capabilities".to_owned());
        }
        if self.allowed_unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
            && !request.call.egress.is_empty()
        {
            return Err(
                "worker leases without direct-network blocking cannot receive MCP egress grants"
                    .to_owned(),
            );
        }
        if self
            .capabilities
            .network_scope
            .is_some_and(|scope| scope != crate::permission::NetworkScope::BrokeredDestinations)
            && !request.call.egress.is_empty()
        {
            return Err("direct network scopes cannot receive MCP egress grants".into());
        }
        Ok(())
    }
}

fn workspace_covers(maximum: WorkspaceAccess, requested: WorkspaceAccess) -> bool {
    match maximum {
        WorkspaceAccess::None => requested == WorkspaceAccess::None,
        WorkspaceAccess::ReadOnly => {
            matches!(requested, WorkspaceAccess::None | WorkspaceAccess::ReadOnly)
        }
        WorkspaceAccess::TargetWrite => matches!(
            requested,
            WorkspaceAccess::None | WorkspaceAccess::ReadOnly | WorkspaceAccess::TargetWrite
        ),
        WorkspaceAccess::ReadWrite => true,
    }
}

/// A worker process whose lifetime sandbox has been verified before dispatch.
///
/// Implementations may serve repeated calls. Before sending a call, they must
/// establish grants from `SandboxCallRequirements`, produce a call
/// attestation, invoke the supplied verifier, and send no request bytes unless
/// verification succeeds. The request carries the tool operation; it does not
/// establish authorization by itself.
/// The call's grants must be revoked before this method returns, including on
/// protocol errors and cancellation.
pub trait SandboxedWorker: Send + Sync {
    /// Facts established for this worker lease before its first request.
    fn attestation(&self) -> &SandboxAttestation;

    /// Exchange one call using the bounded worker protocol after the backend
    /// has activated and verified that call's grant.
    fn execute<'a>(
        &'a mut self,
        request: &'a WorkerRequest,
        requirements: &'a SandboxCallRequirements,
        verify_call: &'a (dyn Fn(&SandboxCallAttestation) -> Result<(), String> + Send + Sync),
    ) -> BoxFuture<'a, Result<WorkerResponse, String>>;

    /// Exchange one typed MCP request under its admitted call scope.
    /// Implementations that do not host MCP workers fail closed by default.
    fn execute_mcp<'a>(
        &'a mut self,
        _request: &'a McpWorkerRequest,
        _requirements: &'a SandboxCallRequirements,
        _verify_call: &'a (dyn Fn(&SandboxCallAttestation) -> Result<(), String> + Send + Sync),
    ) -> BoxFuture<'a, Result<McpWorkerResponse, String>> {
        Box::pin(async { Err("sandbox backend does not support MCP worker calls".to_owned()) })
    }

    /// Immediately revoke this worker's authority and signal its complete
    /// process tree to stop. This method must not wait; the lease calls it
    /// when dropped, including when its caller is cancelled. It must be safe
    /// to call more than once. Use [`Self::stop`] when asynchronous reaping
    /// and cleanup can be awaited.
    fn abort(&mut self) -> Result<(), String>;

    /// Stop and reap this worker lease and all descendants it owns.
    fn stop<'a>(&'a mut self) -> BoxFuture<'a, Result<(), String>>;
}

/// SDK-verified handle returned to callers after a backend launches a worker.
///
/// Construction verifies the lease attestation. Each call is checked against
/// the launch-time identity and capability ceiling before control reaches the
/// backend, then its call attestation is checked before the caller verifier.
pub struct SandboxWorkerLease {
    requirements: SandboxLeaseRequirements,
    attestation: SandboxAttestation,
    worker: Box<dyn SandboxedWorker>,
    closed: bool,
}

struct AbortOnDrop<'a> {
    worker: &'a mut dyn SandboxedWorker,
    armed: bool,
}

impl AbortOnDrop<'_> {
    fn abort(&mut self) -> Result<(), String> {
        if !self.armed {
            return Ok(());
        }
        self.armed = false;
        self.worker.abort()
    }
}

impl Drop for AbortOnDrop<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.abort() {
            tracing::error!(target: "neurust::sandbox", %error, "sandbox worker abort failed after stop was cancelled or failed");
        }
    }
}

impl SandboxWorkerLease {
    /// Verify a backend's launched worker before exposing it to the host.
    pub async fn establish(
        spec: &SandboxLaunchSpec,
        backend_id: &str,
        worker: Box<dyn SandboxedWorker>,
    ) -> Result<Self, String> {
        let attestation = worker.attestation().clone();
        if let Err(error) = SandboxLeaseRequirements::from(spec).verify_launch() {
            return Err(reject_worker(worker, error).await);
        }
        if attestation.backend_id != backend_id {
            return Err(reject_worker(
                worker,
                "sandbox worker attests a different backend".to_owned(),
            )
            .await);
        }
        let mut requirements = SandboxRequirements::from(&spec.capabilities);
        requirements.allowed_unavailable_controls = spec.allowed_unavailable_controls.clone();
        if let Err(error) = requirements.verify(&attestation) {
            return Err(reject_worker(worker, error).await);
        }
        Ok(Self {
            requirements: SandboxLeaseRequirements::from(spec),
            attestation,
            worker,
            closed: false,
        })
    }

    /// Lifetime controls established by the verified backend.
    #[must_use]
    pub fn attestation(&self) -> &SandboxAttestation {
        &self.attestation
    }

    /// Execute only after lease capabilities and host-admitted call grants pass verification.
    pub fn execute<'a>(
        &'a mut self,
        request: &'a WorkerRequest,
        call_requirements: &'a SandboxCallRequirements,
        verify_call: &'a (dyn Fn(&SandboxCallAttestation) -> Result<(), String> + Send + Sync),
    ) -> BoxFuture<'a, Result<WorkerResponse, String>> {
        Box::pin(async move {
            if self.closed {
                return Err("sandbox worker lease has been stopped".to_owned());
            }
            crate::tool::worker::serialize_request(request)?;
            self.requirements.verify_call(request)?;
            let mut call_requirements = call_requirements.clone();
            for control in &self.attestation.unavailable_controls {
                if call_requirements.controls.contains(control) {
                    call_requirements.allowed_unavailable_controls.insert(*control);
                }
            }
            call_requirements.verify_request(request)?;
            let verify = |attestation: &SandboxCallAttestation| {
                call_requirements.verify_backend_call(&self.attestation.backend_id, attestation)?;
                verify_call(attestation)
            };
            let response = self.worker.execute(request, &call_requirements, &verify).await?;
            crate::tool::worker::validate_reply_with_limit(
                request,
                &response,
                call_requirements.output_bytes,
            )?;
            Ok(response)
        })
    }

    /// Execute a typed MCP request only after lease identity, per-call scope,
    /// and backend attestation have all been verified.
    pub fn execute_mcp<'a>(
        &'a mut self,
        request: &'a McpWorkerRequest,
        call_requirements: &'a SandboxCallRequirements,
        verify_call: &'a (dyn Fn(&SandboxCallAttestation) -> Result<(), String> + Send + Sync),
    ) -> BoxFuture<'a, Result<McpWorkerResponse, String>> {
        Box::pin(async move {
            if self.closed {
                return Err("sandbox worker lease has been stopped".to_owned());
            }
            crate::tool::worker::serialize_mcp_request(request)?;
            self.requirements.verify_mcp_call(request)?;
            let mut call_requirements = call_requirements.clone();
            for control in &self.attestation.unavailable_controls {
                if call_requirements.controls.contains(control) {
                    call_requirements.allowed_unavailable_controls.insert(*control);
                }
            }
            call_requirements.verify_mcp_request(request)?;
            let verify = |attestation: &SandboxCallAttestation| {
                call_requirements.verify_backend_call(&self.attestation.backend_id, attestation)?;
                verify_call(attestation)
            };
            let response = self.worker.execute_mcp(request, &call_requirements, &verify).await?;
            crate::tool::worker::validate_mcp_reply_with_limit(
                request,
                &response,
                call_requirements.output_bytes,
            )?;
            Ok(response)
        })
    }

    /// Close the lease, then stop and reap the backend worker.
    ///
    /// The lease rejects further calls as soon as this method is invoked,
    /// including when backend cleanup fails or its future is cancelled. A
    /// cancelled or failed stop invokes the backend's immediate abort hook.
    pub fn stop<'a>(&'a mut self) -> BoxFuture<'a, Result<(), String>> {
        self.closed = true;
        Box::pin(async move {
            let mut guard = AbortOnDrop { worker: self.worker.as_mut(), armed: true };
            match guard.worker.stop().await {
                Ok(()) => {
                    guard.armed = false;
                    Ok(())
                }
                Err(error) => match guard.abort() {
                    Ok(()) => Err(error),
                    Err(abort_error) => Err(format!(
                        "{error}; sandbox worker abort failed after stop error: {abort_error}"
                    )),
                },
            }
        })
    }
}

impl Drop for SandboxWorkerLease {
    fn drop(&mut self) {
        if let Err(error) = self.worker.abort() {
            tracing::error!(target: "neurust::sandbox", %error, "sandbox worker abort failed during lease drop");
        }
    }
}

async fn reject_worker(mut worker: Box<dyn SandboxedWorker>, error: String) -> String {
    let cleanup = worker.stop().await;
    let abort = worker.abort();
    match (cleanup, abort) {
        (Ok(()), Ok(())) => error,
        (Err(cleanup), Ok(())) => {
            format!("{error}; rejected worker cleanup failed: {cleanup}")
        }
        (Ok(()), Err(abort)) => format!("{error}; rejected worker abort failed: {abort}"),
        (Err(cleanup), Err(abort)) => {
            format!("{error}; rejected worker cleanup failed: {cleanup}; abort failed: {abort}")
        }
    }
}

/// Platform backend that verifies controls and owns worker process lifecycle.
pub trait SandboxBackend: Send + Sync {
    /// Stable identifier reported in each launch attestation.
    fn backend_id(&self) -> &'static str;

    /// Verify that this host can enforce the controls required for a worker.
    fn verify_backend<'a>(
        &'a self,
        requirements: &'a SandboxRequirements,
    ) -> BoxFuture<'a, Result<(), String>>;

    /// Launch a verified worker lease. The SDK runs backend verification and
    /// validates the worker attestation before returning the lease to the host.
    fn launch<'a>(
        &'a self,
        spec: SandboxLaunchSpec,
    ) -> BoxFuture<'a, Result<SandboxWorkerLease, String>> {
        Box::pin(async move {
            SandboxLeaseRequirements::from(&spec).verify_launch()?;
            let mut requirements = SandboxRequirements::from(&spec.capabilities);
            requirements.allowed_unavailable_controls = spec.allowed_unavailable_controls.clone();
            self.verify_backend(&requirements).await?;
            let worker = self.start_worker(spec.clone()).await?;
            SandboxWorkerLease::establish(&spec, self.backend_id(), worker).await
        })
    }

    /// Start the platform worker and return its unverified process handle.
    /// Hosts provide dispatch and worker selection; the SDK owns launch
    /// verification and lease attestation.
    fn start_worker<'a>(
        &'a self,
        spec: SandboxLaunchSpec,
    ) -> BoxFuture<'a, Result<Box<dyn SandboxedWorker>, String>>;
}

impl SandboxRequirements {
    /// Derive the minimum controls from a validated worker request.
    #[must_use]
    pub fn for_worker(request: &WorkerRequest) -> Self {
        Self::from(&request.capabilities)
    }

    /// Derive the minimum controls from an admitted capability manifest.
    #[must_use]
    pub fn for_capabilities(capabilities: &CapabilityManifest) -> Self {
        let network_control = if capabilities.sandbox_mode == crate::permission::SandboxMode::Off {
            SandboxControl::UnrestrictedNetwork
        } else {
            match capabilities.network_scope {
                Some(crate::permission::NetworkScope::DirectPublic) => {
                    SandboxControl::DirectPublicNetwork
                }
                Some(crate::permission::NetworkScope::PrivateOnly) => {
                    SandboxControl::PrivateNetwork
                }
                Some(crate::permission::NetworkScope::Unrestricted) => {
                    SandboxControl::UnrestrictedNetwork
                }
                None | Some(crate::permission::NetworkScope::BrokeredDestinations) => {
                    SandboxControl::NoDirectNetwork
                }
            }
        };
        let mut controls = BTreeSet::from([
            SandboxControl::WorkspaceBoundary,
            network_control,
            SandboxControl::MemoryLimit,
            SandboxControl::ProcessLimit,
            SandboxControl::Timeout,
            SandboxControl::ProcessTreeTermination,
            SandboxControl::OutputLimit,
        ]);
        if capabilities.workspace != WorkspaceAccess::None {
            controls.insert(SandboxControl::SecretMasking);
        }
        if !capabilities.egress.is_empty()
            && capabilities.network_scope.unwrap_or_default()
                == crate::permission::NetworkScope::BrokeredDestinations
        {
            controls.insert(SandboxControl::BrokeredEgress);
        }
        if matches!(
            capabilities.workspace,
            WorkspaceAccess::ReadWrite | WorkspaceAccess::TargetWrite
        ) && !capabilities.allow_hardlink_writes
        {
            controls.insert(SandboxControl::HardlinkWriteGuard);
        }
        let mut allowed_unavailable_controls = BTreeSet::new();
        if capabilities.sandbox_mode == crate::permission::SandboxMode::Off {
            allowed_unavailable_controls.insert(SandboxControl::WorkspaceBoundary);
            if capabilities.workspace != WorkspaceAccess::None {
                allowed_unavailable_controls.insert(SandboxControl::SecretMasking);
            }
            if !capabilities.egress.is_empty()
                && capabilities.network_scope.unwrap_or_default()
                    == crate::permission::NetworkScope::BrokeredDestinations
            {
                allowed_unavailable_controls.insert(SandboxControl::BrokeredEgress);
            }
            if matches!(
                capabilities.workspace,
                WorkspaceAccess::ReadWrite | WorkspaceAccess::TargetWrite
            ) && !capabilities.allow_hardlink_writes
            {
                allowed_unavailable_controls.insert(SandboxControl::HardlinkWriteGuard);
            }
        }
        Self {
            controls,
            allowed_unavailable_controls,
            workspace: capabilities.workspace,
            workspace_origin: capabilities.workspace_origin.clone(),
            external_workspace_roots: capabilities.external_workspace_roots.clone(),
            sensitive_read_paths: capabilities.sensitive_read_paths.clone(),
            allow_hardlink_writes: capabilities.allow_hardlink_writes,
            memory_bytes: capabilities.memory_bytes,
            process_count: capabilities.process_count,
            timeout_ms: capabilities.timeout_ms,
            output_bytes: capabilities.output_bytes,
        }
    }

    /// Check that the backend's attestation provides every required control
    /// and no wider workspace or resource grant than the request permits.
    pub fn verify(&self, attestation: &SandboxAttestation) -> Result<(), String> {
        if attestation.backend_id.is_empty()
            || attestation.backend_id.len() > 128
            || attestation.backend_id.chars().any(char::is_control)
        {
            return Err("sandbox backend identifier is invalid".to_owned());
        }
        let missing: BTreeSet<_> =
            self.controls.difference(&attestation.controls).copied().collect();
        let network_controls = BTreeSet::from([
            SandboxControl::NoDirectNetwork,
            SandboxControl::DirectPublicNetwork,
            SandboxControl::PrivateNetwork,
            SandboxControl::UnrestrictedNetwork,
        ]);
        let unapproved: BTreeSet<_> =
            missing.difference(&self.allowed_unavailable_controls).copied().collect();
        if !unapproved.is_empty() || attestation.unavailable_controls != missing {
            let missing: Vec<_> = unapproved.iter().map(|control| format!("{control:?}")).collect();
            return Err(format!(
                "sandbox backend is missing required controls: {}",
                missing.join(", ")
            ));
        }
        let expected_network =
            self.controls.intersection(&network_controls).copied().collect::<BTreeSet<_>>();
        let actual_network =
            attestation.controls.intersection(&network_controls).copied().collect::<BTreeSet<_>>();
        let permitted_network = expected_network
            .difference(&self.allowed_unavailable_controls)
            .copied()
            .collect::<BTreeSet<_>>();
        let direct_filter_unavailable = expected_network.len() == 1
            && expected_network.iter().any(|control| {
                matches!(
                    control,
                    SandboxControl::DirectPublicNetwork | SandboxControl::PrivateNetwork
                ) && self.allowed_unavailable_controls.contains(control)
            });
        let unrestricted_network = BTreeSet::from([SandboxControl::UnrestrictedNetwork]);
        let network_matches = if direct_filter_unavailable {
            actual_network == unrestricted_network
        } else {
            actual_network == permitted_network
        };
        if expected_network.len() != 1 || !network_matches {
            return Err(
                "sandbox network attestation does not match the selected network scope".to_owned()
            );
        }
        if attestation.unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
            && self.controls.contains(&SandboxControl::BrokeredEgress)
        {
            return Err(
                "sandbox cannot combine unavailable direct-network blocking with brokered egress"
                    .to_owned(),
            );
        }
        if attestation
            .unavailable_controls
            .iter()
            .any(|control| attestation.controls.contains(control))
            || (!attestation.unavailable_controls.is_empty()
                && !attestation.unavailable_controls.is_subset(&self.allowed_unavailable_controls))
        {
            return Err("sandbox backend reported an unapproved unavailable control".to_owned());
        }
        if self.workspace != attestation.workspace {
            return Err(
                "sandbox backend workspace rights do not match the admitted request".to_owned()
            );
        }
        if self.workspace_origin != attestation.workspace_origin
            || self.external_workspace_roots != attestation.external_workspace_roots
            || self.sensitive_read_paths != attestation.sensitive_read_paths
            || self.allow_hardlink_writes != attestation.allow_hardlink_writes
        {
            return Err("sandbox backend workspace capabilities do not match the admitted request"
                .to_owned());
        }
        if attestation.memory_bytes == 0
            || attestation.process_count == Some(0)
            || attestation.timeout_ms == 0
            || attestation.output_bytes == 0
        {
            return Err("sandbox backend reported an invalid zero resource limit".to_owned());
        }
        if attestation.process_count.is_none()
            != attestation.unavailable_controls.contains(&SandboxControl::ProcessLimit)
        {
            return Err("sandbox backend process limit status is inconsistent".to_owned());
        }
        if exceeds(attestation.memory_bytes, self.memory_bytes)
            || attestation.process_count.is_some_and(|actual| exceeds(actual, self.process_count))
            || exceeds(attestation.timeout_ms, self.timeout_ms)
            || exceeds(attestation.output_bytes, self.output_bytes)
        {
            return Err("sandbox backend resource limits exceed the admitted request".to_owned());
        }
        Ok(())
    }
}

impl SandboxCallRequirements {
    fn verify_backend_call(
        &self,
        backend_id: &str,
        attestation: &SandboxCallAttestation,
    ) -> Result<(), String> {
        if attestation.backend_id != backend_id {
            return Err("sandbox call attests a different backend than its lease".into());
        }
        let missing: BTreeSet<_> =
            self.controls.difference(&attestation.controls).copied().collect();
        if !missing.is_subset(&self.allowed_unavailable_controls) {
            return Err("sandbox call attestation is missing required controls".into());
        }
        if self.allowed_unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
            && (!self.egress.is_empty() || self.controls.contains(&SandboxControl::BrokeredEgress))
        {
            return Err(
                "sandbox call cannot combine unavailable network blocking with egress".into()
            );
        }
        verify_call_network_scope(self, attestation)?;
        self.verify(attestation)
    }

    /// Bind a host-admitted egress grant and request limits to one worker call.
    ///
    /// The egress list must come from host policy after permission admission;
    /// it must not be copied from model-controlled input.
    #[must_use]
    pub fn for_worker(request: &WorkerRequest, egress: Vec<NetworkDestination>) -> Self {
        let capabilities = &request.capabilities;
        let network = if capabilities.sandbox_mode == crate::permission::SandboxMode::Off {
            SandboxControl::UnrestrictedNetwork
        } else {
            network_control(capabilities.network_scope)
        };
        let mut controls =
            BTreeSet::from([network, SandboxControl::Timeout, SandboxControl::OutputLimit]);
        if !egress.is_empty() {
            controls.insert(SandboxControl::BrokeredEgress);
        }
        Self {
            session_id: request.session_id.clone(),
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            call_id: request.call_id.clone(),
            tool: request.tool.id.clone(),
            controls,
            allowed_unavailable_controls: BTreeSet::new(),
            egress,
            timeout_ms: capabilities.timeout_ms,
            output_bytes: capabilities.output_bytes,
        }
    }

    /// Bind a host-admitted egress grant and request limits to one MCP RPC.
    #[must_use]
    pub fn for_mcp(request: &McpWorkerRequest, egress: Vec<NetworkDestination>) -> Self {
        let call = &request.call;
        let mut controls = BTreeSet::from([
            SandboxControl::NoDirectNetwork,
            SandboxControl::Timeout,
            SandboxControl::OutputLimit,
        ]);
        if !egress.is_empty() {
            controls.insert(SandboxControl::BrokeredEgress);
        }
        Self {
            session_id: call.session_id.clone(),
            execution_id: call.execution_id.clone(),
            fence_generation: call.fence_generation,
            call_id: call.call_id.clone(),
            tool: call.tool.clone(),
            controls,
            allowed_unavailable_controls: BTreeSet::new(),
            egress,
            timeout_ms: call.timeout_ms,
            output_bytes: call.output_bytes,
        }
    }

    /// Ensure the host-admitted call grant matches the request identity and
    /// stays within its declared destinations and execution limits.
    pub fn verify_request(&self, request: &WorkerRequest) -> Result<(), String> {
        if self.session_id != request.session_id
            || self.execution_id != request.execution_id
            || self.fence_generation != request.fence_generation
            || self.call_id != request.call_id
            || self.tool != request.tool.id
        {
            return Err("sandbox call requirements do not match the active call".to_owned());
        }
        if !self.allowed_unavailable_controls.is_subset(&self.controls) {
            return Err("sandbox call allows an unavailable control it does not require".to_owned());
        }
        let expected_network =
            if request.capabilities.sandbox_mode == crate::permission::SandboxMode::Off {
                SandboxControl::UnrestrictedNetwork
            } else {
                network_control(request.capabilities.network_scope)
            };
        if (!self.controls.contains(&expected_network)
            && !self.allowed_unavailable_controls.contains(&expected_network))
            || !self.controls.contains(&SandboxControl::Timeout)
            || !self.controls.contains(&SandboxControl::OutputLimit)
            || (!self.egress.is_empty() && !self.controls.contains(&SandboxControl::BrokeredEgress))
        {
            return Err("sandbox call requirements omit required controls".to_owned());
        }
        if self.allowed_unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
            && (!self.egress.is_empty() || self.controls.contains(&SandboxControl::BrokeredEgress))
        {
            return Err(
                "sandbox call cannot combine unavailable network blocking with egress".to_owned()
            );
        }
        if self.egress.iter().any(|grant| !request.capabilities.egress.contains(grant)) {
            return Err("host-admitted egress exceeds the worker call capability".to_owned());
        }
        if self.timeout_ms == 0
            || self.output_bytes == 0
            || self.timeout_ms > request.capabilities.timeout_ms
            || self.output_bytes > request.capabilities.output_bytes
        {
            return Err("host-admitted call limits exceed the worker call capability".to_owned());
        }
        Ok(())
    }

    /// Ensure the admitted authority exactly matches the MCP request scope.
    pub fn verify_mcp_request(&self, request: &McpWorkerRequest) -> Result<(), String> {
        let call = &request.call;
        if self.session_id != call.session_id
            || self.execution_id != call.execution_id
            || self.fence_generation != call.fence_generation
            || self.call_id != call.call_id
            || self.tool != call.tool
        {
            return Err("sandbox MCP requirements do not match the active call".to_owned());
        }
        if !self.allowed_unavailable_controls.is_subset(&self.controls) {
            return Err(
                "sandbox MCP call allows an unavailable control it does not require".to_owned()
            );
        }
        if (!self.controls.contains(&SandboxControl::NoDirectNetwork)
            && !self.allowed_unavailable_controls.contains(&SandboxControl::NoDirectNetwork))
            || !self.controls.contains(&SandboxControl::Timeout)
            || !self.controls.contains(&SandboxControl::OutputLimit)
            || (!self.egress.is_empty() && !self.controls.contains(&SandboxControl::BrokeredEgress))
        {
            return Err("sandbox MCP requirements omit required controls".to_owned());
        }
        if self.allowed_unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
            && (!self.egress.is_empty() || self.controls.contains(&SandboxControl::BrokeredEgress))
        {
            return Err("sandbox MCP call cannot combine unavailable network blocking with egress"
                .to_owned());
        }
        if call.egress != self.egress {
            return Err("sandbox MCP request egress does not match the admitted grant".to_owned());
        }
        if self.timeout_ms == 0
            || self.output_bytes == 0
            || self.timeout_ms > call.timeout_ms
            || self.output_bytes > call.output_bytes
        {
            return Err("sandbox MCP call limits exceed the admitted request".to_owned());
        }
        Ok(())
    }

    /// Require an attestation for this exact call and reject wider grants.
    pub fn verify(&self, attestation: &SandboxCallAttestation) -> Result<(), String> {
        if attestation.backend_id.is_empty()
            || attestation.backend_id.len() > 128
            || attestation.backend_id.chars().any(char::is_control)
        {
            return Err("sandbox backend identifier is invalid".to_owned());
        }
        if attestation.execution_id != self.execution_id
            || attestation.session_id != self.session_id
            || attestation.fence_generation != self.fence_generation
            || attestation.call_id != self.call_id
            || attestation.tool != self.tool
        {
            return Err("sandbox call attestation does not match the active call fence".to_owned());
        }
        if !self.allowed_unavailable_controls.is_subset(&self.controls) {
            return Err("sandbox call allows an unavailable control it does not require".to_owned());
        }
        let missing: BTreeSet<_> =
            self.controls.difference(&attestation.controls).copied().collect();
        if !missing.is_subset(&self.allowed_unavailable_controls) {
            return Err("sandbox call attestation is missing required controls".to_owned());
        }
        if self.allowed_unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
            && (!self.egress.is_empty() || !attestation.egress.is_empty())
        {
            return Err(
                "sandbox call cannot combine unavailable network blocking with egress".to_owned()
            );
        }
        verify_call_network_scope(self, attestation)?;
        if attestation.egress.iter().any(|grant| !self.egress.contains(grant)) {
            return Err("sandbox call egress exceeds the admitted destinations".to_owned());
        }
        if attestation.timeout_ms == 0
            || attestation.output_bytes == 0
            || attestation.timeout_ms > self.timeout_ms
            || attestation.output_bytes > self.output_bytes
        {
            return Err("sandbox call limits exceed the admitted request".to_owned());
        }
        Ok(())
    }
}

fn verify_call_network_scope(
    requirements: &SandboxCallRequirements,
    attestation: &SandboxCallAttestation,
) -> Result<(), String> {
    let network_controls = BTreeSet::from([
        SandboxControl::NoDirectNetwork,
        SandboxControl::DirectPublicNetwork,
        SandboxControl::PrivateNetwork,
        SandboxControl::UnrestrictedNetwork,
    ]);
    let expected =
        requirements.controls.intersection(&network_controls).copied().collect::<BTreeSet<_>>();
    let actual =
        attestation.controls.intersection(&network_controls).copied().collect::<BTreeSet<_>>();
    let direct_filter_unavailable = expected.len() == 1
        && expected.iter().any(|control| {
            matches!(control, SandboxControl::DirectPublicNetwork | SandboxControl::PrivateNetwork)
                && requirements.allowed_unavailable_controls.contains(control)
        });
    let direct_scope = expected.iter().any(|control| {
        matches!(
            control,
            SandboxControl::DirectPublicNetwork
                | SandboxControl::PrivateNetwork
                | SandboxControl::UnrestrictedNetwork
        )
    });
    let broker_bypass_accepted =
        requirements.allowed_unavailable_controls.contains(&SandboxControl::BrokeredEgress);
    if direct_scope
        && !broker_bypass_accepted
        && (!requirements.egress.is_empty() || !attestation.egress.is_empty())
    {
        return Err("direct network scopes cannot carry brokered egress grants".into());
    }
    let valid = if direct_filter_unavailable {
        actual == BTreeSet::from([SandboxControl::UnrestrictedNetwork])
    } else {
        let permitted = expected
            .difference(&requirements.allowed_unavailable_controls)
            .copied()
            .collect::<BTreeSet<_>>();
        actual == permitted
    };
    if expected.len() != 1 || !valid {
        return Err("sandbox call network attestation does not match the selected scope".into());
    }
    Ok(())
}

fn network_control(scope: Option<crate::permission::NetworkScope>) -> SandboxControl {
    match scope {
        Some(crate::permission::NetworkScope::DirectPublic) => SandboxControl::DirectPublicNetwork,
        Some(crate::permission::NetworkScope::PrivateOnly) => SandboxControl::PrivateNetwork,
        Some(crate::permission::NetworkScope::Unrestricted) => SandboxControl::UnrestrictedNetwork,
        None | Some(crate::permission::NetworkScope::BrokeredDestinations) => {
            SandboxControl::NoDirectNetwork
        }
    }
}

fn exceeds<T: PartialOrd>(actual: T, maximum: T) -> bool {
    actual > maximum
}

impl From<&CapabilityManifest> for SandboxRequirements {
    fn from(capabilities: &CapabilityManifest) -> Self {
        Self::for_capabilities(capabilities)
    }
}

/// Construct an attestation after the backend has verified OS enforcement.
/// Kept as a small convenience for backends implementing the same controls.
impl SandboxAttestation {
    #[must_use]
    pub fn new(
        backend_id: impl Into<String>,
        controls: impl IntoIterator<Item = SandboxControl>,
        requirements: &SandboxRequirements,
        memory_bytes: u64,
        process_count: u32,
        timeout_ms: u64,
        output_bytes: u32,
    ) -> Self {
        Self {
            backend_id: backend_id.into(),
            controls: controls.into_iter().collect(),
            unavailable_controls: BTreeSet::new(),
            workspace: requirements.workspace,
            workspace_origin: requirements.workspace_origin.clone(),
            external_workspace_roots: requirements.external_workspace_roots.clone(),
            sensitive_read_paths: requirements.sensitive_read_paths.clone(),
            allow_hardlink_writes: requirements.allow_hardlink_writes,
            memory_bytes,
            process_count: Some(process_count),
            timeout_ms,
            output_bytes,
        }
    }

    /// Return the non-secret, versioned snapshot hosts can attach to tool
    /// output after a worker has launched successfully.
    ///
    /// Paths and external roots are intentionally omitted. The UI needs to
    /// distinguish the enforced controls and their resource ceilings, while
    /// exposing host paths from a backend attestation would create a second
    /// path disclosure channel in ordinary tool output.
    #[must_use]
    pub fn verified_controls_snapshot(&self) -> serde_json::Value {
        serde_json::json!({
            "schema": VERIFIED_CONTROLS_METADATA_SCHEMA,
            "status": if self.unavailable_controls.is_empty() { "verified" } else { "degraded" },
            "backend_id": self.backend_id,
            "controls": self.controls,
            "unavailable_controls": self.unavailable_controls,
            "workspace": self.workspace,
            "allow_hardlink_writes": self.allow_hardlink_writes,
            "memory_bytes": self.memory_bytes,
            "process_count": self.process_count,
            "timeout_ms": self.timeout_ms,
            "output_bytes": self.output_bytes,
        })
    }

    /// Mark the per-worker process-count ceiling unavailable while retaining
    /// every other control in the attestation.
    #[must_use]
    pub fn without_process_limit(mut self) -> Self {
        self.controls.remove(&SandboxControl::ProcessLimit);
        self.unavailable_controls.insert(SandboxControl::ProcessLimit);
        self.process_count = None;
        self
    }

    /// Mark direct-network blocking unavailable for an explicitly labeled
    /// profile. Such a lease must not receive brokered egress grants.
    #[must_use]
    pub fn without_direct_network_blocking(mut self) -> Self {
        self.controls.remove(&SandboxControl::NoDirectNetwork);
        self.unavailable_controls.insert(SandboxControl::NoDirectNetwork);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::worker::{
        DefaultResourceLimits, McpCallScope, McpWorkerOutcome, McpWorkerRequest, McpWorkerResponse,
        WorkerSpec,
    };

    fn request(workspace: WorkspaceAccess, egress: bool, allow_hardlinks: bool) -> WorkerRequest {
        WorkerRequest {
            protocol: crate::tool::worker::PROTOCOL_VERSION,
            execution_id: "execution".into(),
            fence_generation: 1,
            session_id: "session".into(),
            call_id: "call".into(),
            tool: WorkerSpec::new(
                "example.worker",
                serde_json::Value::Null,
                workspace,
                DefaultResourceLimits {
                    memory_bytes: 256 * 1024 * 1024,
                    process_count: 4,
                    output_bytes: 64 * 1024,
                },
                30_000,
                60_000,
            ),
            input: serde_json::Value::Null,
            policy_generation: 1,
            capabilities: CapabilityManifest {
                workspace,
                sandbox_mode: crate::permission::SandboxMode::Secure,
                network_scope: None,
                workspace_origin: None,
                external_workspace_roots: vec![],
                sensitive_read_paths: vec![],
                allow_hardlink_writes: allow_hardlinks,
                egress: if egress {
                    vec![crate::tool::NetworkDestination { host: "example.test".into(), port: 443 }]
                } else {
                    vec![]
                },
                timeout_ms: 30_000,
                memory_bytes: 256 * 1024 * 1024,
                process_count: 4,
                output_bytes: 64 * 1024,
            },
        }
    }

    fn attestation(requirements: &SandboxRequirements) -> SandboxAttestation {
        SandboxAttestation::new(
            "test.backend",
            requirements.controls.iter().copied(),
            requirements,
            requirements.memory_bytes,
            requirements.process_count,
            requirements.timeout_ms,
            requirements.output_bytes,
        )
    }

    #[test]
    fn off_mode_requires_explicitly_disclosed_missing_controls() {
        let mut worker_request = request(WorkspaceAccess::ReadWrite, true, false);
        worker_request.capabilities.sandbox_mode = crate::permission::SandboxMode::Off;
        let requirements = SandboxRequirements::for_worker(&worker_request);
        assert!(
            requirements.allowed_unavailable_controls.contains(&SandboxControl::WorkspaceBoundary)
        );
        assert!(requirements.allowed_unavailable_controls.contains(&SandboxControl::SecretMasking));
        assert!(
            requirements.allowed_unavailable_controls.contains(&SandboxControl::BrokeredEgress)
        );
        assert!(
            requirements.allowed_unavailable_controls.contains(&SandboxControl::HardlinkWriteGuard)
        );
        assert!(requirements.controls.contains(&SandboxControl::UnrestrictedNetwork));

        let mut spec = launch_spec(&worker_request);
        spec.allowed_unavailable_controls = requirements.allowed_unavailable_controls.clone();
        SandboxLeaseRequirements::from(&spec)
            .verify_launch()
            .expect("Off launch discloses its full missing-control set");
        spec.allowed_unavailable_controls.remove(&SandboxControl::SecretMasking);
        assert!(SandboxLeaseRequirements::from(&spec).verify_launch().is_err());

        let mut reported = attestation(&requirements);
        for control in &requirements.allowed_unavailable_controls {
            reported.controls.remove(control);
        }
        reported.unavailable_controls = requirements.allowed_unavailable_controls.clone();
        requirements.verify(&reported).expect("acknowledged off profile is accurately reported");

        let mut understated = reported;
        understated.unavailable_controls.remove(&SandboxControl::SecretMasking);
        assert!(requirements.verify(&understated).is_err());
    }

    fn call_attestation(request: &WorkerRequest) -> SandboxCallAttestation {
        let requirements =
            SandboxCallRequirements::for_worker(request, request.capabilities.egress.clone());
        SandboxCallAttestation {
            backend_id: "test.backend".into(),
            session_id: request.session_id.clone(),
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            call_id: request.call_id.clone(),
            tool: request.tool.id.clone(),
            controls: requirements.controls,
            egress: requirements.egress,
            timeout_ms: request.capabilities.timeout_ms,
            output_bytes: request.capabilities.output_bytes,
        }
    }

    fn launch_spec(request: &WorkerRequest) -> SandboxLaunchSpec {
        SandboxLaunchSpec {
            kind: SandboxWorkerKind::Tool {
                session_id: request.session_id.clone(),
                worker: request.tool.clone(),
            },
            capabilities: request.capabilities.clone(),
            executable: PathBuf::from("/trusted/worker"),
            arguments: vec![],
            environment: vec![],
            executable_paths: vec![],
            working_directory: None,
            allowed_unavailable_controls: BTreeSet::new(),
        }
    }

    fn mcp_server() -> McpServerSpec {
        McpServerSpec {
            server_id: "docs_server".into(),
            command: vec!["/host/runtime/mcp-server".into()],
            cwd: Some("/workspace".into()),
            environment: std::collections::HashMap::new(),
            workspace: WorkspaceAccess::ReadWrite,
            memory_bytes: 128 * 1024 * 1024,
            process_count: 2,
            timeout_ms: 20_000,
        }
    }

    fn mcp_request(server: McpServerSpec) -> McpWorkerRequest {
        McpWorkerRequest {
            protocol: crate::tool::worker::PROTOCOL_VERSION,
            request_id: 1,
            method: "tools/call".into(),
            params: Some(serde_json::json!({"name": "search", "arguments": {}})),
            server,
            call: McpCallScope {
                session_id: "session_1".into(),
                execution_id: "execution_mcp".into(),
                fence_generation: 1,
                call_id: "call_mcp".into(),
                tool: "mcp.docs.search".into(),
                egress: vec![NetworkDestination { host: "docs.example.test".into(), port: 443 }],
                timeout_ms: 10_000,
                output_bytes: 64 * 1024,
            },
        }
    }

    struct MockSandboxedWorker {
        attestation: SandboxAttestation,
        executed: std::sync::Arc<std::sync::atomic::AtomicBool>,
        stopped: std::sync::Arc<std::sync::atomic::AtomicBool>,
    }

    impl SandboxedWorker for MockSandboxedWorker {
        fn attestation(&self) -> &SandboxAttestation {
            &self.attestation
        }

        fn execute<'a>(
            &'a mut self,
            request: &'a WorkerRequest,
            requirements: &'a SandboxCallRequirements,
            verify_call: &'a (dyn Fn(&SandboxCallAttestation) -> Result<(), String> + Send + Sync),
        ) -> BoxFuture<'a, Result<WorkerResponse, String>> {
            self.executed.store(true, std::sync::atomic::Ordering::SeqCst);
            let attestation = call_attestation(request);
            let mut attestation = attestation;
            attestation.controls = requirements
                .controls
                .difference(&requirements.allowed_unavailable_controls)
                .copied()
                .collect();
            if requirements
                .allowed_unavailable_controls
                .contains(&SandboxControl::DirectPublicNetwork)
                || requirements
                    .allowed_unavailable_controls
                    .contains(&SandboxControl::PrivateNetwork)
            {
                attestation.controls.insert(SandboxControl::UnrestrictedNetwork);
            }
            attestation.egress = requirements.egress.clone();
            Box::pin(async move {
                verify_call(&attestation)?;
                Err("mock worker reached the protocol boundary".to_owned())
            })
        }

        fn execute_mcp<'a>(
            &'a mut self,
            request: &'a McpWorkerRequest,
            requirements: &'a SandboxCallRequirements,
            verify_call: &'a (dyn Fn(&SandboxCallAttestation) -> Result<(), String> + Send + Sync),
        ) -> BoxFuture<'a, Result<McpWorkerResponse, String>> {
            self.executed.store(true, std::sync::atomic::Ordering::SeqCst);
            let attestation = SandboxCallAttestation {
                backend_id: "test.backend".into(),
                session_id: requirements.session_id.clone(),
                execution_id: requirements.execution_id.clone(),
                fence_generation: requirements.fence_generation,
                call_id: requirements.call_id.clone(),
                tool: requirements.tool.clone(),
                controls: requirements.controls.clone(),
                egress: requirements.egress.clone(),
                timeout_ms: requirements.timeout_ms,
                output_bytes: requirements.output_bytes,
            };
            let request_id = request.request_id;
            Box::pin(async move {
                verify_call(&attestation)?;
                Ok(McpWorkerResponse {
                    protocol: crate::tool::worker::PROTOCOL_VERSION,
                    request_id,
                    outcome: McpWorkerOutcome::Completed { result: serde_json::Value::Null },
                })
            })
        }

        fn stop<'a>(&'a mut self) -> BoxFuture<'a, Result<(), String>> {
            self.stopped.store(true, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async { Ok(()) })
        }

        fn abort(&mut self) -> Result<(), String> {
            self.stopped.store(true, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    fn mock_worker(
        attestation: SandboxAttestation,
    ) -> (
        Box<dyn SandboxedWorker>,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
        std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) {
        let executed = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stopped = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        (
            Box::new(MockSandboxedWorker {
                attestation,
                executed: executed.clone(),
                stopped: stopped.clone(),
            }),
            executed,
            stopped,
        )
    }

    #[test]
    fn requirements_follow_workspace_network_and_write_policy() {
        let read =
            SandboxRequirements::for_worker(&request(WorkspaceAccess::ReadOnly, true, false));
        assert!(read.controls.contains(&SandboxControl::WorkspaceBoundary));
        assert!(read.controls.contains(&SandboxControl::SecretMasking));
        assert!(read.controls.contains(&SandboxControl::NoDirectNetwork));
        assert!(read.controls.contains(&SandboxControl::BrokeredEgress));
        assert!(!read.controls.contains(&SandboxControl::HardlinkWriteGuard));

        let write =
            SandboxRequirements::for_worker(&request(WorkspaceAccess::ReadWrite, false, false));
        assert!(write.controls.contains(&SandboxControl::HardlinkWriteGuard));
        let override_write =
            SandboxRequirements::for_worker(&request(WorkspaceAccess::ReadWrite, false, true));
        assert!(!override_write.controls.contains(&SandboxControl::HardlinkWriteGuard));
    }

    #[test]
    fn direct_network_scope_requires_a_matching_backend_control_and_is_lease_bound() {
        let mut worker_request = request(WorkspaceAccess::None, false, false);
        worker_request.capabilities.network_scope =
            Some(crate::permission::NetworkScope::PrivateOnly);
        let requirements = SandboxRequirements::for_worker(&worker_request);
        assert!(requirements.controls.contains(&SandboxControl::PrivateNetwork));
        assert!(!requirements.controls.contains(&SandboxControl::NoDirectNetwork));

        let mut verified = attestation(&requirements);
        assert!(requirements.verify(&verified).is_ok());
        verified.controls.remove(&SandboxControl::PrivateNetwork);
        verified.controls.insert(SandboxControl::DirectPublicNetwork);
        assert!(requirements.verify(&verified).is_err());

        let lease = SandboxLeaseRequirements::from(&launch_spec(&worker_request));
        assert!(lease.verify_call(&worker_request).is_ok());
        let mut changed_scope = worker_request;
        changed_scope.capabilities.network_scope =
            Some(crate::permission::NetworkScope::DirectPublic);
        assert!(lease.verify_call(&changed_scope).is_err());
    }

    #[tokio::test]
    async fn minimal_lease_can_report_direct_filter_missing_with_shared_network() {
        let mut request = request(WorkspaceAccess::None, false, false);
        request.capabilities.sandbox_mode = crate::permission::SandboxMode::Minimal;
        request.capabilities.network_scope = Some(crate::permission::NetworkScope::PrivateOnly);
        let mut spec = launch_spec(&request);
        spec.allowed_unavailable_controls.insert(SandboxControl::PrivateNetwork);

        let mut requirements = SandboxRequirements::from(&spec.capabilities);
        requirements.allowed_unavailable_controls = spec.allowed_unavailable_controls.clone();
        let mut attestation = attestation(&requirements);
        attestation.controls.remove(&SandboxControl::PrivateNetwork);
        attestation.controls.insert(SandboxControl::UnrestrictedNetwork);
        attestation.unavailable_controls.insert(SandboxControl::PrivateNetwork);
        assert!(requirements.verify(&attestation).is_ok());
        assert!(SandboxLeaseRequirements::from(&spec).verify_launch().is_ok());

        let (worker, executed, _) = mock_worker(attestation);
        let mut lease = SandboxWorkerLease::establish(&spec, "test.backend", worker).await.unwrap();
        let call = SandboxCallRequirements::for_worker(&request, Vec::new());
        let verify = |_attestation: &SandboxCallAttestation| Ok(());
        let error = lease.execute(&request, &call, &verify).await.unwrap_err();
        assert!(error.contains("reached the protocol boundary"), "{error}");
        assert!(executed.load(std::sync::atomic::Ordering::SeqCst));
        lease.stop().await.unwrap();

        let mut secure_request = request;
        secure_request.capabilities.sandbox_mode = crate::permission::SandboxMode::Secure;
        let mut secure_spec = launch_spec(&secure_request);
        secure_spec.allowed_unavailable_controls.insert(SandboxControl::PrivateNetwork);
        assert!(SandboxLeaseRequirements::from(&secure_spec).verify_launch().is_err());
    }

    #[test]
    fn attestation_accepts_tighter_limits_and_rejects_missing_or_wider_controls() {
        let requirements =
            SandboxRequirements::for_worker(&request(WorkspaceAccess::ReadOnly, false, false));
        let mut verified = attestation(&requirements);
        verified.memory_bytes /= 2;
        *verified.process_count.as_mut().expect("test backend reports a process limit") -= 1;
        assert!(requirements.verify(&verified).is_ok());

        verified.controls.remove(&SandboxControl::NoDirectNetwork);
        assert!(requirements.verify(&verified).unwrap_err().contains("missing required controls"));

        verified = attestation(&requirements);
        verified.workspace = WorkspaceAccess::ReadWrite;
        assert!(requirements.verify(&verified).unwrap_err().contains("workspace rights"));

        verified = attestation(&requirements);
        verified.memory_bytes *= 2;
        assert!(requirements.verify(&verified).unwrap_err().contains("resource limits"));

        verified = attestation(&requirements);
        verified.output_bytes = 0;
        assert!(requirements.verify(&verified).unwrap_err().contains("zero resource limit"));
    }

    #[test]
    fn process_limit_fallback_requires_explicit_policy_and_attestation() {
        let strict =
            SandboxRequirements::for_worker(&request(WorkspaceAccess::ReadOnly, false, false));
        let mut unavailable = attestation(&strict).without_process_limit();
        assert!(strict.verify(&unavailable).is_err());

        let mut fallback = strict.clone();
        fallback.allowed_unavailable_controls.insert(SandboxControl::ProcessLimit);
        assert!(fallback.verify(&unavailable).is_ok());

        unavailable.controls.remove(&SandboxControl::MemoryLimit);
        assert!(fallback.verify(&unavailable).unwrap_err().contains("missing required controls"));

        unavailable = attestation(&strict).without_process_limit();
        unavailable.unavailable_controls.insert(SandboxControl::MemoryLimit);
        assert!(fallback.verify(&unavailable).is_err());

        unavailable = attestation(&strict).without_process_limit();
        unavailable.process_count = Some(2);
        assert!(fallback.verify(&unavailable).unwrap_err().contains("process limit status"));
    }

    #[test]
    fn verified_controls_snapshot_is_separate_and_redacted() {
        let requirements = SandboxRequirements::for_capabilities(
            &request(WorkspaceAccess::ReadWrite, true, false).capabilities,
        );
        let mut attestation = attestation(&requirements);
        attestation.workspace_origin = Some(PathBuf::from("/private/workspace"));
        attestation.external_workspace_roots.push(crate::tool::worker::ExternalWorkspaceRoot {
            origin: PathBuf::from("/private/external"),
            alias: PathBuf::from("/workspace/external"),
            exact_file: false,
        });

        let snapshot = attestation.verified_controls_snapshot();
        assert_eq!(
            snapshot.get("schema").and_then(serde_json::Value::as_str),
            Some(VERIFIED_CONTROLS_METADATA_SCHEMA)
        );
        assert_eq!(snapshot.get("status").and_then(serde_json::Value::as_str), Some("verified"));
        assert!(snapshot.get("workspace_origin").is_none());
        assert!(snapshot.get("external_workspace_roots").is_none());

        attestation.unavailable_controls.insert(SandboxControl::ProcessLimit);
        let degraded = attestation.verified_controls_snapshot();
        assert_eq!(degraded.get("status").and_then(serde_json::Value::as_str), Some("degraded"));
        assert!(
            degraded["unavailable_controls"]
                .as_array()
                .is_some_and(|controls| controls.iter().any(|control| control == "process_limit"))
        );
    }

    #[test]
    fn limited_profile_must_disclose_missing_network_control_and_cannot_broker_egress() {
        let offline =
            SandboxRequirements::for_worker(&request(WorkspaceAccess::ReadOnly, false, false));
        let unavailable =
            attestation(&offline).without_process_limit().without_direct_network_blocking();
        assert!(offline.verify(&unavailable).is_err());

        let mut limited_profile = offline.clone();
        limited_profile.allowed_unavailable_controls =
            BTreeSet::from([SandboxControl::ProcessLimit, SandboxControl::NoDirectNetwork]);
        assert!(limited_profile.verify(&unavailable).is_ok());

        let with_egress =
            SandboxRequirements::for_worker(&request(WorkspaceAccess::ReadOnly, true, false));
        let networked_unavailable =
            attestation(&with_egress).without_process_limit().without_direct_network_blocking();
        let mut mixed_profile = with_egress;
        mixed_profile.allowed_unavailable_controls = limited_profile.allowed_unavailable_controls;
        assert!(
            mixed_profile.verify(&networked_unavailable).unwrap_err().contains("brokered egress")
        );
    }

    #[test]
    fn lifetime_attestation_binds_workspace_roots_and_secret_grants() {
        let mut request = request(WorkspaceAccess::ReadWrite, false, false);
        request.capabilities.workspace_origin = Some(PathBuf::from("/work/project"));
        request.capabilities.external_workspace_roots =
            vec![crate::tool::worker::ExternalWorkspaceRoot {
                origin: PathBuf::from("/home/user/.secrets/token"),
                alias: PathBuf::from("approved/token"),
                exact_file: true,
            }];
        request.capabilities.sensitive_read_paths = vec![PathBuf::from(".env.example")];
        let requirements = SandboxRequirements::for_worker(&request);
        let mut verified = attestation(&requirements);
        assert!(requirements.verify(&verified).is_ok());

        verified.external_workspace_roots.clear();
        assert!(requirements.verify(&verified).unwrap_err().contains("workspace capabilities"));

        verified = attestation(&requirements);
        verified.sensitive_read_paths.push(PathBuf::from(".env"));
        assert!(requirements.verify(&verified).unwrap_err().contains("workspace capabilities"));

        verified = attestation(&requirements);
        verified.workspace_origin = Some(PathBuf::from("/work/other"));
        assert!(requirements.verify(&verified).unwrap_err().contains("workspace capabilities"));

        verified = attestation(&requirements);
        verified.allow_hardlink_writes = true;
        assert!(requirements.verify(&verified).unwrap_err().contains("workspace capabilities"));
    }

    #[test]
    fn call_attestation_is_bound_to_call_fence_and_egress() {
        let request = request(WorkspaceAccess::ReadOnly, true, false);
        let requirements =
            SandboxCallRequirements::for_worker(&request, request.capabilities.egress.clone());
        let mut verified = call_attestation(&request);
        assert!(requirements.verify_request(&request).is_ok());
        assert!(requirements.verify(&verified).is_ok());

        verified.fence_generation += 1;
        assert!(requirements.verify(&verified).unwrap_err().contains("call fence"));

        verified = call_attestation(&request);
        verified.tool = "other.tool".into();
        assert!(requirements.verify(&verified).unwrap_err().contains("call fence"));

        verified = call_attestation(&request);
        verified.egress.push(NetworkDestination { host: "other.example.test".into(), port: 443 });
        assert!(requirements.verify(&verified).unwrap_err().contains("egress"));

        verified = call_attestation(&request);
        verified.controls.remove(&SandboxControl::NoDirectNetwork);
        assert!(requirements.verify(&verified).unwrap_err().contains("required controls"));
    }

    #[test]
    fn call_requirements_take_egress_from_host_admission() {
        let request = request(WorkspaceAccess::ReadOnly, true, false);
        let admitted = request.capabilities.egress.clone();
        let requirements = SandboxCallRequirements::for_worker(&request, admitted.clone());
        assert_eq!(requirements.egress, admitted);
        assert!(requirements.verify_request(&request).is_ok());

        let no_egress = SandboxCallRequirements::for_worker(&request, vec![]);
        assert!(no_egress.egress.is_empty());
        assert!(!no_egress.controls.contains(&SandboxControl::BrokeredEgress));
        assert!(no_egress.verify_request(&request).is_ok());

        let too_wide = SandboxCallRequirements::for_worker(
            &request,
            vec![NetworkDestination { host: "other.example.test".into(), port: 443 }],
        );
        assert!(too_wide.verify_request(&request).unwrap_err().contains("egress"));
    }

    #[test]
    fn lease_requirements_bind_identity_and_capability_ceiling() {
        let admitted = request(WorkspaceAccess::ReadWrite, true, false);
        let lease = SandboxLeaseRequirements::from(&launch_spec(&admitted));
        assert!(lease.verify_call(&admitted).is_ok());

        let mut call = admitted.clone();
        call.capabilities.memory_bytes /= 2;
        call.capabilities.process_count -= 1;
        call.capabilities.timeout_ms /= 2;
        call.capabilities.output_bytes /= 2;
        call.capabilities.workspace = WorkspaceAccess::ReadOnly;
        assert!(lease.verify_call(&call).is_ok());

        call = admitted.clone();
        call.session_id = "another-session".into();
        assert!(lease.verify_call(&call).unwrap_err().contains("lease identity"));

        call = admitted.clone();
        call.tool.config = serde_json::json!({"changed": true});
        assert!(lease.verify_call(&call).unwrap_err().contains("lease identity"));

        call = request(WorkspaceAccess::ReadOnly, true, false);
        let read_only_lease = SandboxLeaseRequirements::from(&launch_spec(&request(
            WorkspaceAccess::ReadOnly,
            true,
            false,
        )));
        assert!(read_only_lease.verify_call(&call).is_ok());
        call.capabilities.workspace = WorkspaceAccess::ReadWrite;
        assert!(read_only_lease.verify_call(&call).unwrap_err().contains("lease capabilities"));

        call = admitted.clone();
        call.capabilities
            .egress
            .push(NetworkDestination { host: "another.example.test".into(), port: 443 });
        // Per-call egress can change across a persistent lease; the host's
        // active broker grant is checked separately by call attestation.
        assert!(lease.verify_call(&call).is_ok());

        call.capabilities.memory_bytes += 1;
        assert!(lease.verify_call(&call).unwrap_err().contains("lease capabilities"));

        call = admitted.clone();
        call.capabilities.allow_hardlink_writes = true;
        assert!(lease.verify_call(&call).unwrap_err().contains("lease capabilities"));
    }

    #[tokio::test]
    async fn generic_lease_dispatches_host_defined_worker_ids() {
        let mut request = request(WorkspaceAccess::None, false, false);
        request.tool.id = "sample.echo".into();
        request.tool.config = serde_json::json!({"prefix": "host-owned"});
        let spec = launch_spec(&request);
        let requirements = SandboxRequirements::from(&spec.capabilities);
        let (worker, executed, stopped) = mock_worker(attestation(&requirements));
        let mut lease = SandboxWorkerLease::establish(&spec, "test.backend", worker).await.unwrap();
        let call =
            SandboxCallRequirements::for_worker(&request, request.capabilities.egress.clone());
        let verify = |_attestation: &SandboxCallAttestation| Ok(());

        let error = lease.execute(&request, &call, &verify).await.unwrap_err();

        assert!(error.contains("reached the protocol boundary"), "{error}");
        assert!(executed.load(std::sync::atomic::Ordering::SeqCst));
        lease.stop().await.unwrap();
        assert!(stopped.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn dropping_worker_lease_aborts_the_backend() {
        let request = request(WorkspaceAccess::None, false, false);
        let spec = launch_spec(&request);
        let requirements = SandboxRequirements::from(&spec.capabilities);
        let (worker, _, aborted) = mock_worker(attestation(&requirements));
        let lease = SandboxWorkerLease::establish(&spec, "test.backend", worker).await.unwrap();

        drop(lease);

        assert!(aborted.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn verified_lease_checks_before_dispatching_to_backend() {
        let request = request(WorkspaceAccess::ReadWrite, false, false);
        let spec = launch_spec(&request);
        let requirements = SandboxRequirements::from(&spec.capabilities);
        let valid_attestation = attestation(&requirements);

        let (worker, _, stopped) = mock_worker(valid_attestation.clone());
        let error = match SandboxWorkerLease::establish(&spec, "another.backend", worker).await {
            Ok(_) => panic!("backend identity mismatch should be rejected"),
            Err(error) => error,
        };
        assert!(error.contains("different backend"));
        assert!(stopped.load(std::sync::atomic::Ordering::SeqCst));

        let (worker, executed, stopped) = mock_worker(valid_attestation);
        let mut lease = SandboxWorkerLease::establish(&spec, "test.backend", worker).await.unwrap();
        assert_eq!(lease.attestation().backend_id, "test.backend");
        let call_requirements =
            SandboxCallRequirements::for_worker(&request, request.capabilities.egress.clone());
        let mut invalid_call = request;
        invalid_call.session_id = "other-session".into();
        let verify = |_attestation: &SandboxCallAttestation| Ok(());
        let error = lease.execute(&invalid_call, &call_requirements, &verify).await.unwrap_err();
        assert!(error.contains("lease identity"));
        assert!(!executed.load(std::sync::atomic::Ordering::SeqCst));

        lease.stop().await.unwrap();
        assert!(stopped.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn verified_lease_rejects_invalid_worker_protocol_before_dispatch() {
        let mut request = request(WorkspaceAccess::None, false, false);
        request.protocol += 1;
        let spec = launch_spec(&request);
        let requirements = SandboxRequirements::from(&spec.capabilities);
        let (worker, executed, stopped) = mock_worker(attestation(&requirements));
        let mut lease = SandboxWorkerLease::establish(&spec, "test.backend", worker).await.unwrap();
        let call = SandboxCallRequirements::for_worker(&request, Vec::new());
        let verify = |_attestation: &SandboxCallAttestation| Ok(());

        let error = lease.execute(&request, &call, &verify).await.unwrap_err();

        assert!(error.contains("unsupported worker protocol version"), "{error}");
        assert!(!executed.load(std::sync::atomic::Ordering::SeqCst));
        lease.stop().await.unwrap();
        assert!(stopped.load(std::sync::atomic::Ordering::SeqCst));
    }

    #[tokio::test]
    async fn verified_lease_requires_host_approval_for_process_limit_fallback() {
        let request = request(WorkspaceAccess::ReadOnly, false, false);
        let mut spec = launch_spec(&request);
        let requirements = SandboxRequirements::from(&spec.capabilities);
        let unavailable = attestation(&requirements).without_process_limit();

        let (worker, _, stopped) = mock_worker(unavailable.clone());
        let error = match SandboxWorkerLease::establish(&spec, "test.backend", worker).await {
            Ok(_) => panic!("strict worker lease must reject a missing process limit"),
            Err(error) => error,
        };
        assert!(error.contains("missing required controls"));
        assert!(stopped.load(std::sync::atomic::Ordering::SeqCst));

        spec.allowed_unavailable_controls.insert(SandboxControl::ProcessLimit);
        let (worker, _, _) = mock_worker(unavailable);
        let mut lease = SandboxWorkerLease::establish(&spec, "test.backend", worker)
            .await
            .expect("explicit host policy permits the reported fallback");
        assert_eq!(lease.attestation().process_count, None);
        assert_eq!(
            lease.attestation().unavailable_controls,
            BTreeSet::from([SandboxControl::ProcessLimit])
        );
        lease.stop().await.expect("test lease stops cleanly");
    }

    #[tokio::test]
    async fn limited_profile_lease_runs_offline_calls_without_claiming_network_isolation() {
        let request = request(WorkspaceAccess::ReadOnly, false, false);
        let mut spec = launch_spec(&request);
        spec.allowed_unavailable_controls =
            BTreeSet::from([SandboxControl::ProcessLimit, SandboxControl::NoDirectNetwork]);
        let mut requirements = SandboxRequirements::from(&spec.capabilities);
        requirements.allowed_unavailable_controls = spec.allowed_unavailable_controls.clone();
        let unavailable =
            attestation(&requirements).without_process_limit().without_direct_network_blocking();
        let (worker, executed, _) = mock_worker(unavailable.clone());
        let mut lease = SandboxWorkerLease::establish(&spec, "test.backend", worker)
            .await
            .expect("host-approved profile permits the disclosed controls");
        assert!(!lease.attestation().controls.contains(&SandboxControl::NoDirectNetwork));
        assert!(
            lease.attestation().unavailable_controls.contains(&SandboxControl::NoDirectNetwork)
        );

        let call = SandboxCallRequirements::for_worker(&request, Vec::new());
        let verify = |attestation: &SandboxCallAttestation| {
            if attestation.controls.contains(&SandboxControl::NoDirectNetwork) {
                Err("backend must not claim unavailable network isolation".into())
            } else {
                Ok(())
            }
        };
        let error = lease.execute(&request, &call, &verify).await.unwrap_err();
        assert!(error.contains("reached the protocol boundary"), "{error}");
        assert!(executed.load(std::sync::atomic::Ordering::SeqCst));
        lease.stop().await.unwrap();

        let mut widened = request.clone();
        widened
            .capabilities
            .egress
            .push(NetworkDestination { host: "example.test".into(), port: 443 });
        let call = SandboxCallRequirements::for_worker(&widened, Vec::new());
        let error = lease
            .requirements
            .verify_call(&widened)
            .expect_err("a profile without network blocking cannot acquire egress authority");
        assert!(error.contains("cannot receive egress grants"));
        assert!(call.egress.is_empty());
    }

    #[tokio::test]
    async fn verified_lease_checks_typed_mcp_identity_and_call_scope() {
        let request = mcp_request(mcp_server());
        let mut capabilities = self::request(WorkspaceAccess::ReadWrite, true, false).capabilities;
        capabilities.memory_bytes = 256 * 1024 * 1024;
        capabilities.process_count = 4;
        let spec = SandboxLaunchSpec {
            kind: SandboxWorkerKind::McpServer { server: request.server.clone() },
            capabilities: capabilities.clone(),
            executable: PathBuf::from("/trusted/worker"),
            arguments: vec!["__mcp_worker".into()],
            environment: vec![],
            executable_paths: vec![PathBuf::from("/trusted/mcp-server")],
            working_directory: None,
            allowed_unavailable_controls: BTreeSet::new(),
        };
        let requirements = SandboxRequirements::from(&spec.capabilities);
        let (worker, executed, _) = mock_worker(attestation(&requirements));
        let mut lease = SandboxWorkerLease::establish(&spec, "test.backend", worker).await.unwrap();
        let call_requirements =
            SandboxCallRequirements::for_mcp(&request, request.call.egress.clone());
        assert!(call_requirements.verify_mcp_request(&request).is_ok());

        let verify = |attestation: &SandboxCallAttestation| {
            if attestation.backend_id == "test.backend" {
                Ok(())
            } else {
                Err("unexpected backend".into())
            }
        };

        let mut widened_call = request.clone();
        widened_call
            .call
            .egress
            .push(NetworkDestination { host: "other.example.test".into(), port: 443 });
        let error =
            lease.execute_mcp(&widened_call, &call_requirements, &verify).await.unwrap_err();
        assert!(error.contains("egress does not match the admitted grant"));
        assert!(!executed.load(std::sync::atomic::Ordering::SeqCst));

        let response = lease.execute_mcp(&request, &call_requirements, &verify).await.unwrap();
        assert_eq!(response.request_id, request.request_id);
        assert!(executed.load(std::sync::atomic::Ordering::SeqCst));

        let mut other_backend = attestation(&requirements);
        other_backend.backend_id = "another.backend".into();
        let (worker, _, _) = mock_worker(other_backend);
        let mut other_lease =
            SandboxWorkerLease::establish(&spec, "another.backend", worker).await.unwrap();
        let error = other_lease
            .execute_mcp(&request, &call_requirements, &|_| panic!("host verifier reached"))
            .await
            .unwrap_err();
        assert!(error.contains("different backend than its lease"));

        let mut changed = request.clone();
        changed.server.server_id = "other_server".into();
        let error = lease.execute_mcp(&changed, &call_requirements, &verify).await.unwrap_err();
        assert!(error.contains("server lease identity"));
    }
}
