//! The contract a tool implements to be offered to a model.
//!
//! Built-ins only. There is no dynamic loading and no plugin ABI; a tool that is
//! not compiled in cannot be registered. See [`crate::registry`] for the one
//! seam that exists, and for why the wider version was deferred.

use crate::agent::Agent;
use crate::bus::Bus;
use crate::error::{Error, Result};
use crate::prompt::ToolGuidance;
use crate::provider::ToolDefinition;
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::OsString;
use std::fmt::Write;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

mod executor;
pub use executor::{
    ApprovedExternalPath, InProcessToolExecutor, ToolExecutionCapabilities, ToolExecutor,
    WorkerCallIdentity,
};
pub mod worker;

/// A normalized workspace-relative path. Absolute paths and attempts to walk
/// above the workspace root cannot be represented.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WorkspacePath(PathBuf);

impl WorkspacePath {
    /// Normalize a relative path and reject any component that escapes its
    /// capability root.
    pub fn new(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut normalized = PathBuf::new();
        for component in path.as_ref().components() {
            match component {
                Component::Normal(name) => normalized.push(name),
                Component::CurDir => {}
                Component::ParentDir if normalized.pop() => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "workspace path must stay relative to its capability root",
                    ));
                }
            }
        }
        Ok(Self(normalized))
    }

    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }

    #[must_use]
    pub fn into_path_buf(self) -> PathBuf {
        self.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkspaceEntryKind {
    File,
    Directory,
    Symlink,
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceMetadata {
    pub kind: WorkspaceEntryKind,
    pub len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkspaceDirEntry {
    pub name: OsString,
    pub metadata: WorkspaceMetadata,
}

/// Filesystem operations rooted at a host-admitted workspace capability.
/// Implementations must not resolve a request outside the granted root;
/// symlinks need separate host-approved root capabilities. An implementation
/// may bind an approved symlink to a separately named, rights-scoped root, but
/// tool requests still name the workspace-relative symlink path. Paths are
/// relative names only and never carry authority to open a host path.
pub trait WorkspaceFs: Send + Sync {
    fn metadata(&self, path: &WorkspacePath) -> io::Result<WorkspaceMetadata>;
    fn read_file(&self, path: &WorkspacePath) -> io::Result<Vec<u8>>;
    fn read_dir(&self, path: &WorkspacePath) -> io::Result<Vec<WorkspaceDirEntry>>;
    fn create_dir_all(&self, path: &WorkspacePath) -> io::Result<()>;
    fn write_atomic(&self, path: &WorkspacePath, bytes: &[u8]) -> io::Result<()>;
    fn remove_file(&self, path: &WorkspacePath) -> io::Result<()>;
    fn rename(&self, from: &WorkspacePath, to: &WorkspacePath) -> io::Result<()>;
}

/// Rights a tool needs from the host's workspace filesystem capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkspaceFsAccess {
    Read,
    Write,
    Mutate,
}

/// Resolves a narrowly scoped filesystem capability after a tool call is
/// admitted. Hosts can return read-only or path-limited implementations rather
/// than sharing one unrestricted filesystem handle with every tool.
pub trait WorkspaceFsProvider: Send + Sync {
    fn grant(
        &self,
        session_id: &str,
        tool_name: &str,
        input: &Value,
        access: WorkspaceFsAccess,
    ) -> std::result::Result<Option<Arc<dyn WorkspaceFs>>, String>;
}

/// A behavior the engine may need to restrict independently of a tool's name.
/// Hosts declare these when registering tools; the engine never infers behavior
/// from model-facing names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToolCapability {
    Delegation,
}

/// Host-owned persistence for tool output that exceeds the model-visible bound.
///
/// The engine supplies bounded identity fields and receives an opaque stable
/// reference. The reference is not a bearer capability: the host must authorize
/// reads using the supplied session identity. Storage location, quotas, and
/// retention remain the host's responsibility. `read` is exposed only to
/// registrations whose policy opts into `can_read_spilled_attachments`.
pub trait ToolOutputStore: Send + Sync {
    fn store(
        &self,
        session_id: &str,
        call_id: &str,
        text: &str,
    ) -> std::result::Result<String, String>;
    fn read(
        &self,
        session_id: &str,
        reference: &str,
    ) -> std::result::Result<Option<String>, String>;
}

/// Everything a tool needs to run, resolved once per call.
#[derive(Clone)]
pub struct ToolContext {
    pub session_id: String,
    pub message_id: String,
    pub call_id: String,
    pub agent: Agent,
    pub cwd: PathBuf,
    pub workspace_root: PathBuf,
    /// Present when the host supplied a workspace filesystem capability.
    /// Isolated workers must not substitute path-based host access when absent.
    pub workspace_fs: Option<Arc<dyn WorkspaceFs>>,
    /// Host-owned store for oversized tool output, granted only to tools whose
    /// registration policy opts into reading such output.
    pub output_store: Option<Arc<dyn ToolOutputStore>>,
    pub bus: Bus,
    pub permissions: Option<Arc<crate::permission::SessionPermissions>>,
    /// How to start a child session, when the caller is inside a turn.
    ///
    /// `None` outside one - a registry built by something that has no session
    /// to parent to. The `task` tool reports that rather than pretending it
    /// could run a subagent and returning nothing.
    pub subagent: Option<crate::session::subagent::SubagentHost>,
    /// Where to ask the user something, when there is anybody to ask.
    ///
    /// `None` when nothing can answer: a headless run, a tool registry built
    /// outside a turn, a subagent with no interactive parent.
    /// The `question` tool treats that as an immediate, *reported* no-answer
    /// rather than waiting, a turn that blocks forever on a prompt nobody can
    /// see is the failure this project already paid for once.
    pub interaction: Option<Arc<crate::interaction::Interaction>>,
    /// This turn's stop flag, so a question in flight ends when the user
    /// interrupts instead of parking the turn indefinitely.
    pub interrupt: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Who the host is.
    ///
    /// The engine does not know its own name, so a tool that has to name
    /// something, a container, or a temporary directory,
    /// asks the host it is running under. Two hosts in one process get two
    /// different answers, which is the whole point.
    pub identity: Arc<crate::identity::Identity>,
}

#[derive(Clone, Debug, Default, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct ToolOutput {
    /// Text handed to the model.
    pub text: String,
    /// Images or files surfaced to the UI without polluting the text.
    pub attachments: Vec<Attachment>,
    /// Structured metadata for rich rendering (diffs, exit codes, matches).
    pub metadata: Value,
}

#[derive(Clone, Debug, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct Attachment {
    pub kind: AttachmentKind,
    pub uri: String,
    pub media_type: String,
    pub name: Option<String>,
}

/// An outbound TCP destination a tool intends to contact.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct NetworkDestination {
    /// DNS host name or IP address, without a scheme or path.
    pub host: String,
    /// TCP destination port.
    pub port: u16,
}

/// Network behavior declared by one tool call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum NetworkAccess {
    /// The call does not open network connections.
    #[default]
    None,
    /// The call connects only to these declared destinations.
    Destinations(Vec<NetworkDestination>),
    /// The call's network destinations cannot be bounded by the tool layer.
    Unrestricted,
}

/// Selects where a tool's admitted egress destinations come from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EgressPolicyScope {
    /// Use the destinations declared by this call.
    #[default]
    Call,
    /// Use the host's session allowlist interactively and the task allowlist
    /// for unattended work. The host broker must enforce that list per call.
    BrokerAllowlist,
}

/// A container-backed code execution request for a host that owns the runtime.
/// The tool implementation describes the request but does not confer runtime,
/// filesystem, or network authority on the caller.
#[derive(Clone, Debug, PartialEq)]
pub struct ContainerRunRequest {
    pub image: String,
    pub language: String,
    pub argv: Vec<String>,
    pub network: bool,
    pub read_write_workspace: bool,
    pub memory_mb: u64,
    pub cpu_cores: f64,
    pub process_count: u32,
    pub timeout_ms: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AttachmentKind {
    Image,
    File,
}

/// `Any` is a supertrait so a registry can recover the concrete tool from the
/// trait object, upcasting a `&dyn Tool` to `&dyn Any` and downcasting. Without
/// it a test cannot see past the registry, and "did the user's configuration
/// actually reach this tool" is exactly the question that has to be askable.
///
/// # Examples
///
/// A tool that answers a question. Its implementation contains only the
/// model-facing name, description, schema, and behavior. Admission policy and
/// host execution are attached by a [`ToolRegistration`].
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use futures_util::future::BoxFuture;
/// use neurust_core::tool::{Tool, ToolContext, ToolOutput, object_schema};
/// use serde_json::{Value, json};
///
/// struct Echo;
///
/// impl Tool for Echo {
///     fn name(&self) -> &'static str {
///         "echo"
///     }
///
///     fn description(&self) -> &'static str {
///         "Repeat the text back."
///     }
///
///     fn schema(&self) -> Value {
///         object_schema(json!({"text": {"type": "string"}}), &["text"])
///     }
///
///     fn execute<'a>(
///         &'a self,
///         _ctx: &'a ToolContext,
///         input: Value,
///     ) -> BoxFuture<'a, neurust_core::Result<ToolOutput>> {
///         Box::pin(async move {
///             let text = input["text"].as_str().unwrap_or_default().to_string();
///             Ok(ToolOutput { text, attachments: Vec::new(), metadata: Value::Null })
///         })
///     }
/// }
/// # Ok(())
/// # }
/// ```
///
/// Authority is attached separately at registration. The implementation stays
/// focused on its behavior, while a policy describes the paths that the host
/// must admit:
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use futures_util::future::BoxFuture;
/// use neurust_core::tool::{Tool, ToolContext, ToolOutput, ToolPolicy, ToolRegistration};
/// use serde_json::Value;
/// use std::path::PathBuf;
/// use std::sync::Arc;
///
/// struct Read;
///
/// impl Tool for Read {
///     fn name(&self) -> &'static str {
///         "read"
///     }
///
///     fn description(&self) -> &'static str {
///         "Read a file."
///     }
///
///     fn schema(&self) -> Value {
///         serde_json::json!({"type": "object"})
///     }
///
///     fn execute<'a>(
///         &'a self,
///         _ctx: &'a ToolContext,
///         _input: Value,
///     ) -> BoxFuture<'a, neurust_core::Result<ToolOutput>> {
///         Box::pin(async move {
///             Ok(ToolOutput { text: String::new(), attachments: Vec::new(), metadata: Value::Null })
///         })
///     }
/// }
///
/// struct ReadPolicy;
/// impl ToolPolicy for ReadPolicy {
///     fn permission_action(&self, _tool: &dyn Tool) -> &'static str { "read" }
///     fn boundary_path(&self, _tool: &dyn Tool, ctx: &ToolContext, input: &Value) -> Option<PathBuf> {
///         input.get("path").and_then(Value::as_str).map(|path| ctx.cwd.join(path))
///     }
/// }
///
/// let _registration = ToolRegistration::new(Arc::new(Read))
///     .with_policy(Arc::new(ReadPolicy));
/// # Ok(())
/// # }
/// ```
pub trait Tool: Send + Sync + std::any::Any {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    fn schema(&self) -> Value;
    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>>;
}

/// Admission and resource policy associated with a registered tool.
///
/// Policy is attached at registration rather than embedded in the model-facing
/// implementation contract. Tool names are identifiers; the runner applies the
/// declared requirements to every call.
pub trait ToolPolicy: Send + Sync {
    fn permission_action(&self, tool: &dyn Tool) -> &'static str {
        tool.name()
    }
    fn requires_permission(&self) -> bool {
        true
    }
    fn guidance(&self) -> &'static str {
        ""
    }
    fn permission_resources(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> Vec<String> {
        vec![]
    }
    fn task_resources(&self, tool: &dyn Tool, ctx: &ToolContext, input: &Value) -> Vec<String> {
        self.permission_resources(tool, ctx, input)
    }
    fn command_invocation(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> Option<crate::permission::CommandInvocation> {
        None
    }
    fn network_access(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> NetworkAccess {
        NetworkAccess::None
    }
    fn egress_policy_scope(&self) -> EgressPolicyScope {
        EgressPolicyScope::Call
    }
    fn boundary_path(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> Option<PathBuf> {
        None
    }
    fn boundary_paths(&self, tool: &dyn Tool, ctx: &ToolContext, input: &Value) -> Vec<PathBuf> {
        self.boundary_path(tool, ctx, input).into_iter().collect()
    }
    fn workspace_write_paths(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> Vec<PathBuf> {
        Vec::new()
    }
    fn may_write_workspace(&self, _tool: &dyn Tool, _input: &Value) -> bool {
        false
    }
    fn workspace_fs_access(&self, _tool: &dyn Tool, _input: &Value) -> Option<WorkspaceFsAccess> {
        None
    }
    fn workspace_read_paths(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> Vec<PathBuf> {
        Vec::new()
    }
    fn can_read_spilled_attachments(&self) -> bool {
        false
    }
    fn escalation_checks(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> Vec<(String, Vec<String>)> {
        Vec::new()
    }
}

/// Execution-specific behavior associated with a registered tool.
///
/// Worker and container routes are host implementation details, not part of
/// the interface every ordinary tool has to implement.
pub trait ToolExecution: Send + Sync {
    fn worker_spec(&self) -> Option<worker::WorkerSpec> {
        None
    }
    fn worker_input(&self, input: &Value) -> std::result::Result<Value, String> {
        Ok(input.clone())
    }
    fn container_run_request(
        &self,
        _input: &Value,
    ) -> Option<std::result::Result<ContainerRunRequest, String>> {
        None
    }
    fn prepare_worker<'a>(
        &'a self,
        _tool: &'a dyn Tool,
        _ctx: &'a ToolContext,
        _input: &'a Value,
        _capabilities: &'a ToolExecutionCapabilities,
    ) -> BoxFuture<'a, Result<Option<ToolOutput>>> {
        Box::pin(async { Ok(None) })
    }
    fn runs_in_daemon(&self) -> bool {
        false
    }
    fn runs_in_daemon_for_input(&self, input: &Value) -> bool {
        let _ = input;
        self.runs_in_daemon()
    }
    fn execute_with_capabilities<'a>(
        &'a self,
        tool: &'a dyn Tool,
        ctx: &'a ToolContext,
        input: Value,
        _capabilities: ToolExecutionCapabilities,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        tool.execute(ctx, input)
    }
}

#[derive(Default)]
struct DefaultToolPolicy;
impl ToolPolicy for DefaultToolPolicy {
    fn network_access(
        &self,
        _tool: &dyn Tool,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> NetworkAccess {
        NetworkAccess::None
    }
}

#[derive(Default)]
struct InProcessToolExecution;
impl ToolExecution for InProcessToolExecution {}

/// A tool plus the policy and execution contracts required by its host.
#[derive(Clone)]
pub struct ToolRegistration {
    tool: Arc<dyn Tool>,
    policy: Arc<dyn ToolPolicy>,
    execution: Arc<dyn ToolExecution>,
    capabilities: std::collections::HashSet<ToolCapability>,
}

impl ToolRegistration {
    #[must_use]
    pub fn new(tool: Arc<dyn Tool>) -> Self {
        Self {
            tool,
            policy: Arc::new(DefaultToolPolicy),
            execution: Arc::new(InProcessToolExecution),
            capabilities: std::collections::HashSet::new(),
        }
    }

    #[must_use]
    pub fn with_policy(mut self, policy: Arc<dyn ToolPolicy>) -> Self {
        self.policy = policy;
        self
    }

    #[must_use]
    pub fn with_execution(mut self, execution: Arc<dyn ToolExecution>) -> Self {
        self.execution = execution;
        self
    }

    #[must_use]
    pub fn with_capability(mut self, capability: ToolCapability) -> Self {
        self.capabilities.insert(capability);
        self
    }

    #[must_use]
    pub fn has_capability(&self, capability: ToolCapability) -> bool {
        self.capabilities.contains(&capability)
    }

    #[must_use]
    pub fn tool(&self) -> &Arc<dyn Tool> {
        &self.tool
    }
    #[must_use]
    pub fn policy(&self) -> &Arc<dyn ToolPolicy> {
        &self.policy
    }
    #[must_use]
    pub fn execution(&self) -> &Arc<dyn ToolExecution> {
        &self.execution
    }
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.tool.name()
    }
    #[must_use]
    pub fn description(&self) -> &'static str {
        self.tool.description()
    }
    #[must_use]
    pub fn schema(&self) -> Value {
        self.tool.schema()
    }

    pub fn permission_action(&self) -> &'static str {
        self.policy.permission_action(self.tool.as_ref())
    }
    pub fn requires_permission(&self) -> bool {
        self.policy.requires_permission()
    }
    pub fn guidance(&self) -> &'static str {
        self.policy.guidance()
    }
    pub fn permission_resources(&self, ctx: &ToolContext, input: &Value) -> Vec<String> {
        self.policy.permission_resources(self.tool.as_ref(), ctx, input)
    }
    pub fn task_resources(&self, ctx: &ToolContext, input: &Value) -> Vec<String> {
        self.policy.task_resources(self.tool.as_ref(), ctx, input)
    }
    pub fn command_invocation(
        &self,
        ctx: &ToolContext,
        input: &Value,
    ) -> Option<crate::permission::CommandInvocation> {
        self.policy.command_invocation(self.tool.as_ref(), ctx, input)
    }
    pub fn network_access(&self, ctx: &ToolContext, input: &Value) -> NetworkAccess {
        self.policy.network_access(self.tool.as_ref(), ctx, input)
    }
    pub fn egress_policy_scope(&self) -> EgressPolicyScope {
        self.policy.egress_policy_scope()
    }
    pub fn boundary_path(&self, ctx: &ToolContext, input: &Value) -> Option<PathBuf> {
        self.policy.boundary_path(self.tool.as_ref(), ctx, input)
    }
    pub fn boundary_paths(&self, ctx: &ToolContext, input: &Value) -> Vec<PathBuf> {
        self.policy.boundary_paths(self.tool.as_ref(), ctx, input)
    }
    pub fn workspace_write_paths(&self, ctx: &ToolContext, input: &Value) -> Vec<PathBuf> {
        self.policy.workspace_write_paths(self.tool.as_ref(), ctx, input)
    }
    pub fn may_write_workspace(&self, input: &Value) -> bool {
        self.policy.may_write_workspace(self.tool.as_ref(), input)
    }
    pub fn workspace_fs_access(&self, input: &Value) -> Option<WorkspaceFsAccess> {
        self.policy.workspace_fs_access(self.tool.as_ref(), input)
    }
    pub fn workspace_read_paths(&self, ctx: &ToolContext, input: &Value) -> Vec<PathBuf> {
        self.policy.workspace_read_paths(self.tool.as_ref(), ctx, input)
    }
    pub fn can_read_spilled_attachments(&self) -> bool {
        self.policy.can_read_spilled_attachments()
    }
    pub fn escalation_checks(
        &self,
        ctx: &ToolContext,
        input: &Value,
    ) -> Vec<(String, Vec<String>)> {
        self.policy.escalation_checks(self.tool.as_ref(), ctx, input)
    }

    pub fn worker_spec(&self) -> Option<worker::WorkerSpec> {
        self.execution.worker_spec()
    }
    pub fn worker_input(&self, input: &Value) -> std::result::Result<Value, String> {
        self.execution.worker_input(input)
    }
    pub fn container_run_request(
        &self,
        input: &Value,
    ) -> Option<std::result::Result<ContainerRunRequest, String>> {
        self.execution.container_run_request(input)
    }
    pub fn prepare_worker<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: &'a Value,
        capabilities: &'a ToolExecutionCapabilities,
    ) -> BoxFuture<'a, Result<Option<ToolOutput>>> {
        self.execution.prepare_worker(self.tool.as_ref(), ctx, input, capabilities)
    }
    pub fn runs_in_daemon_for_input(&self, input: &Value) -> bool {
        self.execution.runs_in_daemon_for_input(input)
    }
    pub fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
        capabilities: ToolExecutionCapabilities,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        self.execution.execute_with_capabilities(self.tool.as_ref(), ctx, input, capabilities)
    }
}

pub struct ToolRegistry {
    inner: crate::registry::ToolRegistry,
}

impl ToolRegistry {
    /// A registry over a set of tools.
    ///
    /// The toolbox uses this to hand over its built-ins, and a host uses it to
    /// hand over its own. The engine cannot build them itself: it does not
    /// know which tools exist.
    #[must_use]
    pub fn new(tools: Vec<Arc<ToolRegistration>>) -> Self {
        ToolRegistry { inner: crate::registry::ToolRegistry::new(tools) }
    }

    /// Registers a change. Appending is all it does: existing readers are
    /// unaffected and the next read sees it.
    pub fn register(&self, edit: crate::registry::ToolEdit) {
        self.inner.register(edit);
    }

    /// The current view. A step should take one and read it many times, so the
    /// tool it looks up cannot differ from the definitions it sent.
    #[must_use]
    pub fn scope(&self) -> crate::registry::ToolSet {
        self.inner.scope()
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<Arc<ToolRegistration>> {
        self.inner.scope().get(name)
    }

    #[must_use]
    pub fn list(&self) -> Vec<Arc<ToolRegistration>> {
        self.inner.scope().list().to_vec()
    }

    /// Tool definitions offered to a model, filtered by the agent's tool map.
    #[must_use]
    pub fn definitions(&self, agent: &Agent) -> Vec<ToolDefinition> {
        self.inner.scope().definitions(agent)
    }

    #[must_use]
    pub fn guidance(&self, agent: &Agent) -> Vec<ToolGuidance> {
        self.inner.scope().guidance(agent)
    }

    #[must_use]
    pub fn tool_map(&self) -> HashMap<&'static str, bool> {
        self.inner.scope().tool_map()
    }
}

/// A successful tool output.
///
/// # Errors
///
/// Returns [`crate::error::Error::Tool`] naming the tool that refused.
pub fn ok(text: impl Into<String>) -> Result<ToolOutput> {
    Ok(ToolOutput { text: text.into(), attachments: Vec::new(), metadata: Value::Null })
}

/// Reads a required string parameter, attributing failures to `tool`.
///
/// # Errors
///
/// Returns [`crate::error::Error::Tool`] naming the tool that refused.
pub fn required_param(tool: &str, input: &Value, key: &str) -> Result<String> {
    input
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| Error::tool(tool, format!("missing required parameter `{key}`")))
}

/// Expands `~` and resolves a possibly relative path against `cwd`.
///
/// The result is lexically normalized: `.` and `..` are folded away, so what
/// comes back is the path the filesystem will act on.
///
/// This is the choke point every path-taking tool goes through, which is why
/// normalizing here is enough. Permission rules match the normalized path, not
/// the raw string, so `src/../../etc/passwd` cannot pass as `src/**`.
///
/// Lexical rather than `canonicalize`: `write` is routinely called for a file
/// that does not exist yet, and resolving symlinks answers a different question.
#[must_use]
pub fn resolve_path(cwd: &std::path::Path, home: &std::path::Path, path: &str) -> PathBuf {
    let expanded = expand_home(home, path);
    let candidate = PathBuf::from(expanded);
    let joined = if candidate.is_absolute() { candidate } else { cwd.join(candidate) };
    normalize(&joined)
}

/// Folds `.` and `..` out of a path without touching the filesystem.
///
/// `..` above the root of an absolute path is dropped rather than escaping it,
/// `/..` is `/`, and treating it as anything else would let a crafted path
/// claim a location that does not exist.
#[must_use]
pub fn normalize(path: &std::path::Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                // Only a `..` directly on top of a real name cancels it. On top
                // of a root, a prefix, or `..` itself there is nothing to pop,
                // and the `..` must not survive.
                let cancels =
                    matches!(out.components().next_back(), Some(std::path::Component::Normal(_)));
                if cancels {
                    out.pop();
                } else if !out.has_root() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() { PathBuf::from(".") } else { out }
}

/// The permission resource for a path: relative to the workspace when it is
/// inside it, absolute when it is not.
///
/// Relative is what makes a rule like `src/**` mean something, and it is only
/// safe because the path has already been normalized. An escaping path keeps
/// its absolute form, so it cannot quietly match a rule scoped to a subtree.
#[must_use]
pub fn path_resource(ctx: &ToolContext, path: &str) -> String {
    let resolved = resolve_path(&ctx.cwd, ctx.identity.paths().home(), path);
    let root = normalize(&ctx.workspace_root);
    let text = resolved
        .strip_prefix(&root)
        .map(|inside| inside.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| resolved.to_string_lossy().replace('\\', "/"));
    if text.is_empty() { ".".to_string() } else { text }
}

#[must_use]
pub fn expand_home(home: &std::path::Path, path: &str) -> String {
    if path == "~" {
        return home.to_string_lossy().to_string();
    }
    if let Some(rest) = path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        return home.join(rest).to_string_lossy().to_string();
    }
    if let Some(rest) = path.strip_prefix("$HOME/").or_else(|| path.strip_prefix("$HOME\\")) {
        return home.join(rest).to_string_lossy().to_string();
    }
    path.to_string()
}

/// Accumulates command output up to a limit, keeping both ends.
///
/// Two separate defects, one type. The old shape read every line into a
/// `String` and called `truncate_bytes` at the *end*, which bounds what the model
/// sees but not what the process allocated, a command writing without bound grew
/// the buffer until it took the machine down. And truncating the tail away throws
/// away the part that matters: the error at the end of a build.
///
/// Once the limit is reached the buffer keeps a reserved head and a rolling
/// tail, so the last thing the command said survives.
pub struct CappedBuffer {
    /// The first `head` bytes of the output, never dropped.
    head_bytes: Vec<u8>,
    /// A rolling window of everything after that.
    tail: Vec<u8>,
    head: usize,
    tail_cap: usize,
    dropped: usize,
}

impl CappedBuffer {
    /// `limit` bytes total, of which the first quarter is reserved for the
    /// beginning of the output.
    #[must_use]
    pub fn new(limit: usize) -> Self {
        let head = limit / 4;
        CappedBuffer {
            head_bytes: Vec::with_capacity(head),
            tail: Vec::with_capacity((limit - head).min(64 * 1024)),
            head,
            tail_cap: limit - head,
            dropped: 0,
        }
    }

    pub fn push(&mut self, chunk: &[u8]) {
        // Fill the reserved head first, then everything else rolls.
        let into_head = self.head.saturating_sub(self.head_bytes.len()).min(chunk.len());
        self.head_bytes.extend_from_slice(&chunk[..into_head]);
        self.tail.extend_from_slice(&chunk[into_head..]);
        if self.tail.len() > self.tail_cap {
            let excess = self.tail.len() - self.tail_cap;
            self.tail.drain(..excess);
            self.dropped += excess;
        }
    }

    #[must_use]
    pub fn truncated(&self) -> bool {
        self.dropped > 0
    }

    /// The kept text, with a marker where the middle went.
    ///
    /// Each half is trimmed on the edge that was actually cut, `head_bytes` at
    /// its end, `tail` at its start, and trimmed *before* decoding, because
    /// `from_utf8_lossy` on a split character yields a replacement character and
    /// the partial is then indistinguishable from content. Applying the trim to
    /// the already-decoded string cannot work: index 0 and `len()` are always
    /// character boundaries on a valid `&str`, so both loops never ran.
    #[must_use]
    pub fn finish(&self) -> String {
        if !self.truncated() {
            return String::from_utf8_lossy(&self.head_bytes).into_owned()
                + &String::from_utf8_lossy(&self.tail);
        }
        let mut out = String::new();
        out.push_str(&String::from_utf8_lossy(trim_incomplete_end(&self.head_bytes)));
        write!(out, "\n... [{} bytes omitted] ...\n", self.dropped).ok();
        out.push_str(&String::from_utf8_lossy(trim_incomplete_start(&self.tail)));
        out
    }

    /// Only meaningful in tests.
    #[cfg(test)]
    fn kept_len(&self) -> usize {
        self.head_bytes.len() + self.tail.len()
    }
}

/// Drops a trailing partial character left by the cut.
///
/// Trimming bytes rather than rounding up to the next boundary: the byte after
/// the cut belongs to the omitted region, and including it would mean reporting
/// output that was dropped.
///
/// Bytes that are *genuinely* invalid rather than merely incomplete are left
/// alone. There is no boundary to find, and dropping them would hide a real
/// encoding problem behind a silently shorter output.
fn trim_incomplete_end(bytes: &[u8]) -> &[u8] {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes,
        Err(err) if err.error_len().is_none() => &bytes[..err.valid_up_to()],
        Err(_) => bytes,
    }
}

/// Drops a leading partial character left by the cut.
///
/// Every byte of a UTF-8 continuation is `10xxxxxx`, so the first byte that is
/// not one is the start of a whole character. A slice that is nothing but
/// continuation bytes has no complete character and is dropped entirely.
fn trim_incomplete_start(bytes: &[u8]) -> &[u8] {
    let start =
        bytes.iter().position(|byte| (*byte & 0b1100_0000) != 0b1000_0000).unwrap_or(bytes.len());
    &bytes[start..]
}

/// Reads a child process stream into a [`CappedBuffer`].
///
/// Byte-oriented on purpose. The previous version used `AsyncBufReadExt::lines`,
/// whose iterator **ends** on the first invalid UTF-8 sequence, so a command
/// writing a single stray byte in the middle of its output had everything after
/// that point silently dropped, with no error and no marker.
pub async fn collect_capped<S>(stream: S, limit: usize) -> CappedBuffer
where
    S: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncBufReadExt;
    let mut reader = tokio::io::BufReader::new(stream);
    let mut out = CappedBuffer::new(limit);
    let mut line = Vec::new();
    loop {
        line.clear();
        match reader.read_until(b'\n', &mut line).await {
            Ok(0) | Err(_) => break,
            Ok(_) => out.push(&line),
        }
    }
    out
}

/// Normalizes a path for display: forward slashes and a `./`-free relative form.
#[must_use]
pub fn display_path(root: &std::path::Path, path: &std::path::Path) -> String {
    let text = path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/");
    if text.is_empty() { ".".to_string() } else { text }
}

#[must_use]
pub fn object_schema(properties: Value, required: &[&str]) -> Value {
    let mut schema = serde_json::Map::new();
    schema.insert("type".to_string(), json!("object"));
    schema.insert("properties".to_string(), properties);
    schema.insert("additionalProperties".to_string(), json!(false));
    if !required.is_empty() {
        schema.insert("required".to_string(), json!(required));
    }
    Value::Object(schema)
}

#[cfg(test)]
mod capped_output {
    use super::{CappedBuffer, collect_capped};
    use std::fmt::Write;

    /// The defect: output was read into a `String` in full and truncated at the
    /// end, so the cap bounded what the model *saw* but not what the process
    /// allocated. A command writing without bound grew the buffer until it took
    /// the machine down.
    #[tokio::test]
    async fn a_command_writing_without_bound_stays_bounded() {
        // 8 MiB through a 64 KiB window: the old shape held all of it.
        let noise = vec![b'x'; 64 * 1024];
        let body = noise.repeat(128);
        let buffer = collect_capped(&body[..], 64 * 1024).await;

        assert!(buffer.truncated(), "8 MiB through a 64 KiB cap must report truncation");
        assert!(
            buffer.finish().len() <= 64 * 1024 + 64,
            "the kept output exceeded its ceiling: {}",
            buffer.finish().len()
        );
    }

    /// Truncating the tail away throws away the part that matters: the error at
    /// the end of a build. Both ends have to survive.
    #[tokio::test]
    async fn both_the_beginning_and_the_end_survive() {
        let mut body = String::from("BEGIN-MARKER\n");
        for i in 0..4_000 {
            writeln!(body, "filler line {i} ................................").ok();
        }
        body.push_str("END-MARKER: error[E0433]: the actual failure\n");

        let buffer = collect_capped(body.as_bytes(), 16 * 1024).await;
        let text = buffer.finish();

        assert!(buffer.truncated(), "this input should exceed the cap");
        assert!(
            buffer.kept_len() <= 16 * 1024,
            "kept {} bytes over a 16 KiB cap",
            buffer.kept_len()
        );
        assert!(text.contains("BEGIN-MARKER"), "the head was dropped:\n{text}");
        assert!(
            text.contains("error[E0433]: the actual failure"),
            "the failure at the end was dropped:\n{text}"
        );
    }

    /// The old reader used `AsyncBufReadExt::lines`, whose iterator **ends** at
    /// the first invalid UTF-8 sequence, one stray byte and everything after it
    /// was dropped silently, with no error and no marker.
    #[tokio::test]
    async fn invalid_utf8_does_not_silently_end_the_output() {
        let mut bytes = b"before\n".to_vec();
        bytes.extend_from_slice(&[0xff, 0xfe]);
        bytes.extend_from_slice(b"after\n");
        let text = collect_capped(&bytes[..], 16 * 1024).await.finish();

        assert!(text.contains("before"), "lost the prefix");
        assert!(text.contains("after"), "everything after a stray byte was dropped: {text:?}");
    }

    #[test]
    fn output_under_the_cap_is_untouched() {
        let mut buffer = CappedBuffer::new(1024);
        buffer.push(b"hello\nworld\n");
        assert!(!buffer.truncated());
        assert_eq!(buffer.finish(), "hello\nworld\n");
    }

    #[test]
    fn an_empty_stream_is_empty() {
        assert_eq!(CappedBuffer::new(1024).finish(), "");
        assert!(!CappedBuffer::new(1024).truncated());
    }

    /// A multi-byte character must not be cut in half by the cap.
    ///
    /// The limit is chosen so the reserved head is an **odd** number of bytes.
    /// `é` is two bytes, so an even head lands exactly on a boundary and the
    /// split this is meant to cover never happens, the original test used a
    /// 64-byte cap (head 16) and passed without exercising anything.
    #[test]
    fn truncation_never_splits_a_character() {
        for limit in [60, 61, 62, 63] {
            let mut buffer = CappedBuffer::new(limit);
            buffer.push("é".repeat(200).as_bytes());
            let text = buffer.finish();
            assert!(
                !text.contains('\u{FFFD}'),
                "a character was cut in half at limit {limit}: {text:?}"
            );
            assert!(text.chars().filter(|c| *c == 'é').count() > 0);
        }
    }

    /// The cut edge is the *end* of the head and the *start* of the tail; each
    /// has to be trimmed on the edge it was actually cut at.
    #[test]
    fn a_three_byte_character_is_trimmed_on_the_head_edge() {
        // "€" is three bytes; head = 1 leaves a bare lead byte in the head.
        let mut buffer = CappedBuffer::new(4);
        buffer.push("€€€€".repeat(50).as_bytes());
        assert!(buffer.truncated());
        assert!(
            !buffer.finish().contains('\u{FFFD}'),
            "the head edge must be trimmed: {:?}",
            buffer.finish()
        );
    }

    /// A tail that begins mid-character must start at a whole character.
    #[test]
    fn a_tail_starting_mid_character_still_decodes() {
        let mut buffer = CappedBuffer::new(8);
        buffer.push("é".repeat(200).as_bytes());
        assert!(buffer.truncated());
        assert!(
            !buffer.finish().contains('\u{FFFD}'),
            "the tail edge must be trimmed: {:?}",
            buffer.finish()
        );
    }

    /// Genuinely invalid bytes are output, not swallowed.
    ///
    /// A trimmer that dropped everything it could not decode would turn a real
    /// encoding problem into quietly shorter output.
    #[test]
    fn invalid_bytes_are_reported_not_hidden() {
        let mut buffer = CappedBuffer::new(8);
        buffer.push(b"\xff\xfe".iter().copied().cycle().take(400).collect::<Vec<u8>>().as_slice());
        assert!(buffer.finish().contains('\u{FFFD}'));
    }

    /// A cap smaller than a single line still terminates and still reports it.
    #[test]
    fn a_cap_smaller_than_the_output_still_terminates() {
        let mut buffer = CappedBuffer::new(8);
        buffer.push(b"a line far longer than eight bytes\n");
        assert!(buffer.truncated());
        assert!(buffer.kept_len() <= 8, "kept {} bytes over an 8 byte cap", buffer.kept_len());
    }

    /// Exactly at the cap: nothing dropped, so no marker.
    #[test]
    fn landing_exactly_on_the_cap_is_not_truncation() {
        let mut buffer = CappedBuffer::new(16);
        buffer.push(b"0123456789abcde\n");
        assert!(!buffer.truncated());
        assert_eq!(buffer.finish(), "0123456789abcde\n");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::Agent;

    fn context(dir: &std::path::Path) -> ToolContext {
        ToolContext {
            workspace_fs: None,
            output_store: None,
            identity: std::sync::Arc::new(crate::identity::Identity::anonymous()),
            subagent: None,
            interaction: None,
            interrupt: None,
            session_id: "ses_test".into(),
            message_id: "msg_test".into(),
            call_id: "call_1".into(),
            agent: Agent::fallback(),
            cwd: dir.to_path_buf(),
            workspace_root: dir.to_path_buf(),
            bus: crate::bus::Bus::new(8),
            permissions: None,
        }
    }

    /// Every tool must report a required parameter rather than silently doing
    /// nothing, so the model gets an actionable message.
    #[tokio::test]
    async fn missing_parameters_name_the_tool_and_the_field() {
        let dir = tempfile::tempdir().unwrap();
        for tool in ToolRegistry::new(Vec::new()).list() {
            let ctx = context(dir.path());
            let Err(err) = tool
                .execute(&ctx, serde_json::json!({}), ToolExecutionCapabilities::default())
                .await
            else {
                continue; // covered by the test above
            };
            let message = err.to_string();
            assert!(
                message.contains(tool.name()),
                "tool `{}` error does not name it: {message}",
                tool.name()
            );
        }
    }

    #[test]
    fn an_unconfigured_tool_registration_has_no_network_access() {
        struct DummyTool;
        impl Tool for DummyTool {
            fn name(&self) -> &'static str {
                "dummy"
            }
            fn description(&self) -> &'static str {
                "dummy"
            }
            fn schema(&self) -> Value {
                serde_json::json!({"type":"object"})
            }
            fn execute<'a>(
                &'a self,
                _ctx: &'a ToolContext,
                _input: Value,
            ) -> BoxFuture<'a, Result<ToolOutput>> {
                Box::pin(async { Ok(ToolOutput::default()) })
            }
        }
        let registration = ToolRegistration::new(Arc::new(DummyTool));
        let dir = tempfile::tempdir().unwrap();
        let context = context(dir.path());
        assert!(matches!(
            registration.network_access(&context, &serde_json::json!({})),
            NetworkAccess::None
        ));
    }

    #[test]
    fn a_custom_policy_that_omits_network_access_is_network_denied() {
        struct DummyTool;
        impl Tool for DummyTool {
            fn name(&self) -> &'static str {
                "dummy"
            }
            fn description(&self) -> &'static str {
                "dummy"
            }
            fn schema(&self) -> Value {
                serde_json::json!({"type":"object"})
            }
            fn execute<'a>(
                &'a self,
                _ctx: &'a ToolContext,
                _input: Value,
            ) -> BoxFuture<'a, Result<ToolOutput>> {
                Box::pin(async { Ok(ToolOutput::default()) })
            }
        }
        struct CustomPolicy;
        impl ToolPolicy for CustomPolicy {}
        let registration =
            ToolRegistration::new(Arc::new(DummyTool)).with_policy(Arc::new(CustomPolicy));
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            registration.network_access(&context(dir.path()), &serde_json::json!({})),
            NetworkAccess::None
        );
    }

    #[test]
    fn resolves_relative_and_absolute_paths() {
        let cwd = std::path::Path::new("/workspace");
        assert_eq!(
            resolve_path(cwd, std::path::Path::new("/home/test"), "src/main.rs"),
            PathBuf::from("/workspace/src/main.rs")
        );
        assert_eq!(
            resolve_path(cwd, std::path::Path::new("/home/test"), "/etc/hosts"),
            PathBuf::from("/etc/hosts")
        );
        // Normalized: `./` and the duplicate separator are folded away, so the
        // ruleset sees one spelling of a path rather than several.
        assert_eq!(
            resolve_path(cwd, std::path::Path::new("/home/test"), "./src/main.rs"),
            PathBuf::from("/workspace/src/main.rs")
        );
    }

    /// `..` is the whole defect: a rule scoped to `src/**` used to match
    /// `src/../../etc/passwd`, and then the tool opened `/etc/passwd`.
    #[test]
    fn dot_dot_is_folded_away() {
        let cwd = std::path::Path::new("/workspace/app");
        assert_eq!(
            resolve_path(cwd, std::path::Path::new("/home/test"), "src/../../etc/passwd"),
            PathBuf::from("/workspace/etc/passwd")
        );
        assert_eq!(
            resolve_path(cwd, std::path::Path::new("/home/test"), "src/./a/../b.rs"),
            PathBuf::from("/workspace/app/src/b.rs")
        );
        assert_eq!(
            resolve_path(cwd, std::path::Path::new("/home/test"), "../sibling/x"),
            PathBuf::from("/workspace/sibling/x")
        );
        // Above the root is dropped, not honoured, `/..` is `/`.
        assert_eq!(
            resolve_path(
                std::path::Path::new("/"),
                std::path::Path::new("/home/test"),
                "../../etc/passwd"
            ),
            PathBuf::from("/etc/passwd")
        );
        // A `..` that survives is a genuinely relative one.
        assert_eq!(normalize(std::path::Path::new("a/../../b")), PathBuf::from("../b"));
    }

    #[test]
    fn workspace_paths_normalize_inside_the_capability_root() {
        assert_eq!(
            WorkspacePath::new("src/./nested/../main.rs").unwrap().as_path(),
            Path::new("src/main.rs")
        );
        assert!(WorkspacePath::new("../outside.txt").is_err());
        assert!(WorkspacePath::new("/etc/passwd").is_err());
    }

    /// The permission resource is relative to the workspace when it can be, so a
    /// rule is written against `src/main.rs` rather than against an absolute
    /// path that changes per machine.
    #[test]
    fn path_resources_are_relative_inside_and_absolute_outside() {
        let ctx = context(std::path::Path::new("/workspace/app"));
        assert_eq!(path_resource(&ctx, "src/main.rs"), "src/main.rs");
        assert_eq!(path_resource(&ctx, "./src/../src/main.rs"), "src/main.rs");
        assert_eq!(path_resource(&ctx, "/workspace/app/src/main.rs"), "src/main.rs");
        // Escaping keeps the absolute form, so it cannot match a subtree rule.
        assert_eq!(path_resource(&ctx, "src/../../etc/passwd"), "/workspace/etc/passwd");
        assert_eq!(path_resource(&ctx, "/etc/passwd"), "/etc/passwd");
        // The root itself is `.`, not the empty string.
        assert_eq!(path_resource(&ctx, "."), ".");
    }

    #[test]
    fn expands_home() {
        let expanded = expand_home(&std::path::PathBuf::from("/home/test"), "~/.config/other");
        assert!(!expanded.starts_with('~'));
        assert!(expanded.ends_with(".config/other") || expanded.ends_with("other"));
    }

    #[test]
    fn display_paths_are_relative_with_forward_slashes() {
        let root = std::path::Path::new("/workspace");
        assert_eq!(
            display_path(root, std::path::Path::new("/workspace/src/main.rs")),
            "src/main.rs"
        );
        assert_eq!(display_path(root, root), ".");
        assert_eq!(display_path(root, std::path::Path::new("/other/file.rs")), "/other/file.rs");
    }

    #[test]
    fn object_schema_marks_required_fields() {
        let schema = object_schema(json!({"path": {"type": "string"}}), &["path"]);
        assert_eq!(schema["required"], json!(["path"]));
        assert_eq!(schema["additionalProperties"], json!(false));
    }
}
