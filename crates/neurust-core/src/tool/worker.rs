//! Bounded, versioned envelopes for supervised tool workers.
//!
//! The envelope contains call input and explicit capability limits only. It
//! deliberately has no `ToolContext`, credentials, database or daemon paths,
//! session manager, or ambient environment. Workspace access is established by
//! the launcher; the optional origin path only lets the worker translate an
//! absolute symlink that points back into that mounted workspace. It grants no
//! host filesystem access and is never opened by the worker. Encoding this
//! protocol does not itself create a process or establish confinement.

use super::{NetworkDestination, ToolOutput};
use crate::permission::{NetworkScope, SandboxMode};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::{self, Write};

pub const PROTOCOL_VERSION: u16 = 9;
pub const MAX_REQUEST_FRAME_BYTES: usize = 1024 * 1024;
pub const MAX_RESPONSE_FRAME_BYTES: usize = 4 * 1024 * 1024;
const MAX_ID_BYTES: usize = 256;
const MAX_ERROR_BYTES: usize = 16 * 1024;
const MAX_WORKER_ID_BYTES: usize = 128;

/// Rights that the launcher established for this one worker call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceAccess {
    #[default]
    None,
    ReadOnly,
    ReadWrite,
    /// Read-only workspace view with write access restricted by the launcher
    /// to the one target named in a formatter request.
    TargetWrite,
}

/// Resource ceilings and explicit external capabilities for one call.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CapabilityManifest {
    pub workspace: WorkspaceAccess,
    /// Host-selected mode for the worker's semantic capability. The launcher
    /// maps it to reviewed controls and verifies its attestation.
    #[serde(default)]
    pub sandbox_mode: SandboxMode,
    /// Host-selected network scope for capabilities that use direct or
    /// brokered network access. Backends must verify the scope they establish.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network_scope: Option<NetworkScope>,
    /// Canonical host path used only to translate absolute symlinks back into
    /// the already-granted workspace root. It is never opened by the worker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_origin: Option<std::path::PathBuf>,
    /// Host-approved external targets mapped onto exact workspace-relative
    /// aliases by the launcher. Origins are used only to translate link text.
    #[serde(default)]
    pub external_workspace_roots: Vec<ExternalWorkspaceRoot>,
    /// Exact workspace-relative sensitive paths admitted by the host. Every
    /// other matching path is hidden by the launcher before worker code runs.
    pub sensitive_read_paths: Vec<std::path::PathBuf>,
    /// Host-approved writes through files with multiple hard links.
    pub allow_hardlink_writes: bool,
    /// Destinations already admitted for this exact tool call. The launcher
    /// still has to enforce resolved addresses and redirects at connection time.
    pub egress: Vec<NetworkDestination>,
    pub timeout_ms: u64,
    pub memory_bytes: u64,
    pub process_count: u32,
    pub output_bytes: u32,
}

/// A separately approved external target exposed through one workspace alias.
/// File roots authorize that exact file; directory roots authorize descendants.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExternalWorkspaceRoot {
    pub origin: std::path::PathBuf,
    pub alias: std::path::PathBuf,
    pub exact_file: bool,
}

/// Whether a workspace-relative path commonly holds credentials or private keys.
/// This is a conservative filename policy, not content detection.
#[must_use]
pub fn sensitive_workspace_path(path: &std::path::Path) -> bool {
    let components: Vec<String> = path
        .components()
        .filter_map(|component| match component {
            std::path::Component::Normal(name) => Some(name.to_string_lossy().to_ascii_lowercase()),
            _ => None,
        })
        .collect();
    if components.is_empty() {
        return false;
    }
    let basename = components.last().map(String::as_str).unwrap_or_default();
    if components.iter().any(|part| matches!(part.as_str(), ".ssh" | ".gnupg")) {
        return true;
    }
    if basename == ".env"
        || (basename.starts_with(".env.")
            && ![".env.example", ".env.sample", ".env.template"].contains(&basename))
        || matches!(
            basename,
            "id_rsa"
                | "id_ed25519"
                | "id_ecdsa"
                | "id_dsa"
                | "credentials"
                | "credentials.json"
                | "application_default_credentials.json"
                | "accesstokens.json"
                | "msal_token_cache.bin"
                | "auth.json"
                | ".netrc"
                | ".git-credentials"
                | ".npmrc"
                | ".pypirc"
                | ".pgpass"
                | ".my.cnf"
                | ".htpasswd"
        )
        || [".pem", ".key", ".p12", ".pfx"].iter().any(|suffix| basename.ends_with(suffix))
    {
        return true;
    }
    components.windows(2).any(|pair| {
        matches!(
            (pair[0].as_str(), pair[1].as_str()),
            (".aws", "credentials")
                | (".docker", "config.json")
                | (".config", "containers")
                | (".config", "hosts.yml")
                | (".config", "hosts.yaml")
                | (".kube", "config")
                | (".azure", "azureprofile.json")
                | (".azure", "accesstokens.json")
                | (".terraform", "credentials.tfrc.json")
        )
    }) || components.windows(3).any(|parts| match parts[0].as_str() {
        ".aws" => matches!(parts[1].as_str(), "cli" | "sso" | "login") && parts[2] == "cache",
        ".config" => match parts[1].as_str() {
            "containers" => parts[2] == "auth.json",
            "gcloud" => matches!(
                parts[2].as_str(),
                "application_default_credentials.json"
                    | "credentials.db"
                    | "access_tokens.db"
                    | "legacy_credentials"
            ),
            "gh" => matches!(parts[2].as_str(), "hosts.yml" | "hosts.yaml"),
            _ => false,
        },
        _ => false,
    })
}

/// Resolve a host path against its workspace before applying the sensitive-name policy.
#[must_use]
pub fn is_sensitive_workspace_file(
    workspace_root: &std::path::Path,
    path: &std::path::Path,
) -> bool {
    let root = workspace_root.canonicalize().unwrap_or_else(|_| super::normalize(workspace_root));
    let lexical_sensitive =
        super::normalize(path).strip_prefix(&root).is_ok_and(sensitive_workspace_path);
    let resolved = path.canonicalize().unwrap_or_else(|_| super::normalize(path));
    lexical_sensitive || resolved.strip_prefix(root).is_ok_and(sensitive_workspace_path)
}

/// Host-defined worker contract carried over the bounded worker protocol.
/// `id` selects an exact entry in the worker executable's compiled registry;
/// `config` contains only that entry's nonsecret, serialized settings.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerSpec {
    pub id: String,
    /// Host-defined policy key. Missing values fall back to `id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_capability: Option<String>,
    pub config: Value,
    pub workspace: WorkspaceAccess,
    pub default_resources: DefaultResourceLimits,
    pub default_timeout_ms: u64,
    pub max_timeout_ms: u64,
}

/// Per-tool defaults supplied by the host's tool implementation. Task policy
/// may select larger limits; administrator maxima are intersected afterward.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DefaultResourceLimits {
    pub memory_bytes: u64,
    pub process_count: u32,
    pub output_bytes: u32,
}

impl WorkerSpec {
    /// Build the host-specific part of a worker contract.
    #[must_use]
    pub fn new(
        id: impl Into<String>,
        config: Value,
        workspace: WorkspaceAccess,
        default_resources: DefaultResourceLimits,
        default_timeout_ms: u64,
        max_timeout_ms: u64,
    ) -> Self {
        Self {
            id: id.into(),
            sandbox_capability: None,
            config,
            workspace,
            default_resources,
            default_timeout_ms,
            max_timeout_ms,
        }
    }

    /// Assign the host-defined capability key used for sandbox policy lookup.
    #[must_use]
    pub fn with_sandbox_capability(mut self, capability: impl Into<String>) -> Self {
        self.sandbox_capability = Some(capability.into());
        self
    }

    /// Capability key used for policy selection.
    #[must_use]
    pub fn sandbox_capability(&self) -> &str {
        self.sandbox_capability.as_deref().unwrap_or(&self.id)
    }
}

/// Return existing workspace write targets whose link count makes a write
/// capable of changing data through another directory entry.
pub fn hardlinked_write_targets(
    tool: &super::ToolRegistration,
    context: &super::ToolContext,
    input: &Value,
) -> std::result::Result<Vec<std::path::PathBuf>, String> {
    hardlinked_write_targets_with_external_dirs(tool, context, input, &[])
}

/// Inspect workspace and explicitly admitted external directories for
/// multiply-linked files before a broad shell write grant is given.
pub fn hardlinked_write_targets_with_external_dirs(
    tool: &super::ToolRegistration,
    context: &super::ToolContext,
    input: &Value,
    external_dirs: &[std::path::PathBuf],
) -> std::result::Result<Vec<std::path::PathBuf>, String> {
    if tool.may_write_workspace(input) {
        return hardlinked_workspace_files_in_grants(&context.workspace_root, external_dirs);
    }
    let mut hardlinked = Vec::new();
    for path in tool.workspace_write_paths(context, input) {
        let metadata = match std::fs::metadata(&path) {
            Ok(metadata) if metadata.is_file() => metadata,
            Ok(_) => continue,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(format!("cannot inspect write target {}: {error}", path.display()));
            }
        };
        if filesystem_link_count(&path, &metadata).is_some_and(|count| count > 1)
            && !hardlinked.iter().any(|existing| existing == &path)
        {
            hardlinked.push(path);
        }
    }
    hardlinked.sort();
    Ok(hardlinked)
}

/// A hard-linked write target captured during permission admission.
///
/// Executors keep this host-side value and compare it with a fresh scan before
/// starting a writable worker. The identity catches replacement at the same
/// path after the user has approved the warning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardlinkWriteApproval {
    pub path: std::path::PathBuf,
    pub identity: HardlinkFileIdentity,
}

/// Filesystem identity and link count for one admitted hard-linked target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HardlinkFileIdentity {
    pub device: u64,
    pub inode: u64,
    pub link_count: u64,
}

/// Capture the paths and filesystem identities that a write-capable call may
/// modify. The returned values remain host-side and must not enter worker IPC.
pub fn hardlinked_write_approval_snapshot(
    tool: &super::ToolRegistration,
    context: &super::ToolContext,
    input: &Value,
    external_dirs: &[std::path::PathBuf],
) -> std::result::Result<Vec<HardlinkWriteApproval>, String> {
    let paths = hardlinked_write_targets_with_external_dirs(tool, context, input, external_dirs)?;
    paths
        .into_iter()
        .map(|path| {
            let metadata = std::fs::symlink_metadata(&path).map_err(|error| {
                format!("cannot recheck hard-linked write target {}: {error}", path.display())
            })?;
            if !metadata.is_file() {
                return Err(format!(
                    "hard-linked write target changed during permission admission: {}",
                    path.display()
                ));
            }
            let identity = hardlink_file_identity(&path, &metadata).ok_or_else(|| {
                format!("cannot verify hard-linked write target {}", path.display())
            })?;
            if identity.link_count <= 1 {
                return Err(format!(
                    "hard-linked write target changed during permission admission: {}",
                    path.display()
                ));
            }
            Ok(HardlinkWriteApproval { path, identity })
        })
        .collect()
}

fn hardlink_file_identity(
    path: &std::path::Path,
    metadata: &std::fs::Metadata,
) -> Option<HardlinkFileIdentity> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let _ = path;
        Some(HardlinkFileIdentity {
            device: metadata.dev(),
            inode: metadata.ino(),
            link_count: metadata.nlink(),
        })
    }
    #[cfg(windows)]
    {
        let _ = metadata;
        windows_file_identity(path)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (path, metadata);
        None
    }
}

fn hardlinked_workspace_files_in_grants(
    workspace_root: &std::path::Path,
    external_dirs: &[std::path::PathBuf],
) -> std::result::Result<Vec<std::path::PathBuf>, String> {
    let workspace = workspace_root
        .canonicalize()
        .map_err(|error| format!("cannot resolve workspace for hard-link scan: {error}"))?;
    let mut hardlinked = hardlinked_workspace_files(&workspace)?;
    for external in external_dirs {
        let path = external.canonicalize().map_err(|error| {
            format!("cannot resolve admitted external directory {}: {error}", external.display())
        })?;
        if path.starts_with(&workspace) {
            continue;
        }
        if path.is_dir() {
            hardlinked.extend(hardlinked_workspace_files(&path)?);
        } else if path.is_file() {
            let metadata = std::fs::metadata(&path).map_err(|error| {
                format!("cannot inspect admitted external file {}: {error}", path.display())
            })?;
            match filesystem_link_count(&path, &metadata) {
                Some(count) if count > 1 => hardlinked.push(path),
                Some(_) => {}
                None => {
                    return Err(format!(
                        "cannot verify hard-link count for admitted external file {}",
                        path.display()
                    ));
                }
            }
        } else {
            return Err(format!(
                "admitted external target is no longer a regular file or directory: {}",
                path.display()
            ));
        }
    }
    hardlinked.sort();
    hardlinked.dedup();
    Ok(hardlinked)
}

fn hardlinked_workspace_files(
    workspace: &std::path::Path,
) -> std::result::Result<Vec<std::path::PathBuf>, String> {
    const MAX_ENTRIES: usize = 250_000;
    const MAX_DEPTH: usize = 128;
    let root = workspace
        .canonicalize()
        .map_err(|error| format!("cannot resolve workspace for hard-link scan: {error}"))?;
    let mut stack = vec![(root.clone(), 0usize)];
    let mut visited = 0usize;
    let mut hardlinked = Vec::new();
    while let Some((directory, depth)) = stack.pop() {
        if depth > MAX_DEPTH {
            return Err(format!("workspace hard-link scan exceeds {MAX_DEPTH} directory levels"));
        }
        let entries = std::fs::read_dir(&directory).map_err(|error| {
            format!("cannot inspect workspace directory {}: {error}", directory.display())
        })?;
        for entry in entries {
            let entry = entry.map_err(|error| {
                format!("cannot inspect workspace entry in {}: {error}", directory.display())
            })?;
            visited = visited.saturating_add(1);
            if visited > MAX_ENTRIES {
                return Err(format!("workspace hard-link scan exceeds {MAX_ENTRIES} entries"));
            }
            let path = entry.path();
            let metadata = std::fs::symlink_metadata(&path).map_err(|error| {
                format!("cannot inspect workspace entry {}: {error}", path.display())
            })?;
            if metadata.file_type().is_symlink() {
                continue;
            }
            if metadata.is_dir() {
                stack.push((path, depth + 1));
                continue;
            }
            if metadata.is_file() {
                match filesystem_link_count(&path, &metadata) {
                    Some(count) if count > 1 => hardlinked.push(path),
                    Some(_) => {}
                    None => {
                        return Err(format!(
                            "cannot verify hard-link count for workspace file {}",
                            path.display()
                        ));
                    }
                }
            }
        }
    }
    hardlinked.sort();
    Ok(hardlinked)
}

fn filesystem_link_count(path: &std::path::Path, metadata: &std::fs::Metadata) -> Option<u64> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let _ = path;
        Some(metadata.nlink())
    }
    #[cfg(windows)]
    {
        let _ = metadata;
        windows_file_identity(path).map(|identity| identity.link_count)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (path, metadata);
        None
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn windows_file_identity(path: &std::path::Path) -> Option<HardlinkFileIdentity> {
    use std::os::windows::fs::OpenOptionsExt;
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time_low: u32,
        creation_time_high: u32,
        last_access_time_low: u32,
        last_access_time_high: u32,
        last_write_time_low: u32,
        last_write_time_high: u32,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    #[link(name = "Kernel32")]
    unsafe extern "system" {
        fn GetFileInformationByHandle(
            file: *mut std::ffi::c_void,
            information: *mut ByHandleFileInformation,
        ) -> i32;
    }

    const FILE_READ_ATTRIBUTES: u32 = 0x0080;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let file = std::fs::OpenOptions::new()
        .access_mode(FILE_READ_ATTRIBUTES)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .ok()?;
    let mut information = ByHandleFileInformation {
        file_attributes: 0,
        creation_time_low: 0,
        creation_time_high: 0,
        last_access_time_low: 0,
        last_access_time_high: 0,
        last_write_time_low: 0,
        last_write_time_high: 0,
        volume_serial_number: 0,
        file_size_high: 0,
        file_size_low: 0,
        number_of_links: 0,
        file_index_high: 0,
        file_index_low: 0,
    };
    // SAFETY: the handle comes from a live File and the output points to a
    // fully initialized, correctly laid out BY_HANDLE_FILE_INFORMATION value.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut information) } == 0 {
        return None;
    }
    Some(HardlinkFileIdentity {
        device: u64::from(information.volume_serial_number),
        inode: (u64::from(information.file_index_high) << 32)
            | u64::from(information.file_index_low),
        link_count: u64::from(information.number_of_links),
    })
}

/// One allowlisted tool invocation sent over a private worker channel.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerRequest {
    pub protocol: u16,
    pub execution_id: String,
    pub fence_generation: u64,
    /// Opaque session scope assigned by the host. This is execution metadata,
    /// never a value selected by model tool input.
    pub session_id: String,
    pub call_id: String,
    /// The worker selects only from its compiled registry by this exact id.
    pub tool: WorkerSpec,
    pub input: Value,
    pub policy_generation: u64,
    pub capabilities: CapabilityManifest,
}

/// Why a worker failed before returning a tool result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerFailureKind {
    Setup,
    Tool,
    Cancelled,
    TimedOut,
    Protocol,
}

/// Exactly one terminal worker result. The daemon remains responsible for
/// validating the output, recording it, and publishing session events.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkerOutcome {
    Completed { output: ToolOutput },
    Failed { kind: WorkerFailureKind, message: String },
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorkerResponse {
    pub protocol: u16,
    pub execution_id: String,
    pub fence_generation: u64,
    pub call_id: String,
    pub outcome: WorkerOutcome,
}

/// Immutable configuration for one sandboxed MCP service process.
///
/// The daemon repeats this value with each RPC so the persistent worker can
/// reject a mid-lifetime configuration swap. Paths are interpreted inside the
/// selected backend's namespace; the host backend must verify that they resolve
/// only to resources admitted by the launch capability.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerSpec {
    pub server_id: String,
    pub command: Vec<String>,
    pub cwd: Option<String>,
    pub environment: std::collections::HashMap<String, String>,
    pub workspace: WorkspaceAccess,
    pub memory_bytes: u64,
    pub process_count: u32,
    pub timeout_ms: u64,
}

/// Per-call broker identity installed around one MCP `tools/call` request.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct McpCallScope {
    pub session_id: String,
    pub execution_id: String,
    pub fence_generation: u64,
    pub call_id: String,
    pub tool: String,
    pub egress: Vec<NetworkDestination>,
    pub timeout_ms: u64,
    pub output_bytes: u32,
}

/// One MCP JSON-RPC request sent to a persistent sandbox service worker.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct McpWorkerRequest {
    pub protocol: u16,
    pub request_id: u64,
    pub method: String,
    pub params: Option<Value>,
    pub server: McpServerSpec,
    pub call: McpCallScope,
}

/// Result of one request sent to a persistent MCP service worker.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(tag = "status", rename_all = "snake_case", deny_unknown_fields)]
pub enum McpWorkerOutcome {
    Completed { result: Value },
    Failed { message: String },
}

/// One terminal response from a persistent MCP service worker.
#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct McpWorkerResponse {
    pub protocol: u16,
    pub request_id: u64,
    pub outcome: McpWorkerOutcome,
}

/// Opens one TCP stream through the daemon-owned egress broker.
///
/// The worker never resolves or connects to this destination itself. The host
/// checks the exact tool grant, resolves the hostname, and returns a private
/// byte stream only after the destination passes policy.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EgressOpenRequest {
    pub protocol: u16,
    pub execution_id: String,
    pub fence_generation: u64,
    pub request_id: String,
    pub destination: NetworkDestination,
}

/// The broker's decision for one stream open. A denial intentionally carries
/// no DNS or host-network detail back into the worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EgressOpenStatus {
    Connected,
    Denied,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EgressOpenResponse {
    pub protocol: u16,
    pub execution_id: String,
    pub fence_generation: u64,
    pub request_id: String,
    pub status: EgressOpenStatus,
}

pub fn serialize_request(request: &WorkerRequest) -> Result<Vec<u8>, String> {
    validate_request(request)?;
    encode_frame(request, MAX_REQUEST_FRAME_BYTES)
}

pub fn deserialize_request(bytes: &[u8]) -> Result<WorkerRequest, String> {
    let request: WorkerRequest = decode_frame(bytes, MAX_REQUEST_FRAME_BYTES)?;
    validate_request(&request)?;
    Ok(request)
}

pub fn serialize_response(response: &WorkerResponse) -> Result<Vec<u8>, String> {
    validate_response(response)?;
    encode_frame(response, MAX_RESPONSE_FRAME_BYTES)
}

pub fn deserialize_response(bytes: &[u8]) -> Result<WorkerResponse, String> {
    let response: WorkerResponse = decode_frame(bytes, MAX_RESPONSE_FRAME_BYTES)?;
    validate_response(&response)?;
    Ok(response)
}

pub fn serialize_mcp_request(request: &McpWorkerRequest) -> Result<Vec<u8>, String> {
    validate_mcp_request(request)?;
    encode_frame(request, MAX_REQUEST_FRAME_BYTES)
}

pub fn deserialize_mcp_request(bytes: &[u8]) -> Result<McpWorkerRequest, String> {
    let request: McpWorkerRequest = decode_frame(bytes, MAX_REQUEST_FRAME_BYTES)?;
    validate_mcp_request(&request)?;
    Ok(request)
}

pub fn serialize_mcp_response(response: &McpWorkerResponse) -> Result<Vec<u8>, String> {
    validate_mcp_response(response)?;
    encode_frame(response, MAX_RESPONSE_FRAME_BYTES)
}

pub fn deserialize_mcp_response(bytes: &[u8]) -> Result<McpWorkerResponse, String> {
    let response: McpWorkerResponse = decode_frame(bytes, MAX_RESPONSE_FRAME_BYTES)?;
    validate_mcp_response(&response)?;
    Ok(response)
}

pub fn serialize_egress_open(request: &EgressOpenRequest) -> Result<Vec<u8>, String> {
    validate_egress_open(request)?;
    encode_frame(request, 16 * 1024)
}

pub fn deserialize_egress_open(bytes: &[u8]) -> Result<EgressOpenRequest, String> {
    let request: EgressOpenRequest = decode_frame(bytes, 16 * 1024)?;
    validate_egress_open(&request)?;
    Ok(request)
}

pub fn serialize_egress_open_response(
    request: &EgressOpenRequest,
    response: &EgressOpenResponse,
) -> Result<Vec<u8>, String> {
    validate_egress_open_response(request, response)?;
    encode_frame(response, 16 * 1024)
}

pub fn deserialize_egress_open_response(
    request: &EgressOpenRequest,
    bytes: &[u8],
) -> Result<EgressOpenResponse, String> {
    let response: EgressOpenResponse = decode_frame(bytes, 16 * 1024)?;
    validate_egress_open_response(request, &response)?;
    Ok(response)
}

/// Ensure the reply belongs to the outstanding request, not another or stale
/// execution on a reused channel.
pub fn validate_reply(request: &WorkerRequest, response: &WorkerResponse) -> Result<(), String> {
    validate_reply_with_limit(request, response, request.capabilities.output_bytes)
}

pub(crate) fn validate_reply_with_limit(
    request: &WorkerRequest,
    response: &WorkerResponse,
    output_limit: u32,
) -> Result<(), String> {
    validate_response(response)?;
    if request.protocol != response.protocol
        || request.execution_id != response.execution_id
        || request.fence_generation != response.fence_generation
        || request.call_id != response.call_id
    {
        return Err("worker response does not match the outstanding execution".to_owned());
    }
    encode_frame(response, MAX_RESPONSE_FRAME_BYTES)
        .map_err(|_| "worker response exceeds the protocol frame limit".to_owned())?;
    if let WorkerOutcome::Completed { output } = &response.outcome {
        let output_limit = (output_limit as usize).min(MAX_RESPONSE_FRAME_BYTES);
        serialize_limited(output, output_limit)
            .map_err(|_| "worker output exceeds the admitted call limit".to_owned())?;
    }
    Ok(())
}

fn validate_request(request: &WorkerRequest) -> Result<(), String> {
    if request.protocol != PROTOCOL_VERSION {
        return Err(format!("unsupported worker protocol version {}", request.protocol));
    }
    validate_identifier("execution id", &request.execution_id)?;
    validate_identifier("session id", &request.session_id)?;
    validate_identifier("call id", &request.call_id)?;
    validate_worker_id(&request.tool.id)?;
    if request.capabilities.workspace != request.tool.workspace {
        return Err("worker workspace rights do not match the declared worker contract".to_owned());
    }
    if !(1_000..=86_400_000).contains(&request.tool.default_timeout_ms)
        || !(request.tool.default_timeout_ms..=86_400_000).contains(&request.tool.max_timeout_ms)
        || !(16 * 1024 * 1024..=16 * 1024 * 1024 * 1024)
            .contains(&request.tool.default_resources.memory_bytes)
        || !(1..=256).contains(&request.tool.default_resources.process_count)
        || !(1..=16 * 1024 * 1024).contains(&request.tool.default_resources.output_bytes)
    {
        return Err("worker contract defaults are outside supported bounds".to_owned());
    }
    if request.capabilities.external_workspace_roots.len() > 32
        || request.capabilities.external_workspace_roots.iter().any(|root| {
            !root.origin.is_absolute()
                || root.origin.components().any(|part| {
                    !matches!(part, std::path::Component::RootDir | std::path::Component::Normal(_))
                })
                || root.alias.as_os_str().is_empty()
                || root.alias.is_absolute()
                || root
                    .alias
                    .components()
                    .any(|part| !matches!(part, std::path::Component::Normal(_)))
        })
    {
        return Err(
            "external workspace roots must be bounded normalized host paths and workspace aliases"
                .into(),
        );
    }
    if request.capabilities.workspace == WorkspaceAccess::None
        && !request.capabilities.external_workspace_roots.is_empty()
    {
        return Err("external workspace roots require workspace access".into());
    }
    for (index, root) in request.capabilities.external_workspace_roots.iter().enumerate() {
        if request.capabilities.external_workspace_roots[..index]
            .iter()
            .any(|other| other.alias == root.alias)
        {
            return Err("external workspace aliases must be unique".into());
        }
    }
    if request.capabilities.sensitive_read_paths.len() > 2
        || request.capabilities.sensitive_read_paths.iter().any(|path| {
            path.as_os_str().is_empty()
                || path.is_absolute()
                || path
                    .components()
                    .any(|component| !matches!(component, std::path::Component::Normal(_)))
        })
    {
        return Err("sensitive workspace grants must be exact normalized relative paths".into());
    }
    if !(1_000..=86_400_000).contains(&request.capabilities.timeout_ms)
        || !(16 * 1024 * 1024..=16 * 1024 * 1024 * 1024)
            .contains(&request.capabilities.memory_bytes)
        || !(1..=256).contains(&request.capabilities.process_count)
        || !(1..=16 * 1024 * 1024).contains(&request.capabilities.output_bytes)
    {
        return Err("worker resource limits are outside supported bounds".to_owned());
    }
    for destination in &request.capabilities.egress {
        if destination.host.is_empty() || destination.port == 0 {
            return Err("worker egress destinations require a host and nonzero port".to_owned());
        }
    }
    Ok(())
}

fn validate_worker_id(id: &str) -> Result<(), String> {
    if id.is_empty()
        || id.len() > MAX_WORKER_ID_BYTES
        || id.split('.').any(|part| {
            part.is_empty()
                || !part.bytes().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || byte == b'_'
                        || byte == b'-'
                })
        })
    {
        return Err("worker id must be a bounded, lowercase dotted identifier".to_owned());
    }
    Ok(())
}

fn validate_mcp_request(request: &McpWorkerRequest) -> Result<(), String> {
    if request.protocol != PROTOCOL_VERSION {
        return Err(format!("unsupported MCP worker protocol version {}", request.protocol));
    }
    if request.request_id == 0 {
        return Err("MCP worker request id must be nonzero".to_owned());
    }
    validate_identifier("MCP method", &request.method)?;
    validate_mcp_server_spec(&request.server)?;
    let call = &request.call;
    validate_identifier("session id", &call.session_id)?;
    validate_identifier("execution id", &call.execution_id)?;
    validate_identifier("call id", &call.call_id)?;
    validate_identifier("tool id", &call.tool)?;
    if call.fence_generation == 0
        || !(1_000..=86_400_000).contains(&call.timeout_ms)
        || call.output_bytes == 0
    {
        return Err("MCP call scope has an invalid fence or resource limit".to_owned());
    }
    for destination in &call.egress {
        validate_destination(destination)?;
    }
    if !matches!(
        request.method.as_str(),
        "initialize"
            | "tools/list"
            | "tools/call"
            | "resources/list"
            | "resources/read"
            | "prompts/list"
            | "prompts/get"
    ) {
        return Err(format!("MCP method `{}` is not admitted", request.method));
    }
    if matches!(request.method.as_str(), "initialize" | "tools/list") && !call.egress.is_empty() {
        return Err("MCP bootstrap methods cannot carry egress authority".to_owned());
    }
    if matches!(
        request.method.as_str(),
        "tools/call" | "resources/list" | "resources/read" | "prompts/list" | "prompts/get"
    ) && (call.call_id.starts_with("mcp_internal_") || call.tool == "mcp.bootstrap")
    {
        return Err("MCP operations require an admitted call context".to_owned());
    }
    Ok(())
}

pub fn validate_mcp_server_spec(server: &McpServerSpec) -> Result<(), String> {
    validate_identifier("MCP server id", &server.server_id)?;
    if server.command.is_empty() {
        return Err("MCP server command must contain an executable".to_owned());
    }
    if server.command.len() > 64
        || server
            .command
            .iter()
            .any(|arg| arg.is_empty() || arg.len() > 4096 || arg.chars().any(char::is_control))
    {
        return Err("MCP server command arguments are invalid".to_owned());
    }
    if server.environment.len() > 128 {
        return Err("MCP server environment has too many entries".to_owned());
    }
    for (key, value) in &server.environment {
        let reserved = [
            "ALL_PROXY",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "NO_PROXY",
            "PATH",
            "HOME",
            "TMPDIR",
            "LD_PRELOAD",
            "LD_LIBRARY_PATH",
            "API_KEY",
            "TOKEN",
            "PASSWORD",
            "SECRET",
            "CREDENTIAL",
        ];
        if key.is_empty()
            || key.len() > 128
            || !key.chars().all(|character| character.is_ascii_alphanumeric() || character == '_')
            || reserved.iter().any(|reserved| key.eq_ignore_ascii_case(reserved))
            || ["API_KEY", "TOKEN", "PASSWORD", "SECRET", "CREDENTIAL"]
                .iter()
                .any(|marker| key.to_ascii_uppercase().contains(marker))
            || value.len() > 4096
            || value.contains('\0')
        {
            return Err(format!("MCP server environment key `{key}` is invalid or reserved"));
        }
    }
    if server
        .cwd
        .as_ref()
        .is_some_and(|cwd| cwd.is_empty() || cwd.len() > 4096 || cwd.chars().any(char::is_control))
    {
        return Err("MCP server working directory is invalid".to_owned());
    }
    if !(16 * 1024 * 1024..=16 * 1024 * 1024 * 1024).contains(&server.memory_bytes)
        || !(1..=256).contains(&server.process_count)
        || !(1_000..=86_400_000).contains(&server.timeout_ms)
    {
        return Err("MCP server resource limits are outside supported bounds".to_owned());
    }
    Ok(())
}

fn validate_mcp_response(response: &McpWorkerResponse) -> Result<(), String> {
    if response.protocol != PROTOCOL_VERSION {
        return Err(format!("unsupported MCP worker protocol version {}", response.protocol));
    }
    if response.request_id == 0 {
        return Err("MCP worker response id must be nonzero".to_owned());
    }
    if let McpWorkerOutcome::Failed { message } = &response.outcome
        && message.len() > MAX_ERROR_BYTES
    {
        return Err("MCP worker error exceeds the protocol limit".to_owned());
    }
    Ok(())
}

pub fn validate_mcp_reply(
    request: &McpWorkerRequest,
    response: &McpWorkerResponse,
) -> Result<(), String> {
    validate_mcp_reply_with_limit(request, response, request.call.output_bytes)
}

pub(crate) fn validate_mcp_reply_with_limit(
    request: &McpWorkerRequest,
    response: &McpWorkerResponse,
    output_limit: u32,
) -> Result<(), String> {
    if request.protocol != response.protocol || request.request_id != response.request_id {
        return Err("MCP worker response does not match the outstanding request".to_owned());
    }
    validate_mcp_response(response)?;
    encode_frame(response, MAX_RESPONSE_FRAME_BYTES)
        .map_err(|_| "MCP worker response exceeds the protocol frame limit".to_owned())?;
    match &response.outcome {
        McpWorkerOutcome::Completed { result } => {
            let output_limit = (output_limit as usize).min(MAX_RESPONSE_FRAME_BYTES);
            serialize_limited(result, output_limit)
                .map_err(|_| "MCP worker output exceeds the admitted call limit".to_owned())?;
        }
        McpWorkerOutcome::Failed { message } if message.len() > output_limit as usize => {
            return Err("MCP worker output exceeds the admitted call limit".to_owned());
        }
        McpWorkerOutcome::Failed { .. } => {}
    }
    Ok(())
}

fn validate_response(response: &WorkerResponse) -> Result<(), String> {
    if response.protocol != PROTOCOL_VERSION {
        return Err(format!("unsupported worker protocol version {}", response.protocol));
    }
    validate_identifier("execution id", &response.execution_id)?;
    validate_identifier("call id", &response.call_id)?;
    if let WorkerOutcome::Failed { message, .. } = &response.outcome
        && message.len() > MAX_ERROR_BYTES
    {
        return Err("worker error message exceeds the protocol limit".to_owned());
    }
    Ok(())
}

fn validate_egress_open(request: &EgressOpenRequest) -> Result<(), String> {
    if request.protocol != PROTOCOL_VERSION {
        return Err(format!("unsupported egress broker protocol version {}", request.protocol));
    }
    validate_identifier("execution id", &request.execution_id)?;
    validate_identifier("egress request id", &request.request_id)?;
    validate_destination(&request.destination)
}

fn validate_egress_open_response(
    request: &EgressOpenRequest,
    response: &EgressOpenResponse,
) -> Result<(), String> {
    if response.protocol != PROTOCOL_VERSION
        || request.execution_id != response.execution_id
        || request.fence_generation != response.fence_generation
        || request.request_id != response.request_id
    {
        return Err("egress broker response does not match the outstanding request".to_owned());
    }
    Ok(())
}

fn validate_destination(destination: &NetworkDestination) -> Result<(), String> {
    if destination.host.is_empty()
        || destination.host.len() > 253
        || destination.host.chars().any(char::is_control)
        || destination.host.chars().any(char::is_whitespace)
        || destination.port == 0
    {
        return Err("egress destination requires a valid host and nonzero port".to_owned());
    }
    Ok(())
}

fn validate_identifier(label: &str, value: &str) -> Result<(), String> {
    if value.is_empty() || value.len() > MAX_ID_BYTES {
        return Err(format!("worker {label} is empty or too long"));
    }
    Ok(())
}

fn encode_frame<T: Serialize>(value: &T, limit: usize) -> Result<Vec<u8>, String> {
    let body = serialize_limited(value, limit)?;
    if body.is_empty() {
        return Err(format!("worker frame exceeds the {limit}-byte limit"));
    }
    Ok(body)
}

fn serialize_limited<T: Serialize>(value: &T, limit: usize) -> Result<Vec<u8>, String> {
    let mut body = LimitedBuffer::new(limit);
    if let Err(error) = serde_json::to_writer(&mut body, value) {
        if body.exceeded {
            return Err(format!("serialized worker value exceeds the {limit}-byte limit"));
        }
        return Err(format!("cannot encode worker frame: {error}"));
    }
    Ok(body.bytes)
}

struct LimitedBuffer {
    bytes: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl LimitedBuffer {
    fn new(limit: usize) -> Self {
        Self { bytes: Vec::with_capacity(limit), limit, exceeded: false }
    }
}

impl Write for LimitedBuffer {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.limit.saturating_sub(self.bytes.len()) {
            self.exceeded = true;
            return Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "serialized worker value exceeds its byte limit",
            ));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn decode_frame<T: DeserializeOwned>(bytes: &[u8], limit: usize) -> Result<T, String> {
    if bytes.is_empty() || bytes.len() > limit {
        return Err(format!("worker frame length is invalid or exceeds {limit} bytes"));
    }
    serde_json::from_slice(bytes).map_err(|error| format!("invalid worker frame: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> WorkerRequest {
        WorkerRequest {
            protocol: PROTOCOL_VERSION,
            execution_id: "exec_01".into(),
            fence_generation: 7,
            session_id: "ses_01".into(),
            call_id: "call_01".into(),
            tool: WorkerSpec::new(
                "example.webfetch",
                serde_json::json!({"user_agent": "agent-test/1"}),
                WorkspaceAccess::None,
                DefaultResourceLimits {
                    memory_bytes: 256 * 1024 * 1024,
                    process_count: 1,
                    output_bytes: 256 * 1024,
                },
                30_000,
                120_000,
            ),
            input: serde_json::json!({"url": "https://docs.example.test/"}),
            policy_generation: 3,
            capabilities: CapabilityManifest {
                workspace: WorkspaceAccess::None,
                sandbox_mode: crate::permission::SandboxMode::Secure,
                network_scope: None,
                workspace_origin: None,
                external_workspace_roots: Vec::new(),
                sensitive_read_paths: Vec::new(),
                allow_hardlink_writes: false,
                egress: vec![NetworkDestination { host: "docs.example.test".into(), port: 443 }],
                timeout_ms: 30_000,
                memory_bytes: 256 * 1024 * 1024,
                process_count: 1,
                output_bytes: 256 * 1024,
            },
        }
    }

    fn mcp_request() -> McpWorkerRequest {
        McpWorkerRequest {
            protocol: PROTOCOL_VERSION,
            request_id: 1,
            method: "tools/call".into(),
            params: Some(serde_json::json!({"name": "search", "arguments": {}})),
            server: McpServerSpec {
                server_id: "docs".into(),
                command: vec!["/host/runtime/mcp-server".into()],
                cwd: None,
                environment: std::collections::HashMap::new(),
                workspace: WorkspaceAccess::None,
                memory_bytes: 512 * 1024 * 1024,
                process_count: 16,
                timeout_ms: 30_000,
            },
            call: McpCallScope {
                session_id: "session_1".into(),
                execution_id: "exec_1".into(),
                fence_generation: 3,
                call_id: "call_1".into(),
                tool: "mcp.docs.search".into(),
                egress: vec![NetworkDestination { host: "docs.example.test".into(), port: 443 }],
                timeout_ms: 10_000,
                output_bytes: 256 * 1024,
            },
        }
    }

    #[test]
    fn mcp_worker_envelope_round_trips_and_requires_call_fences() {
        let request = mcp_request();
        let encoded = serialize_mcp_request(&request).expect("valid MCP worker request");
        assert_eq!(deserialize_mcp_request(&encoded).expect("decode request"), request);

        let mut invalid = request;
        invalid.call.fence_generation = 0;
        assert!(serialize_mcp_request(&invalid).is_err());
    }

    #[test]
    fn mcp_resource_and_prompt_methods_require_a_fenced_call() {
        for method in ["resources/list", "resources/read", "prompts/list", "prompts/get"] {
            let mut request = mcp_request();
            request.method = method.to_owned();
            request.call.call_id = "call_2".into();
            request.call.tool = format!("mcp.docs.{}", method.replace('/', "."));
            assert!(serialize_mcp_request(&request).is_ok(), "{method} should be admitted");
        }

        let mut request = mcp_request();
        request.method = "resources/subscribe".into();
        assert!(serialize_mcp_request(&request).is_err(), "unimplemented MCP methods stay denied");
    }

    #[test]
    fn mcp_worker_reply_must_match_request_and_output_limit() {
        let request = mcp_request();
        let response = McpWorkerResponse {
            protocol: PROTOCOL_VERSION,
            request_id: request.request_id,
            outcome: McpWorkerOutcome::Completed {
                result: serde_json::json!({"content": "bounded"}),
            },
        };
        assert!(validate_mcp_reply(&request, &response).is_ok());

        let mut oversized = request.clone();
        oversized.call.output_bytes = 4;
        assert!(
            validate_mcp_reply(&oversized, &response)
                .unwrap_err()
                .contains("output exceeds the admitted call limit")
        );

        let mut exact_limit = request.clone();
        let McpWorkerOutcome::Completed { result } = &response.outcome else {
            unreachable!();
        };
        exact_limit.call.output_bytes =
            serde_json::to_vec(result).expect("result serializes").len() as u32;
        assert!(validate_mcp_reply(&exact_limit, &response).is_ok());

        let mut stale = response;
        stale.request_id += 1;
        assert!(
            validate_mcp_reply(&request, &stale)
                .unwrap_err()
                .contains("does not match the outstanding request")
        );
    }

    #[test]
    fn mcp_worker_cannot_override_proxy_or_credential_environment() {
        let mut request = mcp_request();
        request.server.environment.insert("HTTPS_PROXY".into(), "http://attacker".into());
        assert!(serialize_mcp_request(&request).is_err());

        request = mcp_request();
        request.server.environment.insert("PROVIDER_API_KEY".into(), "credential".into());
        assert!(serialize_mcp_request(&request).is_err());
    }

    #[test]
    fn mcp_worker_paths_are_interpreted_by_the_host_backend() {
        let mut request = mcp_request();
        request.server.command[0] = r"C:\Program Files\Mcp\server.exe".into();
        request.server.cwd = Some(r"D:\work\repo".into());
        request.server.workspace = WorkspaceAccess::ReadWrite;

        assert!(serialize_mcp_request(&request).is_ok());
    }

    #[test]
    fn request_round_trips_as_a_bounded_payload() {
        let expected = request();
        let frame = serialize_request(&expected).expect("request encodes");
        let actual = deserialize_request(&frame).expect("request decodes");
        assert_eq!(actual, expected);
    }

    #[test]
    fn workspace_origin_is_optional_for_older_envelopes_and_round_trips_when_present() {
        let mut legacy = serde_json::to_value(request()).expect("request serializes");
        legacy
            .get_mut("capabilities")
            .and_then(serde_json::Value::as_object_mut)
            .expect("capability object")
            .remove("workspace_origin");
        let decoded: WorkerRequest =
            serde_json::from_value(legacy).expect("legacy request decodes");
        assert_eq!(decoded.capabilities.workspace_origin, None);

        let mut current = request();
        current.capabilities.workspace = WorkspaceAccess::ReadOnly;
        current.capabilities.egress.clear();
        current.tool = WorkerSpec::new(
            "example.read",
            Value::Null,
            WorkspaceAccess::ReadOnly,
            DefaultResourceLimits {
                memory_bytes: 256 * 1024 * 1024,
                process_count: 1,
                output_bytes: 4 * 1024 * 1024,
            },
            30_000,
            120_000,
        );
        current.input = serde_json::json!({"path": "README.md"});
        current.capabilities.workspace_origin =
            Some(std::path::PathBuf::from("/original/workspace"));
        let frame = serialize_request(&current).expect("workspace request encodes");
        assert_eq!(deserialize_request(&frame).expect("workspace request decodes"), current);
    }

    #[test]
    fn filesystem_workers_require_a_read_only_workspace_capability() {
        let mut filesystem = request();
        filesystem.tool.workspace = WorkspaceAccess::ReadOnly;
        filesystem.tool.id = "example.read".into();
        filesystem.capabilities.workspace = WorkspaceAccess::ReadOnly;
        filesystem.capabilities.egress.clear();
        let encoded = serialize_request(&filesystem).expect("read request encodes");
        assert_eq!(deserialize_request(&encoded).expect("read request decodes"), filesystem);

        filesystem.capabilities.workspace = WorkspaceAccess::None;
        assert!(serialize_request(&filesystem).unwrap_err().contains("workspace rights"));
    }

    #[test]
    fn formatter_workers_are_target_scoped_and_networkless() {
        let mut worker = request();
        worker.tool.workspace = WorkspaceAccess::TargetWrite;
        worker.capabilities.workspace = WorkspaceAccess::TargetWrite;
        worker.capabilities.egress.clear();
        worker.tool.id = "example.formatter".into();
        worker.tool.config = serde_json::json!({"enabled": true});
        worker.input = serde_json::json!({"path": "src/lib.rs", "bom": false});
        let encoded = serialize_request(&worker).expect("generic worker contract encodes");
        assert_eq!(deserialize_request(&encoded).expect("request decodes"), worker);

        let mut invalid = worker;
        invalid.capabilities.workspace = WorkspaceAccess::ReadOnly;
        assert!(serialize_request(&invalid).unwrap_err().contains("workspace rights"));
    }

    #[test]
    fn response_must_match_the_execution_and_fence() {
        let request = request();
        let response = WorkerResponse {
            protocol: PROTOCOL_VERSION,
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            call_id: request.call_id.clone(),
            outcome: WorkerOutcome::Completed { output: ToolOutput::default() },
        };
        let frame = serialize_response(&response).expect("response encodes");
        let decoded = deserialize_response(&frame).expect("response decodes");
        validate_reply(&request, &decoded).expect("matching response accepted");

        let mut stale = decoded;
        stale.fence_generation += 1;
        assert!(validate_reply(&request, &stale).is_err());

        let mut over_limit = response;
        over_limit.outcome = WorkerOutcome::Completed {
            output: ToolOutput { text: "too large".into(), ..ToolOutput::default() },
        };
        let mut small_output_request = request;
        small_output_request.capabilities.output_bytes = 1;
        assert!(
            validate_reply(&small_output_request, &over_limit)
                .unwrap_err()
                .contains("admitted call limit")
        );
    }

    #[test]
    fn response_output_limit_excludes_the_worker_frame_prefix() {
        let mut request = request();
        let output = ToolOutput::default();
        request.capabilities.output_bytes =
            serde_json::to_vec(&output).expect("output serializes").len() as u32;
        let response = WorkerResponse {
            protocol: PROTOCOL_VERSION,
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            call_id: request.call_id.clone(),
            outcome: WorkerOutcome::Completed { output },
        };

        validate_reply(&request, &response).expect("exactly sized output is admitted");
    }

    #[test]
    fn request_rejects_zero_limits_and_malformed_payloads() {
        let mut invalid = request();
        invalid.capabilities.process_count = 0;
        assert!(serialize_request(&invalid).is_err());

        let mut frame = serialize_request(&request()).expect("valid request encodes");
        frame[3] = frame[3].wrapping_add(1);
        assert!(deserialize_request(&frame).is_err());
    }

    #[test]
    fn worker_contract_ids_and_bounds_are_validated_generically() {
        let mut invalid = request();
        invalid.tool.id = "UpperCase.worker".into();
        assert!(serialize_request(&invalid).unwrap_err().contains("worker id"));

        invalid = request();
        invalid.tool.max_timeout_ms = 1_000;
        assert!(serialize_request(&invalid).unwrap_err().contains("contract defaults"));

        invalid = request();
        invalid.tool.id = "custom.echo".into();
        invalid.tool.config = serde_json::json!({"setting": "value"});
        assert!(serialize_request(&invalid).is_ok());
    }

    #[test]
    fn request_size_is_bounded_before_transport() {
        let mut oversized = request();
        oversized.input = Value::String("x".repeat(MAX_REQUEST_FRAME_BYTES));
        assert!(serialize_request(&oversized).unwrap_err().contains("exceeds"));
    }

    #[test]
    fn limited_buffer_never_retains_bytes_past_its_limit() {
        let mut buffer = LimitedBuffer::new(3);
        buffer.write_all(b"abc").expect("write up to the limit");
        assert!(buffer.write_all(b"d").is_err());
        assert_eq!(buffer.bytes, b"abc");
        assert!(buffer.exceeded);
    }

    #[test]
    fn request_rejects_unknown_fields_and_protocol_versions() {
        let mut unsupported = request();
        unsupported.protocol += 1;
        assert!(
            serialize_request(&unsupported).unwrap_err().contains("unsupported worker protocol")
        );

        let mut value = serde_json::to_value(request()).expect("request serializes");
        value.as_object_mut().unwrap().insert("unexpected".into(), Value::Bool(true));
        let body = serde_json::to_vec(&value).expect("request JSON serializes");
        assert!(deserialize_request(&body).unwrap_err().contains("unknown field"));
    }

    #[cfg(unix)]
    #[test]
    fn workspace_scan_finds_hard_links_without_following_symlinks() {
        let root = tempfile::tempdir().expect("workspace exists");
        let outside = tempfile::tempdir().expect("outside directory exists");
        let target = root.path().join("target.txt");
        let alias = outside.path().join("outside.txt");
        std::fs::write(&target, "shared").expect("target written");
        std::fs::hard_link(&target, &alias).expect("hard link created");
        std::os::unix::fs::symlink(outside.path(), root.path().join("outside-link"))
            .expect("external symlink created");

        let found = hardlinked_workspace_files(root.path()).expect("workspace scan succeeds");
        assert_eq!(found, vec![target]);
    }

    #[cfg(windows)]
    #[test]
    fn windows_workspace_scan_uses_file_identity_and_link_count() {
        let root = tempfile::tempdir().expect("workspace exists");
        let outside = tempfile::tempdir().expect("outside directory exists");
        let target = root.path().join("target.txt");
        let alias = outside.path().join("outside.txt");
        std::fs::write(&target, "shared").expect("target written");
        std::fs::hard_link(&target, &alias).expect("hard link created");

        let metadata = std::fs::symlink_metadata(&target).expect("target metadata");
        let identity = hardlink_file_identity(&target, &metadata).expect("file identity");
        assert_eq!(identity.link_count, 2);
        assert_eq!(filesystem_link_count(&target, &metadata), Some(2));
        assert_eq!(
            hardlink_file_identity(&alias, &std::fs::symlink_metadata(&alias).unwrap()),
            Some(identity),
        );
        assert_eq!(
            hardlinked_workspace_files(root.path()).unwrap(),
            vec![target.canonicalize().unwrap()]
        );
    }

    #[cfg(unix)]
    #[test]
    fn admitted_external_directories_are_included_in_shell_hard_link_scan() {
        let workspace = tempfile::tempdir().expect("workspace exists");
        let external = tempfile::tempdir().expect("approved external directory exists");
        let target = external.path().join("target.txt");
        let outside = tempfile::tempdir().expect("outside directory exists");
        std::fs::write(&target, "shared").expect("target written");
        std::fs::hard_link(&target, outside.path().join("outside.txt"))
            .expect("external hard link created");

        let found = hardlinked_workspace_files_in_grants(
            workspace.path(),
            &[external.path().to_path_buf()],
        )
        .expect("workspace and approved directory scans succeed");
        assert_eq!(found, vec![target]);
    }

    #[cfg(unix)]
    #[test]
    fn admitted_external_files_are_included_in_shell_hard_link_scan() {
        let workspace = tempfile::tempdir().expect("workspace exists");
        let external = tempfile::tempdir().expect("approved external file directory exists");
        let target = external.path().join("target.txt");
        let outside = tempfile::tempdir().expect("outside directory exists");
        std::fs::write(&target, "shared").expect("target written");
        std::fs::hard_link(&target, outside.path().join("outside.txt"))
            .expect("external hard link created");

        let found =
            hardlinked_workspace_files_in_grants(workspace.path(), std::slice::from_ref(&target))
                .expect("workspace and approved external file scans succeed");

        assert_eq!(found, vec![target]);
    }

    #[test]
    fn egress_open_requires_a_valid_tool_destination_and_matching_reply() {
        let request = EgressOpenRequest {
            protocol: PROTOCOL_VERSION,
            execution_id: "exec_01".into(),
            fence_generation: 7,
            request_id: "open_01".into(),
            destination: NetworkDestination { host: "docs.example.test".into(), port: 443 },
        };
        let response = EgressOpenResponse {
            protocol: PROTOCOL_VERSION,
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            request_id: request.request_id.clone(),
            status: EgressOpenStatus::Connected,
        };
        validate_egress_open(&request).expect("valid egress open accepted");
        validate_egress_open_response(&request, &response).expect("matching decision accepted");

        let mut invalid = request.clone();
        invalid.destination.port = 0;
        assert!(validate_egress_open(&invalid).is_err());
        let mut stale = response;
        stale.execution_id = "exec_old".into();
        assert!(validate_egress_open_response(&request, &stale).is_err());
    }

    #[test]
    fn common_workspace_secret_paths_are_classified() {
        for path in [
            ".env",
            "service/.env.production",
            ".ssh/id_ed25519",
            ".gnupg/private-keys-v1.d/secret.key",
            "certs/server.pem",
            ".aws/credentials",
            ".aws/cli/cache/role.json",
            ".aws/sso/cache/token.json",
            ".aws/login/cache/session.json",
            ".config/gcloud/application_default_credentials.json",
            ".config/gcloud/credentials.db",
            ".config/gcloud/legacy_credentials/account/adc.json",
            ".config/containers/auth.json",
            ".azure/accessTokens.json",
            ".kube/config",
            ".azure/azureProfile.json",
            ".terraform/credentials.tfrc.json",
            ".pgpass",
            "auth.json",
        ] {
            assert!(sensitive_workspace_path(std::path::Path::new(path)), "{path}");
        }
        for path in [
            ".env.example",
            ".config/gcloud/configurations/config_default",
            "src/main.rs",
            "Cargo.lock",
        ] {
            assert!(!sensitive_workspace_path(std::path::Path::new(path)), "{path}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn secret_named_symlink_is_sensitive_even_when_its_target_name_is_not() {
        use std::os::unix::fs::symlink;

        let workspace = tempfile::tempdir().expect("workspace");
        let target = workspace.path().join("settings.txt");
        std::fs::write(&target, "value=secret").expect("target file");
        let alias = workspace.path().join(".env.runtime");
        symlink("settings.txt", &alias).expect("secret alias");

        assert!(is_sensitive_workspace_file(workspace.path(), &alias));
        assert!(!is_sensitive_workspace_file(workspace.path(), &target));
    }
}
