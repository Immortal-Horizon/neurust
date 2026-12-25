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

pub fn encode_request(request: &WorkerRequest) -> Result<Vec<u8>, String> {
    validate_request(request)?;
    encode_frame(request, MAX_REQUEST_FRAME_BYTES)
}

pub fn decode_request(frame: &[u8]) -> Result<WorkerRequest, String> {
    let request: WorkerRequest = decode_frame(frame, MAX_REQUEST_FRAME_BYTES)?;
    validate_request(&request)?;
    Ok(request)
}

pub fn encode_response(response: &WorkerResponse) -> Result<Vec<u8>, String> {
    validate_response(response)?;
    encode_frame(response, MAX_RESPONSE_FRAME_BYTES)
}

pub fn decode_response(frame: &[u8]) -> Result<WorkerResponse, String> {
    let response: WorkerResponse = decode_frame(frame, MAX_RESPONSE_FRAME_BYTES)?;
    validate_response(&response)?;
    Ok(response)
}

/// Read one bounded request from a private worker channel. The size is checked
/// before allocating the payload buffer.
pub async fn read_request<R>(reader: &mut R) -> Result<WorkerRequest, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let frame = read_frame(reader, MAX_REQUEST_FRAME_BYTES).await?;
    decode_request(&frame)
}

/// Read the next bounded request from a persistent worker channel, returning
/// `None` only when the channel reaches EOF between frames.
pub async fn read_request_or_eof<R>(reader: &mut R) -> Result<Option<WorkerRequest>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let Some(frame) = read_frame_or_eof(reader, MAX_REQUEST_FRAME_BYTES).await? else {
        return Ok(None);
    };
    decode_request(&frame).map(Some)
}

/// Write one request to a private worker channel.
pub async fn write_request<W>(writer: &mut W, request: &WorkerRequest) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    write_frame(writer, &encode_request(request)?).await
}

/// Read one bounded response from a private worker channel.
pub async fn read_response<R>(
    reader: &mut R,
    request: &WorkerRequest,
) -> Result<WorkerResponse, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let frame = read_frame(reader, MAX_RESPONSE_FRAME_BYTES).await?;
    let response = decode_response(&frame)?;
    validate_reply(request, &response)?;
    Ok(response)
}

/// Write one response to a private worker channel.
pub async fn write_response<W>(
    writer: &mut W,
    request: &WorkerRequest,
    response: &WorkerResponse,
) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    validate_reply(request, response)?;
    write_frame(writer, &encode_response(response)?).await
}

pub fn encode_mcp_request(request: &McpWorkerRequest) -> Result<Vec<u8>, String> {
    validate_mcp_request(request)?;
    encode_frame(request, MAX_REQUEST_FRAME_BYTES)
}

pub fn decode_mcp_request(frame: &[u8]) -> Result<McpWorkerRequest, String> {
    let request: McpWorkerRequest = decode_frame(frame, MAX_REQUEST_FRAME_BYTES)?;
    validate_mcp_request(&request)?;
    Ok(request)
}

pub fn encode_mcp_response(response: &McpWorkerResponse) -> Result<Vec<u8>, String> {
    validate_mcp_response(response)?;
    encode_frame(response, MAX_RESPONSE_FRAME_BYTES)
}

pub fn decode_mcp_response(frame: &[u8]) -> Result<McpWorkerResponse, String> {
    let response: McpWorkerResponse = decode_frame(frame, MAX_RESPONSE_FRAME_BYTES)?;
    validate_mcp_response(&response)?;
    Ok(response)
}

/// Read one bounded MCP worker request. The frame limit is checked before
/// allocating its body.
pub async fn read_mcp_request<R>(reader: &mut R) -> Result<McpWorkerRequest, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let frame = read_frame(reader, MAX_REQUEST_FRAME_BYTES).await?;
    decode_mcp_request(&frame)
}

/// Read the next bounded MCP worker request, returning `None` only at EOF
/// between complete frames.
pub async fn read_mcp_request_or_eof<R>(reader: &mut R) -> Result<Option<McpWorkerRequest>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let Some(frame) = read_frame_or_eof(reader, MAX_REQUEST_FRAME_BYTES).await? else {
        return Ok(None);
    };
    decode_mcp_request(&frame).map(Some)
}

pub async fn write_mcp_request<W>(writer: &mut W, request: &McpWorkerRequest) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    write_frame(writer, &encode_mcp_request(request)?).await
}

/// Read a response and verify its protocol version and request identity.
pub async fn read_mcp_response<R>(
    reader: &mut R,
    request: &McpWorkerRequest,
) -> Result<McpWorkerResponse, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let frame = read_frame(reader, MAX_RESPONSE_FRAME_BYTES).await?;
    let response = decode_mcp_response(&frame)?;
    validate_mcp_reply(request, &response)?;
    Ok(response)
}

pub async fn write_mcp_response<W>(
    writer: &mut W,
    request: &McpWorkerRequest,
    response: &McpWorkerResponse,
) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    validate_mcp_reply(request, response)?;
    write_frame(writer, &encode_mcp_response(response)?).await
}

/// Reads one bounded egress open request from a private broker channel.
pub async fn read_egress_open<R>(reader: &mut R) -> Result<EgressOpenRequest, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let frame = read_frame(reader, 16 * 1024).await?;
    let request: EgressOpenRequest = decode_frame(&frame, 16 * 1024)?;
    validate_egress_open(&request)?;
    Ok(request)
}

/// Writes one bounded egress open request to the private broker channel.
pub async fn write_egress_open<W>(writer: &mut W, request: &EgressOpenRequest) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    validate_egress_open(request)?;
    write_frame(writer, &encode_frame(request, 16 * 1024)?).await
}

/// Reads a broker decision and verifies it belongs to the outstanding open.
pub async fn read_egress_open_response<R>(
    reader: &mut R,
    request: &EgressOpenRequest,
) -> Result<EgressOpenResponse, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let frame = read_frame(reader, 16 * 1024).await?;
    let response: EgressOpenResponse = decode_frame(&frame, 16 * 1024)?;
    validate_egress_open_response(request, &response)?;
    Ok(response)
}

/// Writes a broker decision only for the matching open request.
pub async fn write_egress_open_response<W>(
    writer: &mut W,
    request: &EgressOpenRequest,
    response: &EgressOpenResponse,
) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    validate_egress_open_response(request, response)?;
    write_frame(writer, &encode_frame(response, 16 * 1024)?).await
}

/// Serve one local SOCKS5 TCP client connection using a private daemon broker
/// channel. The worker never opens a destination socket itself.
pub async fn serve_socks5_connection<C>(
    mut client: tokio::net::TcpStream,
    mut broker: C,
    execution_id: &str,
    fence_generation: u64,
) -> Result<(), String>
where
    C: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut greeting = [0_u8; 2];
    client
        .read_exact(&mut greeting)
        .await
        .map_err(|error| format!("cannot read SOCKS5 greeting: {error}"))?;
    if greeting[0] != 5 || greeting[1] == 0 {
        return Err("invalid SOCKS5 greeting".to_owned());
    }
    let mut methods = vec![0; usize::from(greeting[1])];
    client
        .read_exact(&mut methods)
        .await
        .map_err(|error| format!("cannot read SOCKS5 methods: {error}"))?;
    if !methods.contains(&0) {
        client.write_all(&[5, 0xff]).await.map_err(|error| error.to_string())?;
        return Err("SOCKS5 client requires unsupported authentication".to_owned());
    }
    client.write_all(&[5, 0]).await.map_err(|error| error.to_string())?;

    let mut header = [0_u8; 4];
    client
        .read_exact(&mut header)
        .await
        .map_err(|error| format!("cannot read SOCKS5 request: {error}"))?;
    if header[0] != 5 || header[1] != 1 || header[2] != 0 {
        write_socks5_reply(&mut client, 7).await?;
        return Err("SOCKS5 supports only CONNECT requests".to_owned());
    }
    let host = match header[3] {
        1 => {
            let mut octets = [0; 4];
            client.read_exact(&mut octets).await.map_err(|error| error.to_string())?;
            std::net::Ipv4Addr::from(octets).to_string()
        }
        3 => {
            let mut length = [0];
            client.read_exact(&mut length).await.map_err(|error| error.to_string())?;
            if length[0] == 0 {
                write_socks5_reply(&mut client, 8).await?;
                return Err("SOCKS5 domain name is empty".to_owned());
            }
            let mut bytes = vec![0; usize::from(length[0])];
            client.read_exact(&mut bytes).await.map_err(|error| error.to_string())?;
            String::from_utf8(bytes).map_err(|_| "SOCKS5 domain name is not UTF-8".to_owned())?
        }
        4 => {
            let mut octets = [0; 16];
            client.read_exact(&mut octets).await.map_err(|error| error.to_string())?;
            std::net::Ipv6Addr::from(octets).to_string()
        }
        _ => {
            write_socks5_reply(&mut client, 8).await?;
            return Err("SOCKS5 address type is unsupported".to_owned());
        }
    };
    let mut port = [0_u8; 2];
    client.read_exact(&mut port).await.map_err(|error| error.to_string())?;
    let request = EgressOpenRequest {
        protocol: PROTOCOL_VERSION,
        execution_id: execution_id.to_owned(),
        fence_generation,
        request_id: crate::id::ascending(),
        destination: NetworkDestination { host, port: u16::from_be_bytes(port) },
    };
    if write_egress_open(&mut broker, &request).await.is_err() {
        write_socks5_reply(&mut client, 1).await?;
        return Err("cannot request the daemon egress broker".to_owned());
    }
    let response = match read_egress_open_response(&mut broker, &request).await {
        Ok(response) => response,
        Err(_) => {
            write_socks5_reply(&mut client, 1).await?;
            return Err("invalid daemon egress broker response".to_owned());
        }
    };
    if response.status != EgressOpenStatus::Connected {
        write_socks5_reply(&mut client, 2).await?;
        return Ok(());
    }
    write_socks5_reply(&mut client, 0).await?;
    tokio::io::copy_bidirectional(&mut client, &mut broker)
        .await
        .map_err(|_| "SOCKS5 broker stream relay failed".to_owned())?;
    Ok(())
}

/// Serve one HTTP proxy connection using CONNECT or an absolute-form HTTP
/// request. The destination stream is always opened by the daemon broker.
pub async fn serve_http_proxy_connection<C>(
    mut client: tokio::net::TcpStream,
    mut broker: C,
    execution_id: &str,
    fence_generation: u64,
) -> Result<(), String>
where
    C: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const MAX_HEADER_BYTES: usize = 16 * 1024;
    let mut header = Vec::with_capacity(1024);
    let mut byte = [0_u8; 1];
    while !header.ends_with(b"\r\n\r\n") {
        if header.len() == MAX_HEADER_BYTES {
            return Err("HTTP proxy request headers exceed the size limit".into());
        }
        client.read_exact(&mut byte).await.map_err(|error| error.to_string())?;
        header.push(byte[0]);
    }
    let text = std::str::from_utf8(&header)
        .map_err(|_| "HTTP proxy request headers are not UTF-8/ASCII".to_owned())?;
    if !text.is_ascii() {
        return Err("HTTP proxy request headers must be ASCII".into());
    }
    let mut lines = text.split("\r\n");
    let request_line = lines.next().ok_or("HTTP proxy request line is missing")?;
    let mut parts = request_line.split_ascii_whitespace();
    let method = parts.next().ok_or("HTTP proxy method is missing")?;
    let target = parts.next().ok_or("HTTP proxy destination is missing")?;
    let version = parts.next().ok_or("HTTP proxy version is missing")?;
    if parts.next().is_some() || !version.starts_with("HTTP/1.") {
        return Err("invalid HTTP proxy request line".into());
    }

    let is_connect = method.eq_ignore_ascii_case("CONNECT");
    let (host, port, origin_target) = if is_connect {
        let (host, port) = parse_http_authority(target, None)?;
        (host, port, None)
    } else {
        let absolute = target
            .strip_prefix("http://")
            .ok_or("HTTP proxy requires an absolute http:// request target")?;
        if absolute.contains('#') {
            return Err("HTTP proxy request target cannot contain a fragment".into());
        }
        let authority_end = absolute.find(['/', '?']).unwrap_or(absolute.len());
        let authority = &absolute[..authority_end];
        let (host, port) = parse_http_authority(authority, Some(80))?;
        let suffix = &absolute[authority_end..];
        let path = if suffix.starts_with('?') {
            format!("/{suffix}")
        } else if suffix.is_empty() {
            "/".into()
        } else {
            suffix.into()
        };
        (host, port, Some(path))
    };

    let request = EgressOpenRequest {
        protocol: PROTOCOL_VERSION,
        execution_id: execution_id.to_owned(),
        fence_generation,
        request_id: crate::id::ascending(),
        destination: NetworkDestination { host, port },
    };
    if write_egress_open(&mut broker, &request).await.is_err() {
        client
            .write_all(b"HTTP/1.1 502 Bad Gateway\r\nConnection: close\r\n\r\n")
            .await
            .map_err(|error| error.to_string())?;
        return Err("cannot request the daemon egress broker".into());
    }
    let response = read_egress_open_response(&mut broker, &request)
        .await
        .map_err(|_| "invalid daemon egress broker response".to_owned())?;
    if response.status != EgressOpenStatus::Connected {
        client
            .write_all(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
            .await
            .map_err(|error| error.to_string())?;
        return Ok(());
    }

    if is_connect {
        client
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await
            .map_err(|error| error.to_string())?;
    } else {
        let origin_target = origin_target.unwrap_or_else(|| "/".to_owned());
        let mut forwarded = format!("{method} {origin_target} {version}\r\n");
        for line in lines {
            if line.is_empty() {
                break;
            }
            let name = line.split_once(':').map(|(name, _)| name.trim()).unwrap_or_default();
            if !name.eq_ignore_ascii_case("proxy-connection")
                && !name.eq_ignore_ascii_case("proxy-authorization")
            {
                forwarded.push_str(line);
                forwarded.push_str("\r\n");
            }
        }
        forwarded.push_str("\r\n");
        broker
            .write_all(forwarded.as_bytes())
            .await
            .map_err(|_| "HTTP proxy could not forward the request".to_owned())?;
    }
    tokio::io::copy_bidirectional(&mut client, &mut broker)
        .await
        .map_err(|_| "HTTP proxy broker stream relay failed".to_owned())?;
    Ok(())
}

fn parse_http_authority(
    authority: &str,
    default_port: Option<u16>,
) -> Result<(String, u16), String> {
    let (host, port) = if let Some(bracketed) = authority.strip_prefix('[') {
        let (host, suffix) = bracketed
            .split_once(']')
            .ok_or_else(|| "invalid bracketed HTTP proxy host".to_owned())?;
        host.parse::<std::net::Ipv6Addr>()
            .map_err(|_| "invalid IPv6 HTTP proxy host".to_owned())?;
        let port = match suffix.strip_prefix(':') {
            Some(value) => Some(value),
            None if suffix.is_empty() => None,
            _ => return Err("invalid HTTP proxy authority suffix".into()),
        };
        (host.to_owned(), port)
    } else {
        if authority.contains(['@', '[', ']', '/', '?', '#']) {
            return Err("invalid HTTP proxy authority".into());
        }
        match authority.rsplit_once(':') {
            Some((host, port)) if !host.contains(':') => (host.to_owned(), Some(port)),
            Some(_) => return Err("IPv6 HTTP proxy hosts must be bracketed".into()),
            None => (authority.to_owned(), None),
        }
    };
    if host.is_empty()
        || !host
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b':'))
    {
        return Err("invalid HTTP proxy host".into());
    }
    let port = match port {
        Some(value) if !value.is_empty() && value.bytes().all(|byte| byte.is_ascii_digit()) => {
            value.parse::<u16>().map_err(|_| "invalid HTTP proxy port".to_owned())?
        }
        Some(_) => return Err("invalid HTTP proxy port".into()),
        None => {
            default_port.ok_or_else(|| "HTTP CONNECT authority must include a port".to_owned())?
        }
    };
    if port == 0 {
        return Err("HTTP proxy port must be nonzero".into());
    }
    Ok((host, port))
}

#[cfg(test)]
mod http_proxy_tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn http_authority_parsing_requires_explicit_connect_ports() {
        assert_eq!(
            parse_http_authority("docs.example.test:443", None).expect("CONNECT authority"),
            ("docs.example.test".to_owned(), 443)
        );
        assert_eq!(
            parse_http_authority("[2001:db8::1]:8080", None).expect("IPv6 CONNECT authority"),
            ("2001:db8::1".to_owned(), 8080)
        );
        assert!(parse_http_authority("docs.example.test", None).is_err());
        assert!(parse_http_authority("2001:db8::1:443", None).is_err());
        assert!(parse_http_authority("docs.example.test:0", None).is_err());
    }

    #[tokio::test]
    async fn absolute_http_requests_use_the_broker_and_strip_proxy_credentials() {
        let listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("proxy listener binds");
        let address = listener.local_addr().expect("proxy address is available");
        let client = tokio::net::TcpStream::connect(address).await.expect("client connects");
        let (proxy_client, _) = listener.accept().await.expect("proxy accepts client");
        let (worker_broker, mut daemon_broker) = tokio::io::duplex(16 * 1024);

        let proxy = tokio::spawn(serve_http_proxy_connection(
            proxy_client,
            worker_broker,
            "exec_http_test",
            17,
        ));
        let daemon = tokio::spawn(async move {
            let open = read_egress_open(&mut daemon_broker).await.expect("broker reads request");
            assert_eq!(open.execution_id, "exec_http_test");
            assert_eq!(open.fence_generation, 17);
            assert_eq!(
                open.destination,
                NetworkDestination { host: "docs.example.test".into(), port: 80 }
            );
            let response = EgressOpenResponse {
                protocol: PROTOCOL_VERSION,
                execution_id: open.execution_id.clone(),
                fence_generation: open.fence_generation,
                request_id: open.request_id.clone(),
                status: EgressOpenStatus::Connected,
            };
            write_egress_open_response(&mut daemon_broker, &open, &response)
                .await
                .expect("broker approves request");

            let mut forwarded = Vec::new();
            let mut byte = [0_u8; 1];
            while !forwarded.ends_with(b"\r\n\r\n") {
                daemon_broker.read_exact(&mut byte).await.expect("broker receives HTTP request");
                forwarded.push(byte[0]);
            }
            let forwarded = String::from_utf8(forwarded).expect("forwarded request is ASCII");
            assert!(forwarded.starts_with("GET /guide?q=1 HTTP/1.1\r\n"));
            assert!(forwarded.contains("Host: docs.example.test\r\n"));
            assert!(!forwarded.to_ascii_lowercase().contains("proxy-authorization:"));
            daemon_broker
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .await
                .expect("origin response is written");
            daemon_broker.shutdown().await.expect("origin write side closes");
        });

        let mut client = client;
        client
            .write_all(
                b"GET http://docs.example.test/guide?q=1 HTTP/1.1\r\nHost: docs.example.test\r\nProxy-Authorization: Basic dXNlcjpwYXNz\r\n\r\n",
            )
            .await
            .expect("client writes absolute-form request");
        client.shutdown().await.expect("client request side closes");
        let mut response = Vec::new();
        client.read_to_end(&mut response).await.expect("client receives origin response");
        assert!(String::from_utf8_lossy(&response).ends_with("ok"));
        daemon.await.expect("broker task joins");
        proxy.await.expect("proxy task joins").expect("proxy call succeeds");
    }
}

/// A worker-local SOCKS5 listener bound only to IPv4 loopback.
pub struct Socks5Proxy {
    address: std::net::SocketAddr,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

impl Socks5Proxy {
    /// Address for the worker tool's HTTP client proxy setting.
    #[must_use]
    pub fn address(&self) -> std::net::SocketAddr {
        self.address
    }

    /// Stop accepting connections and reap all active local proxy handlers.
    pub async fn shutdown(mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(task) = self.task.take() {
            let _ = task.await;
        }
    }
}

impl Drop for Socks5Proxy {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

/// A worker-local SOCKS proxy whose broker identity changes only at explicit
/// call boundaries. Changing the identity aborts every open relay before the
/// new scope becomes active.
pub struct ScopedSocks5Proxy {
    address: std::net::SocketAddr,
    http_address: std::net::SocketAddr,
    commands: tokio::sync::mpsc::Sender<ScopedProxyCommand>,
}

#[derive(Clone)]
struct ProxyScope {
    execution_id: String,
    fence_generation: u64,
}

enum ScopedProxyCommand {
    SetScope(Option<ProxyScope>, tokio::sync::oneshot::Sender<()>),
    Shutdown(tokio::sync::oneshot::Sender<()>),
}

impl ScopedSocks5Proxy {
    /// Address for a persistent worker's SOCKS proxy setting.
    #[must_use]
    pub fn address(&self) -> std::net::SocketAddr {
        self.address
    }

    /// Address for HTTP proxy settings. Supports CONNECT and absolute-form
    /// `http://` requests under the same call fence as SOCKS5.
    #[must_use]
    pub fn http_address(&self) -> std::net::SocketAddr {
        self.http_address
    }

    /// Change the current call identity after all previous relays have closed.
    pub async fn set_scope(
        &self,
        execution_id: Option<String>,
        fence_generation: u64,
    ) -> Result<(), String> {
        let scope = execution_id.map(|execution_id| ProxyScope { execution_id, fence_generation });
        let (acknowledged, wait) = tokio::sync::oneshot::channel();
        self.commands
            .send(ScopedProxyCommand::SetScope(scope, acknowledged))
            .await
            .map_err(|_| "worker SOCKS5 proxy stopped".to_owned())?;
        wait.await.map_err(|_| "worker SOCKS5 proxy stopped before scope change".to_owned())
    }

    /// Stop the listener and close its active broker relays.
    pub async fn shutdown(self) -> Result<(), String> {
        let (acknowledged, wait) = tokio::sync::oneshot::channel();
        self.commands
            .send(ScopedProxyCommand::Shutdown(acknowledged))
            .await
            .map_err(|_| "worker SOCKS5 proxy stopped".to_owned())?;
        wait.await.map_err(|_| "worker SOCKS5 proxy stopped before shutdown".to_owned())
    }
}

/// Start a loopback-only SOCKS5 proxy inactive. The host must activate each
/// call's execution identity before the worker can open a broker connection.
pub async fn start_scoped_socks5_proxy<C, F, Fut>(
    connect_broker: F,
) -> Result<ScopedSocks5Proxy, String>
where
    C: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    F: Fn() -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<C, String>> + Send + 'static,
{
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio::task::JoinSet;

    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .map_err(|error| format!("cannot bind worker SOCKS5 proxy: {error}"))?;
    let address = listener
        .local_addr()
        .map_err(|error| format!("cannot read worker SOCKS5 address: {error}"))?;
    let http_listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .map_err(|error| format!("cannot bind worker HTTP proxy: {error}"))?;
    let http_address = http_listener
        .local_addr()
        .map_err(|error| format!("cannot read worker HTTP proxy address: {error}"))?;
    let connect_broker = Arc::new(connect_broker);
    let (commands, mut command_rx) = tokio::sync::mpsc::channel(4);
    tokio::spawn(async move {
        let mut scope: Option<ProxyScope> = None;
        let mut connections = JoinSet::new();
        loop {
            tokio::select! {
                command = command_rx.recv() => match command {
                    Some(ScopedProxyCommand::SetScope(next, acknowledged)) => {
                        connections.abort_all();
                        while connections.join_next().await.is_some() {}
                        // Drop clients queued while the proxy had no active call
                        // before allowing the next call to use the listener.
                        loop {
                            tokio::select! {
                                biased;
                                accepted = listener.accept() => match accepted {
                                    Ok((client, _)) => drop(client),
                                    Err(_) => break,
                                },
                                accepted = http_listener.accept() => match accepted {
                                    Ok((client, _)) => drop(client),
                                    Err(_) => break,
                                },
                                () = tokio::task::yield_now() => break,
                            }
                        }
                        scope = next;
                        let _ = acknowledged.send(());
                    }
                    Some(ScopedProxyCommand::Shutdown(acknowledged)) => {
                        connections.abort_all();
                        while connections.join_next().await.is_some() {}
                        let _ = acknowledged.send(());
                        break;
                    }
                    None => break,
                },
                accepted = listener.accept(), if scope.is_some() => {
                    let Ok((client, _)) = accepted else { break };
                    let Some(active_scope) = scope.clone() else { continue };
                    let connect_broker = Arc::clone(&connect_broker);
                    connections.spawn(async move {
                        if let Ok(broker) = connect_broker().await {
                            let _ = serve_socks5_connection(
                                client,
                                broker,
                                &active_scope.execution_id,
                                active_scope.fence_generation,
                            ).await;
                        }
                    });
                }
                accepted = http_listener.accept(), if scope.is_some() => {
                    let Ok((client, _)) = accepted else { break };
                    let Some(active_scope) = scope.clone() else { continue };
                    let connect_broker = Arc::clone(&connect_broker);
                    connections.spawn(async move {
                        if let Ok(broker) = connect_broker().await {
                            let _ = serve_http_proxy_connection(
                                client,
                                broker,
                                &active_scope.execution_id,
                                active_scope.fence_generation,
                            ).await;
                        }
                    });
                }
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        }
    });
    Ok(ScopedSocks5Proxy { address, http_address, commands })
}

#[cfg(test)]
mod scoped_proxy_tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    #[tokio::test]
    async fn scoped_proxy_is_inactive_until_a_call_scope_is_installed() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let observed = Arc::clone(&attempts);
        let proxy = start_scoped_socks5_proxy(move || {
            observed.fetch_add(1, Ordering::SeqCst);
            async { Err::<tokio::io::DuplexStream, _>("test broker".to_owned()) }
        })
        .await
        .unwrap();

        assert!(proxy.address().ip().is_loopback());
        assert!(proxy.http_address().ip().is_loopback());
        let _inactive_client = tokio::net::TcpStream::connect(proxy.address()).await.unwrap();
        let inactive_http = tokio::net::TcpStream::connect(proxy.http_address()).await.unwrap();
        drop(inactive_http);
        tokio::task::yield_now().await;
        assert_eq!(attempts.load(Ordering::SeqCst), 0);

        proxy.set_scope(Some("exec_test".into()), 7).await.unwrap();
        let active_client = tokio::net::TcpStream::connect(proxy.address()).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while attempts.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        let active_http = tokio::net::TcpStream::connect(proxy.http_address()).await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while attempts.load(Ordering::SeqCst) < 2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();

        proxy.set_scope(None, 0).await.unwrap();
        drop(active_client);
        drop(active_http);
        let inactive_after_call =
            tokio::net::TcpStream::connect(proxy.http_address()).await.unwrap();
        drop(inactive_after_call);
        tokio::task::yield_now().await;
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        proxy.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn scoped_proxy_closes_active_relays_when_the_call_scope_is_revoked() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt, duplex};

        let (broker_tasks_tx, mut broker_tasks_rx) =
            tokio::sync::mpsc::unbounded_channel::<tokio::task::JoinHandle<()>>();
        let proxy = start_scoped_socks5_proxy(move || {
            let (worker, mut daemon) = duplex(4096);
            let broker_tasks_tx = broker_tasks_tx.clone();
            let task = tokio::spawn(async move {
                let request = read_egress_open(&mut daemon).await.expect("broker reads open");
                assert_eq!(request.execution_id, "exec_scoped_revoke");
                let response = EgressOpenResponse {
                    protocol: PROTOCOL_VERSION,
                    execution_id: request.execution_id.clone(),
                    fence_generation: request.fence_generation,
                    request_id: request.request_id.clone(),
                    status: EgressOpenStatus::Connected,
                };
                write_egress_open_response(&mut daemon, &request, &response)
                    .await
                    .expect("broker allows active grant");

                let mut byte = [0_u8; 1];
                while daemon.read(&mut byte).await.unwrap_or(0) != 0 {}
            });
            broker_tasks_tx.send(task).expect("test retains broker task");
            async move { Ok::<_, String>(worker) }
        })
        .await
        .expect("scoped proxy starts");
        proxy.set_scope(Some("exec_scoped_revoke".into()), 23).await.expect("call scope activates");

        let mut client = tokio::net::TcpStream::connect(proxy.address())
            .await
            .expect("worker connects to local proxy");
        client.write_all(&[5, 1, 0]).await.expect("worker offers no-auth");
        let mut method = [0_u8; 2];
        client.read_exact(&mut method).await.expect("worker reads auth choice");
        assert_eq!(method, [5, 0]);
        let host = b"example.test";
        let mut request = vec![5, 1, 0, 3, u8::try_from(host.len()).expect("host length fits")];
        request.extend_from_slice(host);
        request.extend_from_slice(&[1, 187]);
        client.write_all(&request).await.expect("worker requests the admitted destination");
        let mut connected = [0_u8; 10];
        client.read_exact(&mut connected).await.expect("worker receives connect reply");
        assert_eq!(&connected[..2], &[5, 0]);
        let broker_task = tokio::time::timeout(Duration::from_secs(1), broker_tasks_rx.recv())
            .await
            .expect("proxy starts the broker relay")
            .expect("broker task is retained");

        proxy.set_scope(None, 0).await.expect("revocation closes active relays");
        let mut byte = [0_u8; 1];
        let closed = tokio::time::timeout(Duration::from_secs(1), client.read(&mut byte))
            .await
            .expect("active client closes promptly")
            .expect("active client read succeeds");
        assert_eq!(closed, 0, "revoked relay must close the worker connection");
        tokio::time::timeout(Duration::from_secs(1), broker_task)
            .await
            .expect("broker relay task exits after revocation")
            .expect("broker relay task joins");
        proxy.shutdown().await.expect("proxy shuts down");
    }

    #[tokio::test]
    async fn scoped_proxy_switches_call_identity_after_closing_old_relays() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt, duplex};

        let (opened_tx, mut opened_rx) = tokio::sync::mpsc::unbounded_channel();
        let (closed_tx, mut closed_rx) = tokio::sync::mpsc::unbounded_channel();
        let proxy = start_scoped_socks5_proxy(move || {
            let (worker, mut daemon) = duplex(4096);
            let opened_tx = opened_tx.clone();
            let closed_tx = closed_tx.clone();
            tokio::spawn(async move {
                let request = read_egress_open(&mut daemon).await.expect("broker reads open");
                opened_tx
                    .send((request.execution_id.clone(), request.fence_generation))
                    .expect("test receives broker identity");
                let response = EgressOpenResponse {
                    protocol: PROTOCOL_VERSION,
                    execution_id: request.execution_id.clone(),
                    fence_generation: request.fence_generation,
                    request_id: request.request_id.clone(),
                    status: EgressOpenStatus::Connected,
                };
                write_egress_open_response(&mut daemon, &request, &response)
                    .await
                    .expect("broker allows active grant");

                let mut byte = [0_u8; 1];
                while daemon.read(&mut byte).await.unwrap_or(0) != 0 {}
                let _ = closed_tx.send(());
            });
            async move { Ok::<_, String>(worker) }
        })
        .await
        .expect("scoped proxy starts");

        async fn open_proxy(address: std::net::SocketAddr) -> tokio::net::TcpStream {
            let mut client = tokio::net::TcpStream::connect(address)
                .await
                .expect("worker connects to local proxy");
            client.write_all(&[5, 1, 0]).await.expect("worker offers no-auth");
            let mut method = [0_u8; 2];
            client.read_exact(&mut method).await.expect("worker reads auth choice");
            assert_eq!(method, [5, 0]);

            let host = b"example.test";
            let host_len = u8::try_from(host.len()).expect("test hostname length fits SOCKS5");
            let mut request = vec![5, 1, 0, 3, host_len];
            request.extend_from_slice(host);
            request.extend_from_slice(&[1, 187]);
            client.write_all(&request).await.expect("worker requests destination");
            let mut connected = [0_u8; 10];
            client.read_exact(&mut connected).await.expect("worker receives connect reply");
            assert_eq!(&connected[..2], &[5, 0]);
            client
        }

        proxy.set_scope(Some("exec_first".into()), 11).await.expect("first scope activates");
        let mut first_client = open_proxy(proxy.address()).await;
        let first = tokio::time::timeout(Duration::from_secs(1), opened_rx.recv())
            .await
            .expect("first broker call starts")
            .expect("first broker identity is reported");
        assert_eq!(first, ("exec_first".into(), 11));

        proxy.set_scope(Some("exec_second".into()), 12).await.expect("second scope replaces first");
        let mut byte = [0_u8; 1];
        let closed = tokio::time::timeout(Duration::from_secs(1), first_client.read(&mut byte))
            .await
            .expect("first call relay closes")
            .expect("first call client read succeeds");
        assert_eq!(closed, 0, "the old call cannot retain its relay");

        let mut second_client = open_proxy(proxy.address()).await;
        let second = tokio::time::timeout(Duration::from_secs(1), opened_rx.recv())
            .await
            .expect("second broker call starts")
            .expect("second broker identity is reported");
        assert_eq!(second, ("exec_second".into(), 12));

        proxy.set_scope(None, 0).await.expect("second scope revokes");
        let closed = tokio::time::timeout(Duration::from_secs(1), second_client.read(&mut byte))
            .await
            .expect("second call relay closes")
            .expect("second call client read succeeds");
        assert_eq!(closed, 0, "revocation closes the active relay");
        proxy.shutdown().await.expect("proxy shuts down");
        tokio::time::timeout(Duration::from_secs(1), closed_rx.recv())
            .await
            .expect("first broker relay exits")
            .expect("first broker relay reports closure");
        tokio::time::timeout(Duration::from_secs(1), closed_rx.recv())
            .await
            .expect("second broker relay exits")
            .expect("second broker relay reports closure");
    }
}

/// Start a loopback-only SOCKS5 endpoint. `connect_broker` must create a new
/// private daemon channel for each accepted SOCKS connection; a launcher can
/// supply a Unix socket or named-pipe connector without exposing that endpoint
/// to the tool protocol or model.
pub async fn start_socks5_proxy<C, F, Fut>(
    execution_id: String,
    fence_generation: u64,
    connect_broker: F,
) -> Result<Socks5Proxy, String>
where
    C: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin + Send + 'static,
    F: Fn() -> Fut + Send + Sync + 'static,
    Fut: std::future::Future<Output = Result<C, String>> + Send + 'static,
{
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio::task::JoinSet;

    let listener = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .await
        .map_err(|error| format!("cannot bind worker SOCKS5 proxy: {error}"))?;
    let address = listener
        .local_addr()
        .map_err(|error| format!("cannot read worker SOCKS5 address: {error}"))?;
    let connect_broker = Arc::new(connect_broker);
    let execution_id = Arc::<str>::from(execution_id);
    let (shutdown, mut stop) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(async move {
        let mut connections = JoinSet::new();
        loop {
            tokio::select! {
                _ = &mut stop => break,
                accepted = listener.accept() => {
                    let Ok((client, _)) = accepted else { break };
                    let connect_broker = Arc::clone(&connect_broker);
                    let execution_id = Arc::clone(&execution_id);
                    connections.spawn(async move {
                        if let Ok(broker) = connect_broker().await {
                            let _ = serve_socks5_connection(
                                client,
                                broker,
                                &execution_id,
                                fence_generation,
                            ).await;
                        }
                    });
                }
                Some(_) = connections.join_next(), if !connections.is_empty() => {}
            }
        }
        connections.abort_all();
        while connections.join_next().await.is_some() {}
    });
    Ok(Socks5Proxy { address, shutdown: Some(shutdown), task: Some(task) })
}

async fn write_socks5_reply<W>(writer: &mut W, reply: u8) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::AsyncWriteExt;

    writer
        .write_all(&[5, reply, 0, 1, 0, 0, 0, 0, 0, 0])
        .await
        .map_err(|error| format!("cannot write SOCKS5 reply: {error}"))
}

async fn read_frame<R>(reader: &mut R, limit: usize) -> Result<Vec<u8>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;

    let mut length = [0_u8; 4];
    reader
        .read_exact(&mut length)
        .await
        .map_err(|error| format!("cannot read worker frame length: {error}"))?;
    read_frame_payload(reader, length, limit).await
}

async fn read_frame_or_eof<R>(reader: &mut R, limit: usize) -> Result<Option<Vec<u8>>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;

    let mut length = [0_u8; 4];
    let read = reader
        .read(&mut length[..1])
        .await
        .map_err(|error| format!("cannot read worker frame length: {error}"))?;
    if read == 0 {
        return Ok(None);
    }
    reader
        .read_exact(&mut length[1..])
        .await
        .map_err(|error| format!("cannot read worker frame length: {error}"))?;
    read_frame_payload(reader, length, limit).await.map(Some)
}

async fn read_frame_payload<R>(
    reader: &mut R,
    length: [u8; 4],
    limit: usize,
) -> Result<Vec<u8>, String>
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;

    let body_len = u32::from_be_bytes(length) as usize;
    if body_len == 0 || body_len > limit {
        return Err(format!("worker frame length is invalid or exceeds {limit} bytes"));
    }
    let mut frame = Vec::with_capacity(4 + body_len);
    frame.extend_from_slice(&length);
    frame.resize(4 + body_len, 0);
    reader
        .read_exact(&mut frame[4..])
        .await
        .map_err(|error| format!("cannot read worker frame payload: {error}"))?;
    Ok(frame)
}

async fn write_frame<W>(writer: &mut W, frame: &[u8]) -> Result<(), String>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    use tokio::io::AsyncWriteExt;

    writer.write_all(frame).await.map_err(|error| format!("cannot write worker frame: {error}"))?;
    writer.flush().await.map_err(|error| format!("cannot flush worker frame: {error}"))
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

pub(crate) fn validate_mcp_reply(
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
    if body.is_empty() || body.len() > u32::MAX as usize {
        return Err(format!("worker frame exceeds the {limit}-byte limit"));
    }
    let mut frame = Vec::with_capacity(4 + body.len());
    frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
    frame.extend_from_slice(&body);
    Ok(frame)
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

fn decode_frame<T: DeserializeOwned>(frame: &[u8], limit: usize) -> Result<T, String> {
    if frame.len() < 4 {
        return Err("worker frame is shorter than its length prefix".to_owned());
    }
    let body_len = u32::from_be_bytes(frame[..4].try_into().expect("four-byte slice")) as usize;
    if body_len == 0 || body_len > limit {
        return Err(format!("worker frame length is invalid or exceeds {limit} bytes"));
    }
    if frame.len() != 4 + body_len {
        return Err("worker frame length prefix does not match its payload".to_owned());
    }
    serde_json::from_slice(&frame[4..]).map_err(|error| format!("invalid worker frame: {error}"))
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
        let encoded = encode_mcp_request(&request).expect("valid MCP worker request");
        assert_eq!(decode_mcp_request(&encoded).expect("decode request"), request);

        let mut invalid = request;
        invalid.call.fence_generation = 0;
        assert!(encode_mcp_request(&invalid).is_err());
    }

    #[test]
    fn mcp_resource_and_prompt_methods_require_a_fenced_call() {
        for method in ["resources/list", "resources/read", "prompts/list", "prompts/get"] {
            let mut request = mcp_request();
            request.method = method.to_owned();
            request.call.call_id = "call_2".into();
            request.call.tool = format!("mcp.docs.{}", method.replace('/', "."));
            assert!(encode_mcp_request(&request).is_ok(), "{method} should be admitted");
        }

        let mut request = mcp_request();
        request.method = "resources/subscribe".into();
        assert!(encode_mcp_request(&request).is_err(), "unimplemented MCP methods stay denied");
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
        assert!(encode_mcp_request(&request).is_err());

        request = mcp_request();
        request.server.environment.insert("PROVIDER_API_KEY".into(), "credential".into());
        assert!(encode_mcp_request(&request).is_err());
    }

    #[test]
    fn mcp_worker_paths_are_interpreted_by_the_host_backend() {
        let mut request = mcp_request();
        request.server.command[0] = r"C:\Program Files\Mcp\server.exe".into();
        request.server.cwd = Some(r"D:\work\repo".into());
        request.server.workspace = WorkspaceAccess::ReadWrite;

        assert!(encode_mcp_request(&request).is_ok());
    }

    #[test]
    fn request_round_trips_in_a_length_prefixed_frame() {
        let expected = request();
        let frame = encode_request(&expected).expect("request encodes");
        let actual = decode_request(&frame).expect("request decodes");
        assert_eq!(actual, expected);
        assert_eq!(u32::from_be_bytes(frame[..4].try_into().unwrap()) as usize, frame.len() - 4);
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
        let frame = encode_request(&current).expect("workspace request encodes");
        assert_eq!(decode_request(&frame).expect("workspace request decodes"), current);
    }

    #[tokio::test]
    async fn persistent_channel_reads_multiple_frames_then_clean_eof() {
        use tokio::io::AsyncWriteExt;

        let first = request();
        let mut second = request();
        second.execution_id = "exec_02".into();
        second.call_id = "call_02".into();
        let (mut writer, mut reader) = tokio::io::duplex(4096);
        write_request(&mut writer, &first).await.expect("first request writes");
        write_request(&mut writer, &second).await.expect("second request writes");
        writer.shutdown().await.expect("request stream closes cleanly");

        assert_eq!(read_request_or_eof(&mut reader).await.unwrap(), Some(first));
        assert_eq!(read_request_or_eof(&mut reader).await.unwrap(), Some(second));
        assert_eq!(read_request_or_eof(&mut reader).await.unwrap(), None);
    }

    #[tokio::test]
    async fn persistent_channel_rejects_partial_frame_at_eof() {
        use tokio::io::AsyncWriteExt;

        let (mut writer, mut reader) = tokio::io::duplex(16);
        writer.write_all(&[0, 0]).await.unwrap();
        writer.shutdown().await.unwrap();

        assert!(read_request_or_eof(&mut reader).await.unwrap_err().contains("frame length"));
    }

    #[test]
    fn filesystem_workers_require_a_read_only_workspace_capability() {
        let mut filesystem = request();
        filesystem.tool.workspace = WorkspaceAccess::ReadOnly;
        filesystem.tool.id = "example.read".into();
        filesystem.capabilities.workspace = WorkspaceAccess::ReadOnly;
        filesystem.capabilities.egress.clear();
        let encoded = encode_request(&filesystem).expect("read request encodes");
        assert_eq!(decode_request(&encoded).expect("read request decodes"), filesystem);

        filesystem.capabilities.workspace = WorkspaceAccess::None;
        assert!(encode_request(&filesystem).unwrap_err().contains("workspace rights"));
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
        let encoded = encode_request(&worker).expect("generic worker contract encodes");
        assert_eq!(decode_request(&encoded).expect("request decodes"), worker);

        let mut invalid = worker;
        invalid.capabilities.workspace = WorkspaceAccess::ReadOnly;
        assert!(encode_request(&invalid).unwrap_err().contains("workspace rights"));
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
        let frame = encode_response(&response).expect("response encodes");
        let decoded = decode_response(&frame).expect("response decodes");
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
    fn request_rejects_zero_limits_and_wrong_frame_lengths() {
        let mut invalid = request();
        invalid.capabilities.process_count = 0;
        assert!(encode_request(&invalid).is_err());

        let mut frame = encode_request(&request()).expect("valid request encodes");
        frame[3] = frame[3].wrapping_add(1);
        assert!(decode_request(&frame).is_err());
    }

    #[test]
    fn worker_contract_ids_and_bounds_are_validated_generically() {
        let mut invalid = request();
        invalid.tool.id = "UpperCase.worker".into();
        assert!(encode_request(&invalid).unwrap_err().contains("worker id"));

        invalid = request();
        invalid.tool.max_timeout_ms = 1_000;
        assert!(encode_request(&invalid).unwrap_err().contains("contract defaults"));

        invalid = request();
        invalid.tool.id = "custom.echo".into();
        invalid.tool.config = serde_json::json!({"setting": "value"});
        assert!(encode_request(&invalid).is_ok());
    }

    #[test]
    fn request_size_is_bounded_before_transport() {
        let mut oversized = request();
        oversized.input = Value::String("x".repeat(MAX_REQUEST_FRAME_BYTES));
        assert!(encode_request(&oversized).unwrap_err().contains("exceeds"));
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
        assert!(encode_request(&unsupported).unwrap_err().contains("unsupported worker protocol"));

        let mut value = serde_json::to_value(request()).expect("request serializes");
        value.as_object_mut().unwrap().insert("unexpected".into(), Value::Bool(true));
        let body = serde_json::to_vec(&value).expect("request JSON serializes");
        let mut frame = Vec::with_capacity(4 + body.len());
        frame.extend_from_slice(&(body.len() as u32).to_be_bytes());
        frame.extend_from_slice(&body);
        assert!(decode_request(&frame).unwrap_err().contains("unknown field"));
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

    #[tokio::test]
    async fn private_channel_transports_a_request_and_response() {
        use tokio::io::duplex;

        let request = request();
        let response = WorkerResponse {
            protocol: PROTOCOL_VERSION,
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            call_id: request.call_id.clone(),
            outcome: WorkerOutcome::Completed {
                output: ToolOutput { text: "fetched".into(), ..ToolOutput::default() },
            },
        };
        let (mut client, mut worker) = duplex(4096);
        let server = tokio::spawn(async move {
            let received = read_request(&mut worker).await.expect("worker reads request");
            let reply = WorkerResponse {
                protocol: PROTOCOL_VERSION,
                execution_id: received.execution_id.clone(),
                fence_generation: received.fence_generation,
                call_id: received.call_id.clone(),
                outcome: response.outcome,
            };
            write_response(&mut worker, &received, &reply).await.expect("worker writes response");
        });

        write_request(&mut client, &request).await.expect("client writes request");
        let _received = read_response(&mut client, &request).await.expect("client reads response");
        server.await.expect("worker task completes");
    }

    #[tokio::test]
    async fn private_channel_transports_an_egress_open_and_decision() {
        use tokio::io::duplex;

        let request = EgressOpenRequest {
            protocol: PROTOCOL_VERSION,
            execution_id: "exec_01".into(),
            fence_generation: 7,
            request_id: "open_01".into(),
            destination: NetworkDestination { host: "cdn.example.test".into(), port: 443 },
        };
        let (mut client, mut broker) = duplex(4096);
        let expected = request.clone();
        let server = tokio::spawn(async move {
            let received = read_egress_open(&mut broker).await.expect("broker reads open");
            assert_eq!(received, expected);
            let response = EgressOpenResponse {
                protocol: PROTOCOL_VERSION,
                execution_id: received.execution_id.clone(),
                fence_generation: received.fence_generation,
                request_id: received.request_id.clone(),
                status: EgressOpenStatus::Connected,
            };
            write_egress_open_response(&mut broker, &received, &response)
                .await
                .expect("broker writes decision");
        });

        write_egress_open(&mut client, &request).await.expect("worker writes open");
        let response =
            read_egress_open_response(&mut client, &request).await.expect("worker reads decision");
        assert_eq!(response.status, EgressOpenStatus::Connected);
        server.await.expect("broker task completes");
    }

    #[tokio::test]
    async fn socks5_connect_uses_the_private_broker_channel() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt, duplex};

        let echo_listener = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("echo listener binds");
        let port = echo_listener.local_addr().unwrap().port();
        let echo = tokio::spawn(async move {
            let (mut stream, _) = echo_listener.accept().await.expect("echo accepts");
            let mut bytes = [0; 4];
            stream.read_exact(&mut bytes).await.expect("echo reads");
            stream.write_all(&bytes).await.expect("echo writes");
        });

        let local_proxy = tokio::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .await
            .expect("local proxy listener binds");
        let mut client = tokio::net::TcpStream::connect(local_proxy.local_addr().unwrap())
            .await
            .expect("client connects to local proxy");
        let (accepted, _) = local_proxy.accept().await.expect("proxy accepts client");
        let (worker_broker, mut daemon_broker) = duplex(4096);
        let proxy = tokio::spawn(async move {
            serve_socks5_connection(accepted, worker_broker, "exec_socks", 11).await
        });
        let daemon = tokio::spawn(async move {
            let request = read_egress_open(&mut daemon_broker).await.expect("daemon reads open");
            assert_eq!(request.execution_id, "exec_socks");
            assert_eq!(request.fence_generation, 11);
            assert_eq!(request.destination, NetworkDestination { host: "127.0.0.1".into(), port });
            let response = EgressOpenResponse {
                protocol: PROTOCOL_VERSION,
                execution_id: request.execution_id.clone(),
                fence_generation: request.fence_generation,
                request_id: request.request_id.clone(),
                status: EgressOpenStatus::Connected,
            };
            write_egress_open_response(&mut daemon_broker, &request, &response)
                .await
                .expect("daemon writes allow decision");
            let mut remote = tokio::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port))
                .await
                .expect("fake broker connects admitted target");
            tokio::io::copy_bidirectional(&mut daemon_broker, &mut remote)
                .await
                .expect("fake broker relays stream");
        });

        client.write_all(&[5, 1, 0]).await.expect("client offers no-auth method");
        let mut method = [0; 2];
        client.read_exact(&mut method).await.expect("client reads method selection");
        assert_eq!(method, [5, 0]);
        client
            .write_all(&[5, 1, 0, 1, 127, 0, 0, 1, (port >> 8) as u8, port as u8])
            .await
            .expect("client sends CONNECT");
        let mut reply = [0; 10];
        client.read_exact(&mut reply).await.expect("client reads CONNECT result");
        assert_eq!(&reply[..2], &[5, 0]);
        client.write_all(b"ping").await.expect("client writes through proxy");
        let mut echoed = [0; 4];
        client.read_exact(&mut echoed).await.expect("client reads relayed response");
        assert_eq!(&echoed, b"ping");
        client.shutdown().await.expect("client closes proxy stream");

        proxy.await.expect("proxy task joins").expect("SOCKS connection succeeds");
        daemon.await.expect("daemon relay task joins");
        echo.await.expect("echo task joins");
    }

    #[tokio::test]
    async fn socks5_listener_is_loopback_and_uses_a_fresh_broker_channel() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt, duplex};

        let (broker_tx, mut broker_rx) = tokio::sync::mpsc::unbounded_channel();
        let proxy = start_socks5_proxy("exec_listener".into(), 13, move || {
            let broker_tx = broker_tx.clone();
            async move {
                let (worker, daemon) = duplex(4096);
                broker_tx.send(daemon).map_err(|error| error.to_string())?;
                Ok(worker)
            }
        })
        .await
        .expect("worker proxy starts");
        assert!(proxy.address().ip().is_loopback());

        let mut client = tokio::net::TcpStream::connect(proxy.address())
            .await
            .expect("client connects to loopback proxy");
        client.write_all(&[5, 1, 0]).await.expect("client offers no auth");
        let mut method = [0; 2];
        client.read_exact(&mut method).await.expect("client reads auth choice");
        assert_eq!(method, [5, 0]);
        client
            .write_all(&[5, 1, 0, 1, 1, 1, 1, 1, 1, 187])
            .await
            .expect("client asks for an ungranted host");

        let mut daemon = broker_rx.recv().await.expect("proxy opens a fresh broker stream");
        let request = read_egress_open(&mut daemon).await.expect("daemon reads the request");
        assert_eq!(request.execution_id, "exec_listener");
        assert_eq!(request.fence_generation, 13);
        assert_eq!(request.destination, NetworkDestination { host: "1.1.1.1".into(), port: 443 });
        let denied = EgressOpenResponse {
            protocol: PROTOCOL_VERSION,
            execution_id: request.execution_id.clone(),
            fence_generation: request.fence_generation,
            request_id: request.request_id.clone(),
            status: EgressOpenStatus::Denied,
        };
        write_egress_open_response(&mut daemon, &request, &denied)
            .await
            .expect("daemon sends denial");
        let mut reply = [0; 10];
        client.read_exact(&mut reply).await.expect("client reads SOCKS denial");
        assert_eq!(&reply[..2], &[5, 2]);

        proxy.shutdown().await;
    }

    #[tokio::test]
    async fn async_reader_rejects_oversized_frame_before_payload_arrives() {
        use tokio::io::{AsyncWriteExt, duplex};

        let (mut writer, mut reader) = duplex(8);
        writer
            .write_all(&((MAX_REQUEST_FRAME_BYTES as u32) + 1).to_be_bytes())
            .await
            .expect("length prefix writes");

        let error = read_request(&mut reader).await.unwrap_err();

        assert!(error.contains("exceeds"));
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
