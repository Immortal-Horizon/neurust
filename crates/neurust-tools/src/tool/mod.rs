//! The built-in tools.
//!
//! Each module is one tool. They implement the engine's [`Tool`] trait, and the
//! engine knows nothing else about them.
//!
//! The protocol itself, the trait, the context a tool runs in, and the helpers
//! every path-taking tool shares, lives in the engine and is re-exported here so
//! a tool file reads as one thing.
//!
//! [`Tool`]: neurust_core::tool::Tool

pub mod edit;
pub mod formatter;
pub mod glob;
pub mod grep;
pub mod patch;
pub mod question;
pub mod read;
pub mod sandbox;
pub mod shell;
pub mod skill;
pub mod task;
pub mod webfetch;
pub mod websearch;
#[cfg(unix)]
pub(crate) mod workspace_fs;
#[cfg(windows)]
#[path = "workspace_fs_windows.rs"]
pub(crate) mod workspace_fs;
mod workspace_walk;
pub mod write;

/// Creates the descriptor-backed, read-only workspace capability used when
/// loading project instructions into a session prompt.
#[cfg(any(unix, windows))]
pub fn open_read_only_workspace_fs(
    root: &std::path::Path,
) -> std::io::Result<std::sync::Arc<dyn neurust_core::tool::WorkspaceFs>> {
    workspace_fs::open_read_only_workspace_fs(root)
}

/// Creates a workspace filesystem capability rooted at the host-supplied path.
/// The host's operating-system sandbox must enforce confinement to that root;
/// this capability additionally enforces tool-level workspace rights.
#[cfg(windows)]
pub fn open_workspace_fs(
    root: &std::path::Path,
    workspace_origin: &std::path::Path,
    access: neurust_core::tool::worker::WorkspaceAccess,
    target: Option<neurust_core::tool::WorkspacePath>,
    sensitive_read_paths: Vec<neurust_core::tool::WorkspacePath>,
    external_roots: Vec<neurust_core::tool::worker::ExternalWorkspaceRoot>,
    allow_hardlink_writes: bool,
) -> std::io::Result<std::sync::Arc<dyn neurust_core::tool::WorkspaceFs>> {
    workspace_fs::open_workspace_fs(
        root,
        workspace_origin,
        access,
        target,
        sensitive_read_paths,
        external_roots,
        allow_hardlink_writes,
    )
}

/// A separately admitted filesystem root supplied as an already-opened
/// descriptor. The descriptor must refer to the exact file or directory named
/// by `root`; its OS rights must be no broader than the worker's admitted access.
#[cfg(unix)]
pub struct OpenedWorkspaceRoot {
    pub descriptor: std::fs::File,
    pub root: neurust_core::tool::worker::ExternalWorkspaceRoot,
}

/// Filesystem rights and policy installed in a worker's workspace capability.
#[cfg(unix)]
pub struct WorkspaceFsGrant {
    pub access: neurust_core::tool::worker::WorkspaceAccess,
    pub target: Option<neurust_core::tool::WorkspacePath>,
    pub sensitive_read_paths: Vec<neurust_core::tool::WorkspacePath>,
    pub external_roots: Vec<OpenedWorkspaceRoot>,
    pub allow_hardlink_writes: bool,
}

/// Builds a workspace filesystem capability from a directory descriptor that
/// a trusted sandbox launcher opened before restricting the worker.
///
/// The descriptor is the authority for filesystem operations; `visible_root`
/// and `workspace_origin` are used only to interpret absolute symlinks and
/// diagnostics. Symlinks outside the workspace remain denied unless a matching
/// opened root is supplied to [`workspace_fs_from_open_roots`]. A `None` access
/// level must be represented by omitting the filesystem capability entirely.
#[cfg(unix)]
pub fn workspace_fs_from_open_root(
    root: std::fs::File,
    visible_root: &std::path::Path,
    workspace_origin: &std::path::Path,
    access: neurust_core::tool::worker::WorkspaceAccess,
    target: Option<neurust_core::tool::WorkspacePath>,
    sensitive_read_paths: Vec<neurust_core::tool::WorkspacePath>,
) -> std::io::Result<std::sync::Arc<dyn neurust_core::tool::WorkspaceFs>> {
    workspace_fs_from_open_roots(
        root,
        visible_root,
        workspace_origin,
        access,
        target,
        sensitive_read_paths,
        Vec::new(),
    )
}

/// Builds a workspace filesystem capability from a workspace descriptor and
/// separately opened roots. Each root keeps its own origin, alias and file or
/// directory scope. Exact-file roots allow in-place writes but not rename or
/// unlink; directory roots allow access only below their admitted alias.
#[cfg(unix)]
pub fn workspace_fs_from_open_roots(
    root: std::fs::File,
    visible_root: &std::path::Path,
    workspace_origin: &std::path::Path,
    access: neurust_core::tool::worker::WorkspaceAccess,
    target: Option<neurust_core::tool::WorkspacePath>,
    sensitive_read_paths: Vec<neurust_core::tool::WorkspacePath>,
    external_roots: Vec<OpenedWorkspaceRoot>,
) -> std::io::Result<std::sync::Arc<dyn neurust_core::tool::WorkspaceFs>> {
    workspace_fs_from_open_roots_with_policy(
        root,
        visible_root,
        workspace_origin,
        WorkspaceFsGrant {
            access,
            target,
            sensitive_read_paths,
            external_roots,
            allow_hardlink_writes: false,
        },
    )
}

/// Builds a descriptor-backed workspace capability with an explicit
/// hard-link write decision. The default constructor denies in-place writes to
/// multiply linked exact-file roots.
#[cfg(unix)]
pub fn workspace_fs_from_open_roots_with_policy(
    root: std::fs::File,
    visible_root: &std::path::Path,
    workspace_origin: &std::path::Path,
    grant: WorkspaceFsGrant,
) -> std::io::Result<std::sync::Arc<dyn neurust_core::tool::WorkspaceFs>> {
    let WorkspaceFsGrant {
        access,
        target,
        sensitive_read_paths,
        external_roots,
        allow_hardlink_writes,
    } = grant;
    let rights = match (access, target) {
        (neurust_core::tool::worker::WorkspaceAccess::None, _) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "workspace access is disabled",
            ));
        }
        (neurust_core::tool::worker::WorkspaceAccess::ReadOnly, None) => {
            workspace_fs::Rights::ReadOnly
        }
        (neurust_core::tool::worker::WorkspaceAccess::ReadWrite, None) => {
            workspace_fs::Rights::ReadWrite
        }
        (neurust_core::tool::worker::WorkspaceAccess::TargetWrite, Some(target)) => {
            workspace_fs::Rights::TargetWrite(target)
        }
        (neurust_core::tool::worker::WorkspaceAccess::TargetWrite, None) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "target-write access requires a target path",
            ));
        }
        (_, Some(_)) => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "a target path is valid only for target-write access",
            ));
        }
    };

    workspace_fs::from_open_roots_policy(
        root,
        visible_root,
        workspace_origin,
        rights,
        sensitive_read_paths,
        external_roots,
        allow_hardlink_writes,
    )
}

pub use neurust_core::tool::{
    Attachment, AttachmentKind, CappedBuffer, Tool, ToolContext, ToolOutput, collect_capped,
    display_path, normalize, object_schema, ok, path_resource, required_param, resolve_path,
};

pub(crate) fn workspace_capability_path(
    ctx: &ToolContext,
    path: &std::path::Path,
    tool: &'static str,
) -> neurust_core::error::Result<neurust_core::tool::WorkspacePath> {
    let relative = path.strip_prefix(&ctx.workspace_root).map_err(|_| {
        neurust_core::error::Error::tool(
            tool,
            format!(
                "{}: path is outside the workspace capability",
                display_path(&ctx.workspace_root, path)
            ),
        )
    })?;
    neurust_core::tool::WorkspacePath::new(relative).map_err(|err| {
        neurust_core::error::Error::tool(
            tool,
            format!("{}: {err}", display_path(&ctx.workspace_root, path)),
        )
    })
}
