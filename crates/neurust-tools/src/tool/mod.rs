//! The built-in tools.
//!
//! Each module is one tool. They implement the engine's [`Tool`] trait, and the
//! engine knows nothing else about them.
//!
//! The protocol itself, the trait, the context a tool runs in, and the helpers
//! every path-taking tool shares, lives in the engine and is re-exported here so
//! a tool file reads as one thing.
//!
//! [`Tool`]: neurust::tool::Tool

pub mod browser;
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
pub(crate) mod workspace_fs;
mod workspace_walk;
pub mod write;

/// Creates the descriptor-backed, read-only workspace capability used when
/// loading project instructions into a session prompt.
#[cfg(unix)]
pub fn open_read_only_workspace_fs(
    root: &std::path::Path,
) -> std::io::Result<std::sync::Arc<dyn neurust::tool::WorkspaceFs>> {
    workspace_fs::open_read_only_workspace_fs(root)
}

pub use neurust::tool::{
    Attachment, AttachmentKind, CappedBuffer, Tool, ToolContext, ToolOutput, collect_capped,
    display_path, normalize, object_schema, ok, path_resource, required_param, resolve_path,
};

pub(crate) fn workspace_capability_path(
    ctx: &ToolContext,
    path: &std::path::Path,
    tool: &'static str,
) -> neurust::error::Result<neurust::tool::WorkspacePath> {
    let relative = path.strip_prefix(&ctx.workspace_root).map_err(|_| {
        neurust::error::Error::tool(
            tool,
            format!(
                "{}: path is outside the workspace capability",
                display_path(&ctx.workspace_root, path)
            ),
        )
    })?;
    neurust::tool::WorkspacePath::new(relative).map_err(|err| {
        neurust::error::Error::tool(
            tool,
            format!("{}: {err}", display_path(&ctx.workspace_root, path)),
        )
    })
}
