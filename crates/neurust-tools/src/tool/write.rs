//! `write`: create or overwrite a file.

use super::{
    Tool, ToolContext, ToolOutput, object_schema, resolve_path, workspace_capability_path,
};
use futures_util::future::BoxFuture;
use neurust_core::error::{Error, Result};
use serde_json::{Value, json};
use std::fmt::Write;
use std::path::{Path, PathBuf};

pub struct WriteTool {
    formatter: super::formatter::Config,
}

impl WriteTool {
    #[must_use]
    pub fn new(formatter: super::formatter::Config) -> Self {
        WriteTool { formatter }
    }

    /// The formatter this tool was built with.
    ///
    /// Public so that a configuration can be checked against what the tool
    /// actually holds: a setting that parses and is then discarded is a
    /// setting that looks like it works.
    #[must_use]
    pub fn formatter(&self) -> &super::formatter::Config {
        &self.formatter
    }
}

impl Tool for WriteTool {
    fn name(&self) -> &'static str {
        "write"
    }

    fn worker_spec(&self) -> Option<neurust_core::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::WRITE,
            json!({"formatter": self.formatter}),
            neurust_core::tool::worker::WorkspaceAccess::ReadWrite,
            512 * 1024 * 1024,
            16,
            2 * 1024 * 1024,
            30_000,
            120_000,
        ))
    }

    fn workspace_write_paths(&self, ctx: &ToolContext, input: &Value) -> Vec<PathBuf> {
        self.boundary_path(ctx, input).into_iter().collect()
    }

    fn network_access(
        &self,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> neurust_core::tool::NetworkAccess {
        neurust_core::tool::NetworkAccess::None
    }

    fn description(&self) -> &'static str {
        "Create a new file or overwrite an existing one. Parent directories are created automatically."
    }

    fn guidance(&self) -> &'static str {
        "Create or overwrite a file. Prefer `edit` for changing part of an existing file."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "path": {"type": "string", "description": "Absolute path, or a path relative to the working directory."},
                "content": {"type": "string", "description": "Full file content."}
            }),
            &["path", "content"],
        )
    }

    fn permission_resources(&self, ctx: &ToolContext, input: &Value) -> Vec<String> {
        input
            .get("path")
            .and_then(Value::as_str)
            .map(|path| vec![super::path_resource(ctx, path)])
            .unwrap_or_default()
    }

    fn boundary_path(&self, ctx: &ToolContext, input: &Value) -> Option<PathBuf> {
        input
            .get("path")
            .and_then(Value::as_str)
            .map(|path| super::resolve_path(&ctx.cwd, ctx.identity.paths().home(), path))
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let path = super::required_param("write", &input, "path")?;
            let content = super::required_param("write", &input, "content")?;
            let resolved = resolve_path(&ctx.cwd, ctx.identity.paths().home(), &path);
            let capability_path = ctx
                .workspace_fs
                .as_ref()
                .map(|_| workspace_capability_path(ctx, &resolved, "write"))
                .transpose()?;
            let (existed, original) = if let (Some(workspace_fs), Some(workspace_path)) =
                (&ctx.workspace_fs, &capability_path)
            {
                match workspace_fs.metadata(workspace_path) {
                    Ok(metadata)
                        if metadata.kind == neurust_core::tool::WorkspaceEntryKind::Directory =>
                    {
                        return Err(Error::tool(
                            "write",
                            format!(
                                "{}: target is a directory",
                                super::display_path(&ctx.workspace_root, &resolved)
                            ),
                        ));
                    }
                    Ok(_) => {
                        let bytes = workspace_fs.read_file(workspace_path).map_err(|err| {
                            Error::tool(
                                "write",
                                format!(
                                    "{}: {err}",
                                    super::display_path(&ctx.workspace_root, &resolved)
                                ),
                            )
                        })?;
                        let original = String::from_utf8(bytes)
                            .map(|text| crate::util::bom::split(&text))
                            .unwrap_or_default();
                        (true, original)
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        (false, crate::util::bom::Bom::default())
                    }
                    Err(err) => {
                        return Err(Error::tool(
                            "write",
                            format!(
                                "{}: {err}",
                                super::display_path(&ctx.workspace_root, &resolved)
                            ),
                        ));
                    }
                }
            } else {
                let existed = resolved.exists();
                let original = if existed {
                    crate::util::bom::read_or_empty(&resolved)
                } else {
                    crate::util::bom::Bom::default()
                };
                (existed, original)
            };

            if let (Some(workspace_fs), Some(workspace_path)) =
                (&ctx.workspace_fs, &capability_path)
            {
                if let Some(parent) = workspace_path.as_path().parent()
                    && !parent.as_os_str().is_empty()
                {
                    let parent = neurust_core::tool::WorkspacePath::new(parent).map_err(|err| {
                        Error::tool(
                            "write",
                            format!(
                                "{}: {err}",
                                super::display_path(&ctx.workspace_root, &resolved)
                            ),
                        )
                    })?;
                    workspace_fs.create_dir_all(&parent).map_err(|err| {
                        Error::tool(
                            "write",
                            format!(
                                "{}: {err}",
                                super::display_path(&ctx.workspace_root, &resolved)
                            ),
                        )
                    })?;
                }
            } else if let Some(parent) = resolved.parent() {
                std::fs::create_dir_all(parent).map_err(|err| {
                    Error::tool(
                        "write",
                        format!("{}: {err}", super::display_path(&ctx.workspace_root, parent)),
                    )
                })?;
            }
            // A marker in the model's content is honoured; one the model omitted
            // but the file already had is kept. Without this, rewriting a BOM'd
            // file silently rewrote its first three bytes, the model read the
            // file through `read`, which never showed it a marker, so it had no
            // way to ask for that and no way to see it happen.
            let incoming = crate::util::bom::split(&content);
            let marked = crate::util::bom::Bom::new(
                incoming.text.clone(),
                crate::util::bom::keep(Some(&original), &incoming),
            );
            if let (Some(workspace_fs), Some(workspace_path)) =
                (&ctx.workspace_fs, &capability_path)
            {
                workspace_fs
                    .write_atomic(
                        workspace_path,
                        crate::util::bom::join(&marked.text, marked.bom).as_bytes(),
                    )
                    .map_err(|err| {
                        Error::tool(
                            "write",
                            format!(
                                "{}: {err}",
                                super::display_path(&ctx.workspace_root, &resolved)
                            ),
                        )
                    })?;
            } else {
                crate::util::bom::write(&resolved, &marked).map_err(|err| {
                    Error::tool(
                        "write",
                        format!("{}: {err}", super::display_path(&ctx.workspace_root, &resolved)),
                    )
                })?;
            }

            // Format with the project's own formatter, if it has one: a file the
            // agent just wrote in the wrong style fails the project's checks.
            //
            // `after` comes back off disk because a formatter that changed
            // nothing and one that rewrote the file both succeed, and the model
            // has to be told which happened.
            // Formatter execution still uses path-based subprocess arguments.
            // Keep it out of capability-backed calls until it has its own
            // sandboxed worker contract.
            let formatted = if ctx.workspace_fs.is_none() {
                super::formatter::format_file(
                    &self.formatter,
                    &resolved,
                    &ctx.workspace_root,
                    marked.bom,
                )
            } else {
                None
            };

            let mut text = format!(
                "{} {} ({} bytes)",
                if existed { "Updated" } else { "Created" },
                super::display_path(&ctx.workspace_root, &resolved),
                marked.text.len()
            );
            if ctx.workspace_fs.is_some()
                && super::formatter::for_path(&self.formatter, &resolved).is_some()
            {
                text.push_str("\nConfigured formatter skipped: no capability-safe formatter worker is available.");
            }
            if let Some(formatted) = &formatted {
                write!(
                    text,
                    "\nReformatted by {} — the file on disk differs from what was written.",
                    formatted.name
                )
                .ok();
            }

            Ok(ToolOutput {
                text,
                attachments: Vec::new(),
                metadata: json!({
                    "path": super::display_path(&ctx.workspace_root, &resolved),
                    "absolutePath": resolved.to_string_lossy(),
                    "exists": existed,
                    "bom": marked.bom,
                    "beforeBom": original.bom,
                    "afterBom": marked.bom,
                    "added": marked.text.lines().count(),
                    "removed": original.text.lines().count(),
                    // Both halves split, so the diff the view renders is
                    // comparable. A marker on one side and not the other would
                    // show line 1 as changed by a write that only ever replaced
                    // the text.
                    "before": original.text,
                    "after": crate::util::bom::split(
                        formatted.as_ref().map_or(marked.text.as_str(), |f| f.content.as_str())
                    ).text,
                    "formatted": formatted.as_ref().map(|f| f.name),
                }),
            })
        })
    }
}

pub fn parent_directories(path: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut current = path.parent().map(Path::to_path_buf);
    while let Some(dir) = current {
        out.push(dir.clone());
        current = dir.parent().map(Path::to_path_buf);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolContext;
    use std::fs;

    fn ctx(cwd: &Path) -> ToolContext {
        ToolContext {
            workspace_fs: None,
            identity: std::sync::Arc::new(neurust_core::identity::Identity::anonymous()),
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            session_id: "ses_1".to_string(),
            message_id: "msg_1".to_string(),
            call_id: "call_1".to_string(),
            agent: neurust_core::agent::Agent::fallback(),
            cwd: cwd.to_path_buf(),
            workspace_root: cwd.to_path_buf(),
            bus: neurust_core::bus::Bus::new(8),
            permissions: None,
        }
    }

    #[tokio::test]
    async fn creates_files_and_parents() {
        let dir = tempfile::tempdir().unwrap();
        let context = ctx(dir.path());
        let output = WriteTool::new(Default::default())
            .execute(&context, json!({"path": "src/app/main.rs", "content": "fn main() {}"}))
            .await
            .unwrap();
        assert!(output.text.contains("Created"));
        assert_eq!(fs::read_to_string(dir.path().join("src/app/main.rs")).unwrap(), "fn main() {}");
        assert_eq!(output.metadata["added"], 1);
        assert_eq!(output.metadata["removed"], 0);
    }

    #[tokio::test]
    async fn writes_through_the_injected_workspace_capability() {
        let dir = tempfile::tempdir().unwrap();
        let mut context = ctx(dir.path());
        let workspace_fs = std::sync::Arc::new(
            crate::tool::read::tests::MemoryWorkspaceFs::with_file("src/old.txt", b"old".to_vec()),
        );
        context.workspace_fs = Some(workspace_fs.clone());

        let output = WriteTool::new(Default::default())
            .execute(&context, json!({"path": "src/app/new.txt", "content": "new"}))
            .await
            .unwrap();
        assert!(output.text.contains("Created"));
        assert_eq!(workspace_fs.file("src/app/new.txt"), b"new");
        assert!(!dir.path().join("src/app/new.txt").exists());
    }

    #[tokio::test]
    async fn capability_write_preserves_an_existing_bom() {
        let dir = tempfile::tempdir().unwrap();
        let mut context = ctx(dir.path());
        let workspace_fs =
            std::sync::Arc::new(crate::tool::read::tests::MemoryWorkspaceFs::with_file(
                "marked.txt",
                b"\xef\xbb\xbfold".to_vec(),
            ));
        context.workspace_fs = Some(workspace_fs.clone());

        WriteTool::new(Default::default())
            .execute(&context, json!({"path": "marked.txt", "content": "new"}))
            .await
            .unwrap();
        assert_eq!(workspace_fs.file("marked.txt"), b"\xef\xbb\xbfnew");
    }

    #[tokio::test]
    async fn capability_writes_reject_paths_outside_the_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let mut context = ctx(dir.path());
        context.workspace_fs =
            Some(std::sync::Arc::new(crate::tool::read::tests::MemoryWorkspaceFs::with_file(
                "inside.txt",
                b"inside".to_vec(),
            )));
        let error = WriteTool::new(Default::default())
            .execute(&context, json!({"path": "../outside.txt", "content": "bad"}))
            .await
            .unwrap_err();
        assert!(error.to_string().contains("outside the workspace capability"));
    }

    #[tokio::test]
    async fn overwrites_are_reported_as_updates_with_a_diff() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.txt"), "old").unwrap();
        let context = ctx(dir.path());
        let output = WriteTool::new(Default::default())
            .execute(&context, json!({"path": "a.txt", "content": "new\nlines"}))
            .await
            .unwrap();
        assert!(output.text.contains("Updated"));
        assert_eq!(output.metadata["before"], "old");
        assert_eq!(output.metadata["after"], "new\nlines");
        assert_eq!(output.metadata["exists"], true);
    }

    #[test]
    fn parent_directories_walk_up() {
        let path = Path::new("/a/b/c/file.rs");
        let parents = parent_directories(path);
        assert_eq!(parents[0], PathBuf::from("/a/b/c"));
        assert_eq!(*parents.last().unwrap(), PathBuf::from("/"));
    }
}
