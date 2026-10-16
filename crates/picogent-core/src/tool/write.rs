//! `write` — create or overwrite a file.

use super::{Tool, ToolContext, ToolOutput, object_schema, resolve_path};
use crate::error::{Error, Result};
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub struct WriteTool {
    formatter: super::formatter::Config,
}

impl WriteTool {
    pub fn new(formatter: super::formatter::Config) -> Self {
        WriteTool { formatter }
    }
}

impl Tool for WriteTool {
    fn name(&self) -> &'static str {
        "write"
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
        input.get("path").and_then(Value::as_str).map(|path| super::resolve_path(&ctx.cwd, path))
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let path = super::required_param("write", &input, "path")?;
            let content = super::required_param("write", &input, "content")?;
            let resolved = resolve_path(&ctx.cwd, &path);
            let existed = resolved.exists();
            let before = if existed {
                std::fs::read_to_string(&resolved).unwrap_or_default()
            } else {
                String::new()
            };

            if let Some(parent) = resolved.parent() {
                std::fs::create_dir_all(parent).map_err(|err| {
                    Error::tool(
                        "write",
                        format!("{}: {err}", super::display_path(&ctx.workspace_root, parent)),
                    )
                })?;
            }
            std::fs::write(&resolved, content.as_bytes()).map_err(|err| {
                Error::tool(
                    "write",
                    format!("{}: {err}", super::display_path(&ctx.workspace_root, &resolved)),
                )
            })?;

            // The project's own formatter, if it has one. A file the agent just
            // wrote in the wrong style fails the project's checks, and the next
            // turn spends its whole budget fixing formatting that was free to do
            // correctly here.
            //
            // `after` comes back off disk rather than being assumed equal to
            // `content`, because a formatter that changed nothing and one that
            // rewrote the file both succeed, and the model has to be told the
            // difference: an `after` it did not write is one it will not
            // recognise if it reads the file back.
            let formatted = super::formatter::for_path(&self.formatter, &resolved)
                .and_then(|plan| super::formatter::run(&plan, &resolved, &ctx.workspace_root));

            let mut text = format!(
                "{} {} ({} bytes)",
                if existed { "Updated" } else { "Created" },
                super::display_path(&ctx.workspace_root, &resolved),
                content.len()
            );
            if let Some(formatted) = &formatted {
                text.push_str(&format!(
                    "\nReformatted by {} — the file on disk differs from what was written.",
                    formatted.name
                ));
            }

            Ok(ToolOutput {
                text,
                attachments: Vec::new(),
                metadata: json!({
                    "path": super::display_path(&ctx.workspace_root, &resolved),
                    "absolutePath": resolved.to_string_lossy(),
                    "exists": existed,
                    "added": content.lines().count(),
                    "removed": before.lines().count(),
                    "before": before,
                    "after": formatted.as_ref().map_or(content.clone(), |f| f.content.clone()),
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
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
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
