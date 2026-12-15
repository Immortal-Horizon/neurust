//! `glob`: find files by pattern.

use super::{Tool, ToolContext, ToolOutput, object_schema, resolve_path};
use crate::util::{GlobOptions, glob_paths};
use futures_util::future::BoxFuture;
use neurust_core::error::{Error, Result};
use serde_json::{Value, json};

pub struct GlobTool;

impl Tool for GlobTool {
    fn name(&self) -> &'static str {
        "glob"
    }

    fn worker_spec(&self) -> Option<neurust_core::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::GLOB,
            Value::Null,
            neurust_core::tool::worker::WorkspaceAccess::ReadOnly,
            512 * 1024 * 1024,
            1,
            2 * 1024 * 1024,
            30_000,
            120_000,
        ))
    }

    fn network_access(
        &self,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> neurust_core::tool::NetworkAccess {
        neurust_core::tool::NetworkAccess::None
    }

    fn description(&self) -> &'static str {
        "Find files and directories matching a glob pattern, respecting .gitignore."
    }

    fn guidance(&self) -> &'static str {
        "Find files by glob pattern (e.g. `src/**/*.ts`). Returns paths, newest-ordered by directory."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "pattern": {"type": "string", "description": "Glob pattern such as **/*.rs or src/components/*.tsx."},
                "path": {"type": "string", "description": "Directory to search in. Defaults to the working directory."},
                "hidden": {"type": "boolean", "description": "Include dotfiles and dot-directories.", "default": false},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 100}
            }),
            &["pattern"],
        )
    }

    fn permission_resources(&self, ctx: &ToolContext, input: &Value) -> Vec<String> {
        // The search root is the boundary; the pattern is matched, not opened.
        input
            .get("path")
            .and_then(Value::as_str)
            .map(|path| vec![super::path_resource(ctx, path)])
            .unwrap_or_default()
    }

    fn boundary_path(&self, ctx: &ToolContext, input: &Value) -> Option<std::path::PathBuf> {
        Some(match input.get("path").and_then(Value::as_str) {
            Some(path) => super::resolve_path(&ctx.cwd, ctx.identity.paths().home(), path),
            None => super::normalize(&ctx.cwd),
        })
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let pattern = super::required_param("glob", &input, "pattern")?;
            let root = match input.get("path").and_then(Value::as_str) {
                Some(path) => resolve_path(&ctx.cwd, ctx.identity.paths().home(), path),
                None => ctx.cwd.clone(),
            };
            let limit =
                input.get("limit").and_then(Value::as_u64).unwrap_or(100).clamp(1, 1000) as usize;
            let options = GlobOptions {
                include_hidden: input.get("hidden").and_then(Value::as_bool).unwrap_or(false),
                ..GlobOptions::default()
            };

            let found: Vec<(std::path::PathBuf, bool)> = if ctx.workspace_fs.is_some() {
                let entries = super::workspace_walk::enumerate(ctx, &root, &options, "glob")?;
                let matcher = crate::util::glob::build_matcher(&pattern);
                let absolute =
                    pattern.starts_with('/') || pattern.starts_with('\\') || pattern.contains(':');
                let mut matches: Vec<_> = entries
                    .into_iter()
                    .filter(|entry| {
                        if entry.path == root {
                            return false;
                        }
                        let candidate = if absolute {
                            entry.path.as_path()
                        } else {
                            entry.path.strip_prefix(&root).unwrap_or(&entry.path)
                        };
                        matcher.as_ref().is_some_and(|matcher| {
                            matcher.is_match(candidate) || matcher.is_match(&entry.path)
                        })
                    })
                    .map(|entry| {
                        (
                            entry.path,
                            entry.kind == neurust_core::tool::WorkspaceEntryKind::Directory,
                        )
                    })
                    .collect();
                matches.sort_by(|left, right| match (left.1, right.1) {
                    (true, false) => std::cmp::Ordering::Greater,
                    (false, true) => std::cmp::Ordering::Less,
                    _ => left.0.cmp(&right.0),
                });
                matches.truncate(limit);
                matches
            } else {
                if !root.exists() {
                    return Err(Error::tool(
                        "glob",
                        format!(
                            "{} does not exist",
                            super::display_path(&ctx.workspace_root, &root)
                        ),
                    ));
                }
                glob_paths(&root, &pattern, limit.saturating_add(128), &options)
                    .into_iter()
                    .filter(|path| {
                        !neurust_core::tool::worker::is_sensitive_workspace_file(
                            &ctx.workspace_root,
                            path,
                        )
                    })
                    .take(limit)
                    .map(|path| {
                        let is_dir = path.is_dir();
                        (path, is_dir)
                    })
                    .collect()
            };
            let mut out = String::new();
            for (path, is_dir) in &found {
                out.push_str(&super::display_path(&root, path));
                if *is_dir {
                    out.push('/');
                }
                out.push('\n');
            }
            if found.is_empty() {
                out.push_str("No files matched\n");
            }
            Ok(ToolOutput {
                text: out,
                attachments: Vec::new(),
                metadata: json!({
                    "count": found.len(),
                    "files": found.iter().map(|(path, _)| super::display_path(&root, path)).collect::<Vec<_>>(),
                    "pattern": pattern,
                }),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolContext;
    use std::fs;

    fn ctx(cwd: &std::path::Path) -> ToolContext {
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
    async fn finds_files_by_extension() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/lib.rs"), "fn a() {}").unwrap();
        fs::write(dir.path().join("Cargo.toml"), "").unwrap();
        let context = ctx(dir.path());
        let output = GlobTool.execute(&context, json!({"pattern": "**/*.rs"})).await.unwrap();
        assert!(output.text.contains("src/lib.rs"));
        assert!(!output.text.contains("Cargo.toml"));
    }

    #[tokio::test]
    async fn reports_no_matches() {
        let dir = tempfile::tempdir().unwrap();
        let context = ctx(dir.path());
        let output = GlobTool.execute(&context, json!({"pattern": "**/*.nomatch"})).await.unwrap();
        assert_eq!(output.metadata["count"], 0);
        assert!(output.text.contains("No files matched"));
    }

    #[tokio::test]
    async fn hidden_files_require_an_opt_in() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(".hidden.rs"), "x").unwrap();
        let context = ctx(dir.path());
        assert_eq!(
            GlobTool.execute(&context, json!({"pattern": "*.rs"})).await.unwrap().metadata["count"],
            0
        );
        assert_eq!(
            GlobTool
                .execute(&context, json!({"pattern": "*.rs", "hidden": true}))
                .await
                .unwrap()
                .metadata["count"],
            1
        );
    }

    #[tokio::test]
    async fn secret_files_stay_hidden_even_when_dotfiles_are_included() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(".env"), "TOKEN=secret").unwrap();
        fs::write(dir.path().join(".env.example"), "TOKEN=").unwrap();
        let context = ctx(dir.path());
        let output =
            GlobTool.execute(&context, json!({"pattern": "**/*", "hidden": true})).await.unwrap();
        assert!(!output.text.contains(".env\n"));
        assert!(output.text.contains(".env.example"));
    }

    #[tokio::test]
    async fn a_missing_root_is_a_tool_error() {
        let dir = tempfile::tempdir().unwrap();
        let context = ctx(dir.path());
        assert!(GlobTool.execute(&context, json!({"pattern": "*", "path": "nope"})).await.is_err());
    }

    #[tokio::test]
    async fn traverses_the_workspace_capability_and_respects_ignore_and_secret_rules() {
        let dir = tempfile::tempdir().unwrap();
        let files = std::sync::Arc::new(crate::tool::read::tests::MemoryWorkspaceFs::with_files([
            (".gitignore".into(), b"ignored/\n".to_vec()),
            ("src/lib.rs".into(), b"fn main() {}".to_vec()),
            ("ignored/generated.rs".into(), b"generated".to_vec()),
            (".hidden.rs".into(), b"hidden".to_vec()),
            (".env".into(), b"secret".to_vec()),
        ]));
        let mut context = ctx(dir.path());
        context.workspace_fs = Some(files);

        let output = GlobTool.execute(&context, json!({"pattern": "**/*.rs"})).await.unwrap();

        assert_eq!(output.metadata["count"], 1);
        assert!(output.text.contains("src/lib.rs"));
        assert!(!output.text.contains("generated.rs"));
        assert!(!output.text.contains(".hidden.rs"));
        assert!(!output.text.contains(".env"));
    }
}
