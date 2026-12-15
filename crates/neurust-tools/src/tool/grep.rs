//! `grep`: search file contents, honoring .gitignore.

use super::{Tool, ToolContext, ToolOutput, object_schema, resolve_path};
use crate::util::GlobOptions;
use futures_util::future::BoxFuture;
use ignore::WalkBuilder;
use neurust_core::error::{Error, Result};
use regex::RegexBuilder;
use serde_json::{Value, json};
use std::fmt::Write;

pub struct GrepTool;

impl Tool for GrepTool {
    fn name(&self) -> &'static str {
        "grep"
    }

    fn worker_spec(&self) -> Option<neurust_core::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::GREP,
            Value::Null,
            neurust_core::tool::worker::WorkspaceAccess::ReadOnly,
            512 * 1024 * 1024,
            1,
            4 * 1024 * 1024,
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
        "Search file contents with a regular expression. Ignores binary files and .gitignore entries."
    }

    fn guidance(&self) -> &'static str {
        "Search file contents with a regex. Combine with `include` (e.g. `*.rs`) to narrow the search."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "pattern": {"type": "string", "description": "Regular expression to search for."},
                "path": {"type": "string", "description": "Directory or file to search. Defaults to the working directory."},
                "include": {"type": "string", "description": "Glob limiting which files are searched, e.g. *.ts."},
                "literal": {"type": "boolean", "description": "Treat the pattern as a literal string.", "default": false},
                "caseSensitive": {"type": "boolean", "default": true},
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
            let pattern = super::required_param("grep", &input, "pattern")?;
            let root = match input.get("path").and_then(Value::as_str) {
                Some(path) => resolve_path(&ctx.cwd, ctx.identity.paths().home(), path),
                None => ctx.cwd.clone(),
            };
            if ctx.workspace_fs.is_none() && !root.exists() {
                return Err(Error::tool(
                    "grep",
                    format!("{} does not exist", super::display_path(&ctx.workspace_root, &root)),
                ));
            }

            let literal = input.get("literal").and_then(Value::as_bool).unwrap_or(false);
            let case_sensitive =
                input.get("caseSensitive").and_then(Value::as_bool).unwrap_or(true);
            let expression = if literal { regex::escape(&pattern) } else { pattern.clone() };
            let regex = RegexBuilder::new(&expression)
                .case_insensitive(!case_sensitive)
                .build()
                .map_err(|err| Error::tool("grep", format!("invalid pattern: {err}")))?;

            let limit =
                input.get("limit").and_then(Value::as_u64).unwrap_or(100).clamp(1, 1000) as usize;
            let include = input.get("include").and_then(Value::as_str).map(str::to_string);
            let include_regex = include
                .as_deref()
                .map(|pattern| crate::util::glob::build_matcher(pattern).ok_or(()))
                .transpose()
                .map_err(|_| {
                    Error::tool(
                        "grep",
                        format!("invalid include pattern: {}", include.clone().unwrap_or_default()),
                    )
                })?;

            let options = GlobOptions {
                include_hidden: false,
                respect_gitignore: true,
                follow_symlinks: false,
                max_depth: Some(20),
            };
            let mut out = String::new();
            let mut matches = Vec::new();
            let mut truncated = false;

            let files: Vec<std::path::PathBuf> = if ctx.workspace_fs.is_some() {
                let mut files: Vec<_> =
                    super::workspace_walk::enumerate(ctx, &root, &options, "grep")?
                        .into_iter()
                        .filter(|entry| entry.kind == neurust_core::tool::WorkspaceEntryKind::File)
                        .filter(|path| {
                            include_regex
                                .as_ref()
                                .map(|matcher| {
                                    matcher.is_match(super::display_path(&root, &path.path))
                                })
                                .unwrap_or(true)
                        })
                        .map(|entry| entry.path)
                        .collect();
                files.sort();
                files
            } else if root.is_file() {
                if neurust_core::tool::worker::is_sensitive_workspace_file(
                    &ctx.workspace_root,
                    &root,
                ) {
                    Vec::new()
                } else {
                    vec![root.clone()]
                }
            } else {
                // Built from `options` rather than by hand beside it, so the
                // walk settings have one source and cannot disagree.
                let mut builder = WalkBuilder::new(&root);
                builder
                    .hidden(!options.include_hidden)
                    .git_ignore(options.respect_gitignore)
                    .follow_links(options.follow_symlinks)
                    .require_git(false);
                if let Some(depth) = options.max_depth {
                    builder.max_depth(Some(depth));
                }
                builder
                    .build()
                    .filter_map(|entry| entry.ok())
                    .filter(|entry| entry.file_type().is_some_and(|kind| kind.is_file()))
                    .map(|entry| entry.path().to_path_buf())
                    .filter(|path| {
                        !neurust_core::tool::worker::is_sensitive_workspace_file(
                            &ctx.workspace_root,
                            path,
                        )
                    })
                    .filter(|path| {
                        include_regex
                            .as_ref()
                            .map(|matcher| matcher.is_match(super::display_path(&root, path)))
                            .unwrap_or(true)
                    })
                    .collect()
            };

            'outer: for path in files {
                let text = if let Some(workspace_fs) = &ctx.workspace_fs {
                    let Ok(relative) = super::workspace_capability_path(ctx, &path, "grep") else {
                        continue;
                    };
                    workspace_fs
                        .read_file(&relative)
                        .ok()
                        .and_then(|bytes| String::from_utf8(bytes).ok())
                } else {
                    std::fs::read_to_string(&path).ok()
                };
                let Some(text) = text else { continue };
                let display = super::display_path(&root, &path);
                for (index, line) in text.lines().enumerate() {
                    if let Some(found) = regex.find(line) {
                        matches.push(json!({
                            "file": display,
                            "line": index + 1,
                            "column": found.start() + 1,
                            "text": line.trim(),
                        }));
                        writeln!(out, "{}:{}:{}", display, index + 1, line.trim()).ok();
                        if matches.len() >= limit {
                            truncated = true;
                            break 'outer;
                        }
                    }
                }
            }

            let _ = options;
            if matches.is_empty() {
                out.push_str("No matches\n");
            }
            if truncated {
                writeln!(out, "... [stopped at {limit} matches]").ok();
            }

            Ok(ToolOutput {
                text: out,
                attachments: Vec::new(),
                metadata: json!({"count": matches.len(), "truncated": truncated, "matches": matches}),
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
    async fn finds_matches_with_line_numbers() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/lib.rs"), "fn a() {}\nfn target() {}\n").unwrap();
        let context = ctx(dir.path());
        let output = GrepTool.execute(&context, json!({"pattern": "target"})).await.unwrap();
        assert!(output.text.contains("src/lib.rs:2:fn target() {}"));
        assert_eq!(output.metadata["count"], 1);
    }

    #[tokio::test]
    async fn does_not_search_common_secret_files() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(".env"), "needle=secret\n").unwrap();
        fs::write(dir.path().join("visible.txt"), "needle=public\n").unwrap();
        let context = ctx(dir.path());
        let output = GrepTool.execute(&context, json!({"pattern": "needle"})).await.unwrap();
        assert_eq!(output.metadata["count"], 1);
        assert!(!output.text.contains("secret"));
        assert!(output.text.contains("visible.txt"));
    }

    #[tokio::test]
    async fn supports_regex_and_case_insensitivity() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.txt"), "Hello World\n").unwrap();
        let context = ctx(dir.path());
        let output = GrepTool
            .execute(&context, json!({"pattern": "hello", "caseSensitive": false}))
            .await
            .unwrap();
        assert_eq!(output.metadata["count"], 1);
        assert_eq!(
            GrepTool.execute(&context, json!({"pattern": "hello"})).await.unwrap().metadata["count"],
            0
        );
    }

    #[tokio::test]
    async fn include_globs_limit_the_search() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), "needle").unwrap();
        fs::write(dir.path().join("a.md"), "needle").unwrap();
        let context = ctx(dir.path());
        let output = GrepTool
            .execute(&context, json!({"pattern": "needle", "include": "*.rs"}))
            .await
            .unwrap();
        assert_eq!(output.metadata["count"], 1);
        assert!(output.text.contains("a.rs"));
    }

    #[tokio::test]
    async fn literal_mode_escapes_regex() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.txt"), "fn a() {}").unwrap();
        let context = ctx(dir.path());
        let output = GrepTool
            .execute(&context, json!({"pattern": "fn a() {}", "literal": true}))
            .await
            .unwrap();
        assert_eq!(output.metadata["count"], 1);
    }

    #[tokio::test]
    async fn invalid_patterns_are_tool_errors() {
        let dir = tempfile::tempdir().unwrap();
        let context = ctx(dir.path());
        assert!(GrepTool.execute(&context, json!({"pattern": "["})).await.is_err());
    }

    #[tokio::test]
    async fn gitignored_files_are_skipped() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(".gitignore"), "ignored/\n").unwrap();
        fs::create_dir_all(dir.path().join("ignored")).unwrap();
        fs::write(dir.path().join("ignored/junk.txt"), "needle").unwrap();
        fs::write(dir.path().join("keep.txt"), "needle").unwrap();
        let context = ctx(dir.path());
        let output = GrepTool.execute(&context, json!({"pattern": "needle"})).await.unwrap();
        assert_eq!(output.metadata["count"], 1);
        assert!(output.text.contains("keep.txt"));
    }

    #[tokio::test]
    async fn searches_only_files_admitted_by_the_workspace_capability() {
        let dir = tempfile::tempdir().unwrap();
        let files = std::sync::Arc::new(crate::tool::read::tests::MemoryWorkspaceFs::with_files([
            (".gitignore".into(), b"ignored/\n*.log\n".to_vec()),
            ("src/.gitignore".into(), b"!keep.log\n".to_vec()),
            ("src/lib.rs".into(), b"needle=visible\n".to_vec()),
            ("src/ignored.log".into(), b"needle=ignored\n".to_vec()),
            ("src/keep.log".into(), b"needle=kept\n".to_vec()),
            ("ignored/generated.rs".into(), b"needle=ignored\n".to_vec()),
            (".env".into(), b"needle=secret\n".to_vec()),
        ]));
        let mut context = ctx(dir.path());
        context.workspace_fs = Some(files);

        let output = GrepTool.execute(&context, json!({"pattern": "needle"})).await.unwrap();

        assert_eq!(output.metadata["count"], 2);
        assert!(output.text.contains("src/lib.rs:1:needle=visible"));
        assert!(output.text.contains("src/keep.log:1:needle=kept"));
        assert!(!output.text.contains("ignored"));
        assert!(!output.text.contains("secret"));
        let direct_secret =
            GrepTool.execute(&context, json!({"pattern": "needle", "path": ".env"})).await.unwrap();
        assert_eq!(direct_secret.metadata["count"], 0);
    }
}
