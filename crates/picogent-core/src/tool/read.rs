//! `read` — print a file with line numbers, or list a directory.

use super::{Tool, ToolContext, ToolOutput, display_path, object_schema, ok, resolve_path};
use crate::error::{Error, Result};
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const MAX_LINES: usize = 2000;
const MAX_BYTES: usize = 128 * 1024;
const DEFAULT_DIR_LIMIT: usize = 400;

pub struct ReadTool;

impl Tool for ReadTool {
    fn name(&self) -> &'static str {
        "read"
    }

    fn description(&self) -> &'static str {
        "Read a file from the workspace. Text files are returned with line numbers; images and PDFs are returned as attachments; directories are listed."
    }

    fn guidance(&self) -> &'static str {
        "Read a file (with line numbers) or list a directory. Use offset/limit to page through large files."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "path": {"type": "string", "description": "Absolute path, or a path relative to the working directory."},
                "offset": {"type": "integer", "description": "1-based line number to start from.", "minimum": 1},
                "limit": {"type": "integer", "description": "Maximum number of lines to return.", "minimum": 1, "maximum": 2000}
            }),
            &["path"],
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
            let path = super::required_param("read", &input, "path")?;
            let resolved = resolve_path(&ctx.cwd, &path);
            let relative = display_path(&ctx.workspace_root, &resolved);

            let metadata = std::fs::metadata(&resolved)
                .map_err(|err| Error::tool("read", format!("{relative}: {err}")))?;
            if metadata.is_dir() {
                return list_directory(ctx, &resolved, &relative);
            }

            let bytes = std::fs::read(&resolved)
                .map_err(|err| Error::tool("read", format!("{relative}: {err}")))?;
            let kind = crate::mime::kind_for(&resolved, &bytes);
            if kind.is_binary() {
                if let Some(attachment) = attachment_for(&resolved, &bytes, &kind) {
                    // `kind` belongs here and used to be built and then dropped
                    // by the assignment one line below, which replaced the whole
                    // object. The `let mut` hid it: a reader sees the `kind`
                    // key, assumes it reaches a consumer, and it never did.
                    return Ok(ToolOutput {
                        text: attachment_text(&relative, &kind),
                        attachments: vec![attachment],
                        metadata: json!({"path": relative, "kind": kind.as_str(), "attachment": true}),
                    });
                }
                return Err(Error::tool("read", format!("{relative} is a binary file")));
            }

            let text = String::from_utf8_lossy(&bytes).to_string();
            if text.trim().is_empty() {
                return ok(format!("{relative} is empty"));
            }

            let offset = input.get("offset").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
            let limit = input
                .get("limit")
                .and_then(Value::as_u64)
                .unwrap_or(MAX_LINES as u64)
                .clamp(1, MAX_LINES as u64) as usize;

            let lines: Vec<&str> = text.lines().collect();
            let start = (offset - 1).min(lines.len());
            let end = (start + limit).min(lines.len());
            let mut body = String::new();
            for (index, line) in lines[start..end].iter().enumerate() {
                if index > 0 {
                    body.push('\n');
                }
                body.push_str(&format!("{}: {}", start + index + 1, line));
            }

            let (body, truncated) = crate::util::truncate_bytes(&body, MAX_BYTES);
            let mut out = body;
            if truncated {
                out.push_str(&format!(
                    "\n... [{relative} truncated; use offset={} to continue]",
                    start + 1 + out.lines().count()
                ));
            }
            Ok(ToolOutput {
                text: out,
                attachments: Vec::new(),
                metadata: json!({"path": relative, "lines": end.saturating_sub(start), "offset": offset}),
            })
        })
    }
}

fn attachment_text(relative: &str, kind: &crate::mime::Kind) -> String {
    format!("[{relative}: {} attached for the model to inspect]", kind.as_str())
}

fn attachment_for(
    path: &Path,
    bytes: &[u8],
    kind: &crate::mime::Kind,
) -> Option<super::Attachment> {
    let media_type = kind.media_type()?;
    if kind.is_binary() && (kind.is_image() || kind.is_pdf()) {
        use crate::base64_lite::encode_base64;
        Some(super::Attachment {
            kind: if kind.is_image() {
                super::AttachmentKind::Image
            } else {
                super::AttachmentKind::File
            },
            uri: format!("data:{media_type};base64,{}", encode_base64(bytes)),
            media_type: media_type.to_string(),
            name: path.file_name().map(|name| name.to_string_lossy().to_string()),
        })
    } else {
        None
    }
}

fn list_directory(ctx: &ToolContext, path: &Path, relative: &str) -> Result<ToolOutput> {
    let mut entries: Vec<(String, bool, u64)> = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    let mut visited = 0;
    while let Some(dir) = stack.pop() {
        let Ok(read) = std::fs::read_dir(&dir) else { continue };
        let mut items: Vec<PathBuf> =
            read.filter_map(|entry| entry.ok()).map(|entry| entry.path()).collect();
        items.sort();
        for item in items {
            if visited >= DEFAULT_DIR_LIMIT {
                break;
            }
            let Ok(metadata) = item.metadata() else { continue };
            let name = display_path(path, &item);
            entries.push((name, metadata.is_dir(), metadata.len()));
            visited += 1;
            if metadata.is_dir() && !item.file_name().is_some_and(|name| name == ".git") {
                stack.push(item);
            }
        }
    }
    entries.sort_by(|a, b| match (a.1, b.1) {
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => a.0.cmp(&b.0),
    });
    let mut out = format!("{relative}/\n");
    for (name, is_dir, size) in entries.iter().take(DEFAULT_DIR_LIMIT) {
        if *is_dir {
            out.push_str(&format!("  {name}/\n"));
        } else {
            out.push_str(&format!("  {name} ({size} bytes)\n"));
        }
    }
    if entries.len() > DEFAULT_DIR_LIMIT {
        out.push_str(&format!("... [{} more entries]\n", entries.len() - DEFAULT_DIR_LIMIT));
    }
    let _ = ctx;
    Ok(ToolOutput {
        text: out,
        attachments: Vec::new(),
        metadata: json!({"path": relative, "entries": entries.len(), "directory": true}),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolContext;
    use std::fs;

    fn ctx(cwd: &Path) -> (PathBuf, ToolContext) {
        let root = cwd.to_path_buf();
        let context = ToolContext {
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            session_id: "ses_1".to_string(),
            message_id: "msg_1".to_string(),
            call_id: "call_1".to_string(),
            agent: crate::agent::Agent {
                id: "build".to_string(),
                name: "Build".to_string(),
                model: None,
                description: None,
                mode: crate::config::AgentMode::Primary,
                hidden: false,
                color: None,
                steps: None,
                temperature: None,
                top_p: None,
                reasoning_effort: None,
                system: None,
                permissions: None,
                tools: Default::default(),
                builtin: true,
                source: None,
            },
            cwd: cwd.to_path_buf(),
            workspace_root: root.clone(),
            bus: crate::bus::Bus::new(8),
            permissions: None,
        };
        (root, context)
    }

    #[tokio::test]
    async fn reads_text_with_line_numbers() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {\n    println!(\"hi\");\n}\n").unwrap();
        let (root, context) = ctx(dir.path());
        let output = ReadTool.execute(&context, json!({"path": "main.rs"})).await.unwrap();
        assert!(output.text.contains("1: fn main() {"));
        assert!(output.text.contains("3: }"));
        assert_eq!(output.metadata["lines"], 3);
        assert_eq!(context.workspace_root, root);
    }

    #[tokio::test]
    async fn honors_offset_and_limit() {
        let dir = tempfile::tempdir().unwrap();
        let text: String = (1..=100).map(|n| format!("line {n}\n")).collect();
        fs::write(dir.path().join("big.txt"), &text).unwrap();
        let (_, context) = ctx(dir.path());
        let output = ReadTool
            .execute(&context, json!({"path": "big.txt", "offset": 10, "limit": 3}))
            .await
            .unwrap();
        assert!(output.text.starts_with("10: line 10"));
        assert!(output.text.contains("12: line 12"));
        assert!(!output.text.contains("13: line 13"));
    }

    #[tokio::test]
    async fn lists_directories() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/lib.rs"), "pub fn a() {}").unwrap();
        fs::write(dir.path().join("README.md"), "# hi").unwrap();
        let (_, context) = ctx(dir.path());
        let output = ReadTool.execute(&context, json!({"path": "."})).await.unwrap();
        assert!(output.text.contains("src/"));
        assert!(output.text.contains("README.md (4 bytes)"));
        assert_eq!(output.metadata["directory"], true);
    }

    #[tokio::test]
    async fn missing_files_are_tool_errors() {
        let dir = tempfile::tempdir().unwrap();
        let (_, context) = ctx(dir.path());
        let err = ReadTool.execute(&context, json!({"path": "nope.txt"})).await.unwrap_err();
        assert!(err.to_string().contains("nope.txt"));
    }

    #[tokio::test]
    async fn missing_path_is_a_tool_error() {
        let dir = tempfile::tempdir().unwrap();
        let (_, context) = ctx(dir.path());
        assert!(ReadTool.execute(&context, json!({})).await.is_err());
    }

    #[tokio::test]
    async fn empty_files_report_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("empty.txt"), "").unwrap();
        let (_, context) = ctx(dir.path());
        let output = ReadTool.execute(&context, json!({"path": "empty.txt"})).await.unwrap();
        assert!(output.text.contains("empty"));
    }
}
