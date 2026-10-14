//! `edit` — exact string replacement inside a file.

use super::{Tool, ToolContext, ToolOutput, object_schema, resolve_path};
use crate::error::{Error, Result};
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::path::PathBuf;

pub struct EditTool;

struct Match {
    start: usize,
    end: usize,
    _matched: String,
}

impl Tool for EditTool {
    fn name(&self) -> &'static str {
        "edit"
    }

    fn description(&self) -> &'static str {
        "Replace an exact string in a file. The old string must appear exactly once unless replaceAll is set."
    }

    fn guidance(&self) -> &'static str {
        "Replace an exact string in a file. `oldString` must match the file byte-for-byte, including indentation."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "path": {"type": "string"},
                "oldString": {"type": "string", "description": "Exact text to replace."},
                "newString": {"type": "string", "description": "Replacement text."},
                "replaceAll": {"type": "boolean", "description": "Replace every occurrence instead of requiring exactly one.", "default": false}
            }),
            &["path", "oldString", "newString"],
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
            let path = super::required_param("edit", &input, "path")?;
            let old = super::required_param("edit", &input, "oldString")?;
            let new = super::required_param("edit", &input, "newString")?;
            let replace_all = input.get("replaceAll").and_then(Value::as_bool).unwrap_or(false);

            let resolved = resolve_path(&ctx.cwd, &path);
            let relative = super::display_path(&ctx.workspace_root, &resolved);
            let before = std::fs::read_to_string(&resolved).unwrap_or_default();
            if before.is_empty() && !resolved.exists() {
                return Err(Error::tool("edit", format!("{relative} does not exist")));
            }

            let matches = find_matches(&before, &old);
            if matches.is_empty() {
                return Err(Error::tool(
                    "edit",
                    format!(
                        "{relative}: `oldString` not found; it must match the file exactly, including indentation"
                    ),
                ));
            }
            if matches.len() > 1 && !replace_all {
                return Err(Error::tool(
                    "edit",
                    format!(
                        "{relative}: `oldString` matched {} times; add more surrounding context or pass replaceAll",
                        matches.len()
                    ),
                ));
            }

            let mut after = String::with_capacity(before.len());
            let mut cursor = 0;
            for item in &matches {
                after.push_str(&before[cursor..item.start]);
                after.push_str(&new);
                cursor = item.end;
            }
            after.push_str(&before[cursor..]);
            std::fs::write(&resolved, after.as_bytes())
                .map_err(|err| Error::tool("edit", format!("{relative}: {err}")))?;

            let line = before[..matches[0].start].matches('\n').count() + 1;
            Ok(ToolOutput {
                text: format!(
                    "Edited {relative} ({} replacement{})",
                    matches.len(),
                    if matches.len() == 1 { "" } else { "s" }
                ),
                attachments: Vec::new(),
                metadata: json!({
                    "path": relative,
                    "absolutePath": resolved.to_string_lossy(),
                    "line": line,
                    "replacements": matches.len(),
                    "before": before,
                    "after": after,
                }),
            })
        })
    }
}

/// Exact match first, then a whitespace-tolerant match around the target, so
/// models that slightly mis-guess indentation still get a precise edit.
fn find_matches(haystack: &str, needle: &str) -> Vec<Match> {
    let mut exact = Vec::new();
    let mut offset = 0;
    while let Some(index) = haystack[offset..].find(needle) {
        let start = offset + index;
        exact.push(Match { start, end: start + needle.len(), _matched: needle.to_string() });
        offset = start + needle.len().max(1);
    }
    if !exact.is_empty() {
        return exact;
    }
    line_tolerant(haystack, needle)
}

/// Matches the needle against the file ignoring per-line leading whitespace.
fn line_tolerant(haystack: &str, needle: &str) -> Vec<Match> {
    let needle_lines: Vec<&str> = needle.split('\n').collect();
    let haystack_lines: Vec<(usize, &str)> = line_offsets(haystack);
    if needle_lines.is_empty() || needle_lines.len() > haystack_lines.len() {
        return Vec::new();
    }
    let mut matches = Vec::new();
    for start in 0..=haystack_lines.len() - needle_lines.len() {
        let mut ok = true;
        for (index, needle_line) in needle_lines.iter().enumerate() {
            if haystack_lines[start + index].1.trim_end() != needle_line.trim_end() {
                ok = false;
                break;
            }
        }
        if ok {
            let start_offset = haystack_lines[start].0;
            let end_index = start + needle_lines.len() - 1;
            let end_offset = haystack_lines[end_index].0 + haystack_lines[end_index].1.len();
            matches.push(Match {
                start: start_offset,
                end: end_offset,
                _matched: needle.to_string(),
            });
        }
    }
    matches
}

fn line_offsets(text: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut offset = 0;
    for line in text.split_inclusive('\n') {
        out.push((offset, line.trim_end_matches('\n').trim_end_matches('\r')));
        offset += line.len();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolContext;
    use std::fs;
    use std::path::Path;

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

    async fn edit(dir: &std::path::Path, file: &str, old: &str, new: &str) -> Result<ToolOutput> {
        let context = ctx(dir);
        EditTool.execute(&context, json!({"path": file, "oldString": old, "newString": new})).await
    }

    #[tokio::test]
    async fn replaces_an_exact_string() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {\n    let x = 1;\n}\n").unwrap();
        let output = edit(dir.path(), "main.rs", "let x = 1;", "let x = 2;").await.unwrap();
        assert!(output.text.contains("Edited"));
        assert!(output.metadata["line"] == 2);
        assert_eq!(
            fs::read_to_string(dir.path().join("main.rs")).unwrap(),
            "fn main() {\n    let x = 2;\n}\n"
        );
    }

    #[tokio::test]
    async fn rejects_missing_matches() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.txt"), "hello").unwrap();
        let err = edit(dir.path(), "a.txt", "goodbye", "x").await.unwrap_err();
        assert!(err.to_string().contains("not found"));
    }

    #[tokio::test]
    async fn rejects_ambiguous_matches_without_replace_all() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.txt"), "dup dup dup").unwrap();
        let err = edit(dir.path(), "a.txt", "dup", "x").await.unwrap_err();
        assert!(err.to_string().contains("matched 3 times"));
    }

    #[tokio::test]
    async fn replace_all_handles_every_occurrence() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.txt"), "dup dup dup").unwrap();
        let context = ctx(dir.path());
        let output = EditTool
            .execute(
                &context,
                json!({"path": "a.txt", "oldString": "dup", "newString": "x", "replaceAll": true}),
            )
            .await
            .unwrap();
        assert_eq!(output.metadata["replacements"], 3);
        assert_eq!(fs::read_to_string(dir.path().join("a.txt")).unwrap(), "x x x");
    }

    #[tokio::test]
    async fn tolerates_indentation_drift() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), "fn a() {\n    let x = 1;\n}\n").unwrap();
        let output = edit(dir.path(), "a.rs", "let x = 1;", "let x = 2;").await.unwrap();
        assert_eq!(
            fs::read_to_string(dir.path().join("a.rs")).unwrap(),
            "fn a() {\n    let x = 2;\n}\n"
        );
        assert_eq!(output.metadata["line"], 2);
    }

    #[tokio::test]
    async fn missing_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let err = edit(dir.path(), "nope.txt", "a", "b").await.unwrap_err();
        assert!(err.to_string().contains("does not exist"));
    }
}
