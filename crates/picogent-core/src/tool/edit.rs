//! `edit` — exact string replacement inside a file.

use super::{Tool, ToolContext, ToolOutput, object_schema, resolve_path};
use crate::error::{Error, Result};
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::path::PathBuf;

pub struct EditTool {
    formatter: super::formatter::Config,
}

impl EditTool {
    pub fn new(formatter: super::formatter::Config) -> Self {
        EditTool { formatter }
    }
}

struct Match {
    start: usize,
    end: usize,
    /// The leading whitespace of the line this match starts on.
    ///
    /// Empty for an exact match, so an exact replacement stays verbatim. Set
    /// only by the whitespace-tolerant fallback, and the reason the replacement
    /// is re-indented there: tolerating a mismatch on indentation and then
    /// writing the needle's indentation back into the file would "succeed" by
    /// flattening a block. `start` already points at the indentation, so
    /// re-applying it here is what puts the new text where the old text was.
    indent: String,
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
                if item.indent.is_empty() {
                    after.push_str(&new);
                } else {
                    for (index, line) in new.split('\n').enumerate() {
                        if index > 0 {
                            after.push('\n');
                        }
                        // Blank lines stay blank: an indented empty line is
                        // trailing whitespace, which is its own kind of edit.
                        if !line.trim().is_empty() {
                            after.push_str(&item.indent);
                        }
                        after.push_str(line);
                    }
                }
                cursor = item.end;
            }
            after.push_str(&before[cursor..]);
            std::fs::write(&resolved, after.as_bytes())
                .map_err(|err| Error::tool("edit", format!("{relative}: {err}")))?;

            // The project's formatter, over the file as it now stands rather
            // than over the region that was edited: a formatter that only saw the
            // changed lines would leave the file in a state neither the user's
            // tools nor the project's checks accept.
            //
            // This is where it earns the most. An edit is a model reproducing
            // text it read a turn or two ago, so its indentation is a guess, and
            // a project that has opinions will rewrite it. Without this the
            // model's next `read` disagrees with its own `edit`.
            let formatted = super::formatter::for_path(&self.formatter, &resolved)
                .and_then(|plan| super::formatter::run(&plan, &resolved, &ctx.workspace_root));

            let line = before[..matches[0].start].matches('\n').count() + 1;
            let mut text = format!(
                "Edited {relative} ({} replacement{})",
                matches.len(),
                if matches.len() == 1 { "" } else { "s" }
            );
            if let Some(formatted) = &formatted {
                text.push_str(&format!(
                    "\nReformatted by {} — the file on disk differs from this edit.",
                    formatted.name
                ));
            }
            Ok(ToolOutput {
                text,
                attachments: Vec::new(),
                metadata: json!({
                    "path": relative,
                    "absolutePath": resolved.to_string_lossy(),
                    "line": line,
                    "replacements": matches.len(),
                    "before": before,
                    "after": formatted.as_ref().map_or(after.clone(), |f| f.content.clone()),
                    "formatted": formatted.as_ref().map(|f| f.name),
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
        exact.push(Match { start, end: start + needle.len(), indent: String::new() });
        offset = start + needle.len().max(1);
    }
    if !exact.is_empty() {
        return exact;
    }
    line_tolerant(haystack, needle)
}

/// Matches the needle against the file ignoring per-line leading whitespace.
///
/// Both ends of each line are trimmed, not just the trailing one. The
/// comparison was `trim_end()` on each side, so the *only* whitespace drift
/// tolerated was trailing — while the whole point of the fallback is a model
/// that mis-guessed indentation. A needle indented differently from the file
/// is the case this exists for, and it did not match.
///
/// The returned offsets cover the whole line including its real indentation,
/// and the match carries that indentation so the replacement is re-indented to
/// match — otherwise tolerating a mismatch on indentation would succeed by
/// flattening the block it was meant to edit.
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
            if haystack_lines[start + index].1.trim() != needle_line.trim() {
                ok = false;
                break;
            }
        }
        if ok {
            let start_offset = haystack_lines[start].0;
            let end_index = start + needle_lines.len() - 1;
            let end_offset = haystack_lines[end_index].0 + haystack_lines[end_index].1.len();
            let indent: String =
                haystack_lines[start].1.chars().take_while(|c| *c == ' ' || *c == '\t').collect();
            matches.push(Match { start: start_offset, end: end_offset, indent });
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
        EditTool::new(Default::default())
            .execute(&context, json!({"path": file, "oldString": old, "newString": new}))
            .await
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
        let output = EditTool::new(Default::default())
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
        fs::write(dir.path().join("a.rs"), "fn a() {\n    let x = 1;\n    let y = 2;\n}\n")
            .unwrap();
        // A multi-line needle indented differently from the file, so an exact
        // substring match is impossible and the line-tolerant fallback is the
        // only thing that can succeed. The previous version of this test used a
        // single unindented needle, which matched exactly on the first try and
        // never reached the code it was named for.
        let output = edit(dir.path(), "a.rs", "let x = 1;\nlet y = 2;", "let x = 9;\nlet y = 9;")
            .await
            .unwrap();
        assert_eq!(
            fs::read_to_string(dir.path().join("a.rs")).unwrap(),
            "fn a() {\n    let x = 9;\n    let y = 9;\n}\n",
            "a whitespace-tolerant match must not flatten the block it edited"
        );
        assert_eq!(output.metadata["line"], 2);
    }

    /// An exact match is replaced verbatim, re-indentation and all.
    ///
    /// The re-indent is scoped to the tolerant fallback on purpose: a model
    /// that quoted the whitespace correctly means it, and rewriting it would be
    /// the tool second-guessing an unambiguous instruction.
    #[tokio::test]
    async fn an_exact_match_is_replaced_verbatim() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("a.rs"), "  let x = 1;\n").unwrap();
        edit(dir.path(), "a.rs", "  let x = 1;", "let x = 2;").await.unwrap();
        assert_eq!(
            fs::read_to_string(dir.path().join("a.rs")).unwrap(),
            "let x = 2;\n",
            "an exact replacement must not be re-indented"
        );
    }

    #[tokio::test]
    async fn missing_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let err = edit(dir.path(), "nope.txt", "a", "b").await.unwrap_err();
        assert!(err.to_string().contains("does not exist"));
    }
}
