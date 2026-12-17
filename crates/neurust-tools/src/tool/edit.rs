//! `edit`: exact string replacement inside a file.

use super::{
    Tool, ToolContext, ToolOutput, object_schema, resolve_path, workspace_capability_path,
};
use futures_util::future::BoxFuture;
use neurust_core::error::{Error, Result};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fmt::Write;
use std::path::PathBuf;

pub struct EditTool {
    formatter: super::formatter::Config,
}

impl EditTool {
    #[must_use]
    pub fn new(formatter: super::formatter::Config) -> Self {
        EditTool { formatter }
    }
}

impl Tool for EditTool {
    fn name(&self) -> &'static str {
        "edit"
    }

    fn worker_spec(&self) -> Option<neurust_core::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::EDIT,
            serde_json::json!({"formatter": self.formatter}),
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
                "replaceAll": {"type": "boolean", "description": "Replace every occurrence instead of requiring exactly one.", "default": false},
                "expectedFileSha256": {"type": "string", "description": "Optional SHA-256 of the complete current file content (excluding a UTF-8 BOM); the edit fails if it differs."}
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
            let path = super::required_param("edit", &input, "path")?;
            let old = super::required_param("edit", &input, "oldString")?;
            let new = super::required_param("edit", &input, "newString")?;
            let replace_all = input.get("replaceAll").and_then(Value::as_bool).unwrap_or(false);

            let resolved = resolve_path(&ctx.cwd, ctx.identity.paths().home(), &path);
            let relative = super::display_path(&ctx.workspace_root, &resolved);
            let capability_path = ctx
                .workspace_fs
                .as_ref()
                .map(|_| workspace_capability_path(ctx, &resolved, "edit"))
                .transpose()?;
            // Split, match against the text, and put the marker back on write.
            // Without the split every line-anchored comparison against line 1
            // failed, U+FEFF is not whitespace in Rust, so `trim` kept it and
            // the marker was part of the line the model was trying to replace.
            let (existed, original) = if let (Some(workspace_fs), Some(workspace_path)) =
                (&ctx.workspace_fs, &capability_path)
            {
                match workspace_fs.metadata(workspace_path) {
                    Ok(metadata)
                        if metadata.kind == neurust_core::tool::WorkspaceEntryKind::Directory =>
                    {
                        return Err(Error::tool("edit", format!("{relative} is a directory")));
                    }
                    Ok(_) => {
                        let bytes = workspace_fs
                            .read_file(workspace_path)
                            .map_err(|err| Error::tool("edit", format!("{relative}: {err}")))?;
                        let original = String::from_utf8(bytes)
                            .map(|text| crate::util::bom::split(&text))
                            .unwrap_or_default();
                        (true, original)
                    }
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        (false, crate::util::bom::Bom::default())
                    }
                    Err(err) => return Err(Error::tool("edit", format!("{relative}: {err}"))),
                }
            } else {
                (resolved.exists(), crate::util::bom::read_or_empty(&resolved))
            };
            let before = &original.text;
            if before.is_empty() && !existed {
                return Err(Error::tool("edit", format!("{relative} does not exist")));
            }
            verify_expected_file_sha256(
                input.get("expectedFileSha256").and_then(Value::as_str),
                before,
                &relative,
            )?;

            let matches = find_matches(before, &old);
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
                after.push_str(&substitute(before, item, &new));
                cursor = item.end;
            }
            after.push_str(&before[cursor..]);
            // The file's own marker wins. A model that supplied one in `newString`
            // is honoured only when the file had none, so it can create a marked
            // file and cannot strip one by omitting it.
            let marked = crate::util::bom::Bom::new(
                &after,
                original.bom || after.starts_with(crate::util::bom::MARK),
            );
            if let (Some(workspace_fs), Some(workspace_path)) =
                (&ctx.workspace_fs, &capability_path)
            {
                workspace_fs
                    .write_atomic(
                        workspace_path,
                        crate::util::bom::join(&marked.text, marked.bom).as_bytes(),
                    )
                    .map_err(|err| Error::tool("edit", format!("{relative}: {err}")))?;
            } else {
                crate::util::bom::write(&resolved, &marked)
                    .map_err(|err| Error::tool("edit", format!("{relative}: {err}")))?;
            }

            // Format the whole file, not the edited region: a formatter that saw
            // only the changed lines would leave a file the project's checks
            // reject. An edit reproduces text from a turn ago, so its indentation
            // is a guess the formatter corrects.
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

            let line = before[..matches[0].start].matches('\n').count() + 1;
            let mut text = format!(
                "Edited {relative} ({} replacement{})",
                matches.len(),
                if matches.len() == 1 { "" } else { "s" }
            );
            if ctx.workspace_fs.is_some()
                && super::formatter::for_path(&self.formatter, &resolved).is_some()
            {
                text.push_str("\nConfigured formatter skipped: no capability-safe formatter worker is available.");
            }
            if let Some(formatted) = &formatted {
                write!(
                    text,
                    "\nReformatted by {} — the file on disk differs from this edit.",
                    formatted.name
                )
                .ok();
            }
            Ok(ToolOutput {
                text,
                attachments: Vec::new(),
                metadata: json!({
                    "path": relative,
                    "absolutePath": resolved.to_string_lossy(),
                    "line": line,
                    "replacements": matches.len(),
                    "bom": marked.bom,
                    "beforeBom": original.bom,
                    "afterBom": marked.bom,
                    "before": before,
                    // Split, so the pair the diff view renders is comparable.
                    // `before` has no marker and an `after` that still has one
                    // would show line 1 as changed by an edit that did not touch
                    // it, and it did not, the formatter merely preserved it.
                    "after": crate::util::bom::split(
                        formatted.as_ref().map_or(after.as_str(), |f| f.content.as_str())
                    ).text,
                    "formatted": formatted.as_ref().map(|f| f.name),
                }),
            })
        })
    }
}

fn verify_expected_file_sha256(expected: Option<&str>, current: &str, path: &str) -> Result<()> {
    let Some(expected) = expected else { return Ok(()) };
    if expected.len() != 64 || !expected.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(Error::tool(
            "edit",
            format!("{path}: expectedFileSha256 must be a 64-digit SHA-256 hex string"),
        ));
    }
    let actual = format!("{:x}", Sha256::digest(current.as_bytes()));
    if !actual.eq_ignore_ascii_case(expected) {
        return Err(Error::tool(
            "edit",
            format!(
                "{path}: file contents changed since the expected version; no changes were written"
            ),
        ));
    }
    Ok(())
}

/// A match, and how much had to be forgiven to find it.
///
/// The forgiveness travels with the match because it changes what has to happen
/// next. A byte-exact match means the model agreed with the file and the
/// replacement goes in verbatim; a match that needed its whitespace ignored
/// means it did not, and the replacement has to be moved to where the needle
/// actually was.
#[derive(Debug)]
struct Match {
    start: usize,
    end: usize,
    /// The file's leading whitespace where the needle started.
    file_indent: String,
    /// The needle's own leading whitespace on its first line.
    needle_indent: String,
    /// Whether anything beyond byte equality had to be forgiven.
    loose: bool,
}

/// Finds every occurrence of `needle` in `source`, in three tiers.
///
/// **Exact, then typographic, then whitespace-tolerant, and always against the
/// LF view.** `read` shows the model text with `\r\n` collapsed to `\n`, so the
/// needle arrives with `\n` in it; matching raw bytes means no edit to a CRLF
/// file matches exactly and the only tier left forgives indentation. A CRLF file
/// must stay CRLF after the edit, which is why offsets are mapped back rather
/// than used directly.
fn find_matches(source: &str, needle: &str) -> Vec<Match> {
    let (view, removed) = lf_view(source);
    let search = needle.replace("\r\n", "\n");

    let mut spans = occurrences(&view, &search);
    let mut loose = false;
    if spans.is_empty() {
        // The fold is one character to one character, so offsets found here are
        // still valid in `view` and can be mapped back like any other.
        spans = occurrences(
            &crate::util::fold_typography(&view),
            &crate::util::fold_typography(&search),
        );
        loose = !spans.is_empty();
    }
    if spans.is_empty() {
        return line_tolerant(&view, &search, source, &removed);
    }

    let needle_indent = leading(needle.lines().next().unwrap_or_default());
    spans
        .into_iter()
        .map(|(start, end)| {
            let start = map_offset(&removed, start);
            let end = map_offset(&removed, end);
            Match {
                start,
                end,
                file_indent: leading(source[start..end].lines().next().unwrap_or_default()),
                needle_indent: needle_indent.clone(),
                loose,
            }
        })
        .collect()
}

/// The file with `\r\n` collapsed, plus the view-offset of every `\r` that was
/// removed.
///
/// Carrying the removed positions rather than a full offset table is what makes
/// this affordable: a table would be eight bytes per character for every file a
/// model edits, and the map is only needed to translate the handful of offsets a
/// match actually produced.
fn lf_view(source: &str) -> (String, Vec<usize>) {
    if !source.contains("\r\n") {
        return (source.to_string(), Vec::new());
    }
    let bytes = source.as_bytes();
    let mut view = String::with_capacity(source.len());
    let mut removed = Vec::new();
    let mut offset = 0;
    while offset < bytes.len() {
        // The next line break of *any* kind, so a lone `\r` is not mistaken for
        // the first half of a `\r\n` and swallowed as part of a plain chunk.
        let Some(at) =
            bytes[offset..].iter().position(|b| *b == b'\r' || *b == b'\n').map(|i| offset + i)
        else {
            view.push_str(&source[offset..]);
            break;
        };
        view.push_str(&source[offset..at]);
        if bytes[at] == b'\r' && bytes.get(at + 1) == Some(&b'\n') {
            removed.push(view.len());
            view.push('\n');
            offset = at + 2;
        } else {
            // A lone `\r` is a line break to some tools and nothing to others.
            // Keeping the byte is the only choice that does not decide.
            view.push(bytes[at] as char);
            offset = at + 1;
        }
    }
    (view, removed)
}

/// A view offset as an offset into the source it was derived from.
///
/// Each removed `\r` shifts everything after it forward by one, so the answer is
/// the offset plus the number of removals before it. `partition_point` because
/// `replaceAll` asks this once per match and a linear rescan of the file per
/// match turns `replaceAll` on a large file into quadratic work.
fn map_offset(removed: &[usize], view_offset: usize) -> usize {
    view_offset + removed.partition_point(|at| *at < view_offset)
}

/// Every non-overlapping occurrence of `needle` in `haystack`.
fn occurrences(haystack: &str, needle: &str) -> Vec<(usize, usize)> {
    if needle.is_empty() {
        return Vec::new();
    }
    let mut found = Vec::new();
    let mut offset = 0;
    while let Some(index) = haystack[offset..].find(needle) {
        let start = offset + index;
        found.push((start, start + needle.len()));
        offset = start + needle.len();
    }
    found
}

/// Matches the needle against the file ignoring per-line whitespace.
///
/// Both ends of each line are trimmed, not just the trailing one. The comparison
/// was `trim_end()` on each side, so the *only* whitespace drift tolerated was
/// trailing, while the whole point of the fallback is a model that mis-guessed
/// indentation. A needle indented differently from the file is the case this
/// exists for, and it did not match.
///
/// The returned offsets cover the whole line including its real indentation, and
/// the match carries that indentation so the replacement can be moved to match,
/// otherwise tolerating a mismatch on indentation would succeed by flattening the
/// block it was meant to edit.
fn line_tolerant(view: &str, search: &str, source: &str, removed: &[usize]) -> Vec<Match> {
    let needle_lines: Vec<&str> = search.split('\n').collect();
    let view_lines = line_offsets(view);
    if needle_lines.is_empty() || needle_lines.len() > view_lines.len() {
        return Vec::new();
    }
    let mut matches = Vec::new();
    for start in 0..=view_lines.len() - needle_lines.len() {
        if !needle_lines
            .iter()
            .enumerate()
            .all(|(index, line)| folded(view_lines[start + index].1).trim() == folded(line).trim())
        {
            continue;
        }
        let first = map_offset(removed, view_lines[start].0);
        let last = start + needle_lines.len() - 1;
        let end = map_offset(removed, view_lines[last].0 + view_lines[last].1.len());
        matches.push(Match {
            start: first,
            end,
            file_indent: leading(source[first..end].lines().next().unwrap_or_default()),
            needle_indent: leading(needle_lines[0]),
            loose: true,
        });
    }
    matches
}

fn folded(line: &str) -> String {
    crate::util::fold_typography(line)
}

fn leading(line: &str) -> String {
    line.chars().take_while(|c| c.is_whitespace()).collect()
}

/// The dominant line ending in `text`, or `fallback` when it has none or no
/// majority.
///
/// Used only for lines that are genuinely new, a line that keeps a line the
/// region already had takes *that* line's ending, so a mixed-ending file does
/// not get flattened to whichever style happens to win the count.
fn dominant_ending(text: &str, fallback: &'static str) -> &'static str {
    let crlf = text.matches("\r\n").count();
    let bare = text.matches('\n').count().saturating_sub(crlf);
    match crlf.cmp(&bare) {
        std::cmp::Ordering::Greater => "\r\n",
        std::cmp::Ordering::Less => "\n",
        std::cmp::Ordering::Equal => fallback,
    }
}

/// Joins the replacement's lines using line endings taken from the region they
/// replace.
///
/// The i-th replacement line takes the i-th region's ending; the last takes
/// none, because the region's trailing ending is outside the matched span. Lines
/// past the region take the file's dominant ending.
///
/// In a uniformly-CRLF or uniformly-LF file this is exactly right. In a mixed
/// file it keeps each replaced line's own ending, so an edit no longer restyles
/// lines it was not asked to touch.
///
/// The reference aligns the sequences with a longest-common-subsequence walk,
/// which handles reordering and repeats. An edit does neither.
fn with_region_endings(region: &str, replacement: &str, fallback: &str) -> String {
    let endings: Vec<&str> = region
        .split_inclusive('\n')
        .map(|line| {
            if line.ends_with("\r\n") {
                "\r\n"
            } else if line.ends_with('\n') {
                "\n"
            } else {
                ""
            }
        })
        .collect();
    let lines: Vec<&str> = replacement.split('\n').collect();
    lines
        .iter()
        .enumerate()
        .map(|(index, line)| {
            if index == lines.len() - 1 {
                (*line).to_string()
            } else {
                // The `""` here is what a region with no line ending looks like,
                // the last line of a single-line region, and it is not an ending.
                // Taking it literally would run two replacement lines together
                // with nothing between them, which is how an edit that *added* a
                // line produced `"onetwo"`.
                let ending = endings
                    .get(index)
                    .copied()
                    .filter(|ending| !ending.is_empty())
                    .unwrap_or(fallback);
                format!("{line}{ending}")
            }
        })
        .collect::<Vec<_>>()
        .join("")
}

/// Rewrites a matched region with the replacement, moved to where the needle was
/// and carrying the region's line endings.
fn substitute(source: &str, m: &Match, replacement: &str) -> String {
    let region = &source[m.start..m.end];
    // A model that read a CRLF file sends CRLF back. Normalising first is what
    // lets the region's own endings decide, instead of the model's choice
    // leaking into a file it only meant to edit.
    let replacement = replacement.replace("\r\n", "\n");
    // Only a loose match can have got the indentation wrong. An exact or
    // typographic match means the model's text already agreed with the file
    // apart from characters that are not whitespace, and shifting it here would
    // be a change nobody asked for.
    let body = if m.loose && m.file_indent != m.needle_indent {
        replacement
            .split('\n')
            .map(|line| {
                // A blank line stays blank: indenting it is trailing whitespace,
                // and every linter in the project removes it again.
                if line.trim().is_empty() {
                    return String::new();
                }
                format!(
                    "{file}{rest}",
                    file = m.file_indent,
                    rest = line.strip_prefix(m.needle_indent.as_str()).unwrap_or(line)
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        replacement.clone()
    };
    with_region_endings(region, &body, dominant_ending(source, "\n"))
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
mod matcher {
    use super::*;

    fn applied(source: &str, needle: &str, replacement: &str) -> String {
        let matches = find_matches(source, needle);
        let mut out = String::new();
        let mut cursor = 0;
        for m in &matches {
            out.push_str(&source[cursor..m.start]);
            out.push_str(&substitute(source, m, replacement));
            cursor = m.end;
        }
        out.push_str(&source[cursor..]);
        out
    }

    /// The case that made every CRLF edit wrong.
    ///
    /// `read` shows the model `\n`, so that is what it sends. Matching those
    /// bytes against a `\r\n` file found nothing, every edit fell through to the
    /// whitespace-tolerant tier, and the replacement was spliced in with the
    /// model's `\n`, leaving the file mixed and the *next* edit to fall through
    /// the same way, one line at a time.
    #[test]
    fn an_lf_needle_applies_to_a_crlf_file_and_leaves_it_crlf() {
        let source = "fn main() {\r\n    old();\r\n}\r\n";
        assert_eq!(
            applied(source, "    old();", "    new();"),
            "fn main() {\r\n    new();\r\n}\r\n"
        );
    }

    /// The same edit must not shift the bytes around it. An offset that was
    /// computed in the LF view and used on the source without being mapped back
    /// lands one byte early, and the corruption only shows on lines after the
    /// edit, which is exactly where nobody looks.
    #[test]
    fn offsets_map_back_through_every_removed_carriage_return() {
        let source = "a\r\nb\r\nc\r\nd\r\nold\r\ne\r\n";
        assert_eq!(applied(source, "old", "new"), "a\r\nb\r\nc\r\nd\r\nnew\r\ne\r\n");
    }

    /// A multi-line replacement is where the mapping goes wrong most visibly:
    /// every line after the first is shifted by however many `\r`s preceded it.
    #[test]
    fn a_multi_line_replacement_keeps_every_line_ending() {
        let source = "one\r\ntwo\r\nthree\r\nfour\r\n";
        assert_eq!(applied(source, "two\nthree", "TWO\nTHREE"), "one\r\nTWO\r\nTHREE\r\nfour\r\n");
    }

    /// Adding a line to a CRLF file: the new line has no line in the region to
    /// take an ending from, so it takes the file's dominant one.
    #[test]
    fn a_line_added_to_a_crlf_file_is_crlf_too() {
        let source = "one\r\nthree\r\n";
        assert_eq!(applied(source, "one", "one\ntwo"), "one\r\ntwo\r\nthree\r\n");
    }

    /// A mixed file keeps each replaced line's own ending. Restyling the whole
    /// block to whichever style wins the count would change bytes nobody asked
    /// about, and show up in the diff.
    #[test]
    fn a_mixed_file_keeps_each_replaced_lines_own_ending() {
        let source = "a\r\nb\nold\r\n";
        assert_eq!(applied(source, "old", "NEW"), "a\r\nb\nNEW\r\n");
    }

    // tiers

    /// The typographic tier is the one that rescues prose. It is the *second*
    /// tier, so it only runs when the first found nothing, an exact match is
    /// never overridden by a folded one.
    #[test]
    fn a_typographic_difference_is_matched_but_only_as_a_second_choice() {
        let source = "let s = \"it's fine\";\nlet t = \"it's here\";\n";
        let matches = find_matches(source, "it\u{2019}s here");
        assert_eq!(matches.len(), 1, "must not match the first occurrence");
        assert!(matches[0].loose);
    }

    /// One tier wins the whole call, not per occurrence.
    ///
    /// The file has both spellings. The exact tier finds one, so the typographic
    /// tier never runs and the other line is left alone, which is the point:
    /// a fold is a rescue for "found nothing", never a licence to match more than
    /// the model asked for.
    #[test]
    fn an_exact_match_wins_over_a_typographic_one() {
        let source = "don\u{2019}t\ndon't\n";
        let matches = find_matches(source, "don't");
        assert_eq!(matches.len(), 1, "the folded line was matched too");
        assert!(!matches[0].loose, "the exact tier matched");
        assert_eq!(&source[matches[0].start..matches[0].end], "don't");
    }

    /// `read` normalises, so a model may also send CRLF against an LF file. The
    /// needle is normalised before matching for the same reason.
    #[test]
    fn a_crlf_needle_applies_to_an_lf_file() {
        let source = "one\nold\n";
        assert_eq!(applied(source, "one\r\nold", "one\r\nnew"), "one\nnew\n");
    }

    // indentation

    /// The replacement lands at the file's indentation, not the model's guess.
    #[test]
    fn a_mis_indented_replacement_lands_where_the_needle_was() {
        let source = "fn f() {\n    old();\n}\n";
        assert_eq!(applied(source, "old();", "new();"), "fn f() {\n    new();\n}\n");
    }

    /// Strip, then prepend, not prepend.
    ///
    /// A model that mis-indented its needle has usually mis-indented its
    /// replacement by the same amount, so adding the file's indentation on top
    /// applies the error twice and the line lands at `file + model`. This is the
    /// exact case where the old code produced 8 spaces instead of 4.
    #[test]
    fn the_error_is_not_applied_twice() {
        let source = "fn f() {\n        old();\n}\n";
        // The model thought the line sat at 4 and wrote its replacement at 4.
        assert_eq!(applied(source, "    old();", "    new();"), "fn f() {\n        new();\n}\n");
    }

    /// A block replacement keeps its internal shape: the model indented the
    /// second line deeper than the first, and that relationship has to survive.
    ///
    /// The needle carries the line's indentation, because that is what a model
    /// copying a line out of a `read` sends. Exact match, so nothing is moved.
    #[test]
    fn a_block_replacement_keeps_its_internal_indentation() {
        let source = "fn f() {\n    old();\n}\n";
        let result = applied(source, "    old();", "    if x {\n        deep();\n    }");
        assert_eq!(result, "fn f() {\n    if x {\n        deep();\n    }\n}\n");
    }

    /// The loose path: the needle's indentation is wrong, and the block moves to
    /// where the needle actually was.
    ///
    /// A multi-line needle, because a single-line one cannot reach this path: a
    /// needle of *n* spaces is a suffix of a run of *m* spaces whenever `m >= n`,
    /// so the exact tier finds it sitting partway into the line's indentation and
    /// the replacement inherits the rest from the file. That is correct, the
    /// needle genuinely is a substring, but it means indentation drift on one
    /// line is absorbed by exact matching, and only a needle whose whole shape
    /// differs falls through.
    #[test]
    fn a_loose_match_moves_a_block_to_where_the_needle_really_was() {
        let source = "fn f() {\n    if x {\n        old();\n    }\n}\n";
        let result = applied(source, "if x {\n  old();\n}", "if x {\n    deep();\n}");
        assert_eq!(result, "fn f() {\n    if x {\n        deep();\n    }\n}\n");
    }

    /// A needle that omits the line's indentation leaves the file's own
    /// whitespace in front of the replacement, so the model's text is spliced in
    /// where it asked and the file's indentation is untouched.
    ///
    /// The first replacement line inherits the file's prefix because that prefix
    /// is outside the matched region. A *later* line does not, and that is not
    /// fixed here: a model that nests a block in its replacement while sending an
    /// unindented needle has asked for a shape that cannot be satisfied, and the
    /// honest outcome is the shape it wrote. Real models copy whole lines, which
    /// is the case above.
    #[test]
    fn a_mid_line_needle_keeps_the_files_prefix_before_it() {
        let source = "fn f() {\n    old();\n}\n";
        assert_eq!(applied(source, "old();", "new();"), "fn f() {\n    new();\n}\n");
    }

    /// A blank line stays blank. Indenting it is trailing whitespace, and every
    /// linter in the project removes it again, which makes the next edit fail
    /// its exact match.
    #[test]
    fn a_blank_line_in_a_moved_block_is_not_indented() {
        let source = "fn f() {\n    old();\n}\n";
        let result = applied(source, "old();", "if x {\n\n    }");
        assert_eq!(result, "fn f() {\n    if x {\n\n    }\n}\n");
    }

    /// An exact match must not be shifted at all, even when the model's
    /// replacement has different indentation from the file. It knew where it was.
    #[test]
    fn an_exact_match_keeps_the_replacement_exactly_as_written() {
        let source = "    old();\n";
        assert_eq!(applied(source, "    old();", "new();"), "new();\n");
    }

    // multiple matches

    #[test]
    fn every_occurrence_is_replaced_and_none_is_double_counted() {
        let source = "x\r\nold\r\ny\r\nold\r\nz\r\n";
        assert_eq!(applied(source, "old", "new"), "x\r\nnew\r\ny\r\nnew\r\nz\r\n");
    }

    /// A needle appearing inside itself must not produce overlapping matches,
    /// which would splice the same region twice.
    #[test]
    fn overlapping_occurrences_do_not_overlap() {
        let source = "aaaa\n";
        let matches = find_matches(source, "aa");
        assert_eq!(matches.len(), 2);
        assert!(matches[0].end <= matches[1].start, "{matches:?}");
    }

    #[test]
    fn an_empty_needle_matches_nothing_rather_than_everything() {
        assert!(find_matches("some text", "").is_empty());
    }

    // the pieces

    #[test]
    fn the_lf_view_removes_only_crlf_pairs() {
        let (view, removed) = lf_view("a\r\nb\nc\rd");
        assert_eq!(view, "a\nb\nc\rd");
        assert_eq!(removed, vec![1], "only the `\\r` before a `\\n` was removed");
    }

    #[test]
    fn a_lf_file_has_no_removed_offsets() {
        let (view, removed) = lf_view("a\nb\n");
        assert_eq!(view, "a\nb\n");
        assert!(removed.is_empty());
    }

    #[test]
    fn the_dominant_ending_follows_the_majority_not_the_first_one() {
        assert_eq!(dominant_ending("a\r\nb\r\nc\n", "\n"), "\r\n");
        assert_eq!(dominant_ending("a\nb\nc\r\n", "\n"), "\n");
        // A tie has no dominant ending, so the caller's fallback stands.
        assert_eq!(dominant_ending("a\r\nb\n", "\n"), "\n");
        assert_eq!(dominant_ending("", "\r\n"), "\r\n");
    }

    /// The fold is one character in, one character out. That is what lets the
    /// typographic tier reuse the offsets it found instead of mapping them back.
    #[test]
    fn folding_preserves_length() {
        for value in ["don\u{2019}t \u{2014} \u{201C}hi\u{201D}", "plain", ""] {
            assert_eq!(crate::util::fold_typography(value).chars().count(), value.chars().count());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolContext;
    use std::fs;
    use std::path::Path;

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
    async fn edits_through_the_injected_workspace_capability() {
        let dir = tempfile::tempdir().unwrap();
        let mut context = ctx(dir.path());
        let workspace_fs =
            std::sync::Arc::new(crate::tool::read::tests::MemoryWorkspaceFs::with_file(
                "main.rs",
                b"let value = 1;".to_vec(),
            ));
        context.workspace_fs = Some(workspace_fs.clone());

        EditTool::new(Default::default())
            .execute(&context, json!({"path": "main.rs", "oldString": "1", "newString": "2"}))
            .await
            .unwrap();
        assert_eq!(workspace_fs.file("main.rs"), b"let value = 2;");
        assert!(!dir.path().join("main.rs").exists());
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
    async fn expected_file_hash_rejects_later_edits_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.rs");
        let recorded = "fn main() {}\n";
        fs::write(&path, format!("{recorded}// user edit\n")).unwrap();
        let expected = format!("{:x}", Sha256::digest(recorded.as_bytes()));
        let context = ctx(dir.path());

        let error = EditTool::new(Default::default())
            .execute(
                &context,
                json!({
                    "path": "a.rs",
                    "oldString": recorded,
                    "newString": "before\n",
                    "expectedFileSha256": expected,
                }),
            )
            .await
            .unwrap_err();

        assert!(error.to_string().contains("file contents changed"));
        assert_eq!(fs::read_to_string(path).unwrap(), format!("{recorded}// user edit\n"));
    }

    #[test]
    fn expected_file_hash_requires_sha256_hex() {
        assert!(verify_expected_file_sha256(Some("xyz"), "contents", "file.rs").is_err());
        assert!(verify_expected_file_sha256(None, "contents", "file.rs").is_ok());
    }

    #[tokio::test]
    async fn missing_files_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        let err = edit(dir.path(), "nope.txt", "a", "b").await.unwrap_err();
        assert!(err.to_string().contains("does not exist"));
    }
}
