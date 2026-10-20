//! Text shaping helpers shared by tools and the UI.

use super::diff::unified_diff;
use std::fmt::Write;

/// Rough token estimate. Good enough for context budgeting and display.
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let chars = text.chars().count();
    chars / 4 + text.split_whitespace().count() / 2
}

/// Truncates text to `max_bytes`, appending an ellipsis marker when cut.
#[must_use]
pub fn truncate_bytes(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_string(), false);
    }
    let mut end = max_bytes.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = text[..end].to_string();
    out.push_str("\n... [truncated]");
    (out, true)
}

/// Truncates to at most `max_lines` lines, keeping the first quarter and the rest.
#[must_use]
pub fn truncate_lines(text: &str, max_lines: usize) -> (String, bool) {
    let count = text.lines().count();
    if count <= max_lines {
        return (text.to_string(), false);
    }
    let head = (max_lines / 4).max(1);
    let tail = max_lines.saturating_sub(head).max(1);
    let lines: Vec<&str> = text.lines().collect();
    let omitted = count - head - tail;
    let mut out = String::new();
    out.push_str(&lines[..head].join("\n"));
    write!(out, "\n... [{omitted} lines omitted] ...\n").ok();
    out.push_str(&lines[count - tail..].join("\n"));
    (out, true)
}

/// Keeps the first `head` and last `tail` lines, collapsing the middle.
#[must_use]
pub fn collapse_middle(text: &str, head: usize, tail: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= head + tail {
        return text.to_string();
    }
    let omitted = lines.len() - head - tail;
    let mut out = lines[..head].join("\n");
    write!(out, "\n... [{omitted} lines omitted] ...\n").ok();
    out.push_str(&lines[lines.len() - tail..].join("\n"));
    out
}

/// Renders `n: line` prefixed text, matching the read tool's output format.
#[must_use]
pub fn format_line_numbers(text: &str, offset: usize) -> String {
    let mut out = String::new();
    for (index, line) in text.lines().enumerate() {
        if index > 0 {
            out.push('\n');
        }
        write!(out, "{}: {}", offset + index + 1, line).ok();
    }
    out
}

/// Short single-line summary of a longer text.
#[must_use]
pub fn preview(text: &str, max: usize) -> String {
    let line = text.lines().next().unwrap_or("").trim();
    if line.chars().count() <= max {
        return line.to_string();
    }
    let mut out: String = line.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

#[must_use]
pub fn render_diff_text(path: &str, before: &str, after: &str) -> String {
    let mut out = format!("--- {path}\n+++ {path}\n");
    out.push_str(&unified_diff(before, after, 3));
    out
}

/// Folds the characters a model substitutes without noticing.
///
/// A model that read `"don’t"` and wrote `"don't"` has made a change it did not
/// intend, and an editing tool that rejects it costs a round trip to explain a
/// difference the model cannot perceive.
///
/// Every fold is one character to one character, which is the property that lets
/// a caller match against the folded text and still use the offsets it found:
/// folding never moves anything.
///
/// Shared by `edit` and `patch` rather than written twice, because two tools
/// disagreeing about which quotes are the same character is the kind of bug that
/// only shows up on the one file a user cares about.
#[must_use]
pub fn fold_typography(value: &str) -> String {
    value
        .chars()
        .map(|c| match c {
            '\u{2018}'..='\u{201B}' => '\'',
            '\u{201C}'..='\u{201F}' => '"',
            '\u{2010}'..='\u{2015}' | '\u{2212}' => '-',
            '\u{00A0}' | '\u{2002}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => ' ',
            other => other,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_reports_whether_it_cut() {
        assert_eq!(truncate_bytes("hello", 10), ("hello".to_string(), false));
        let (out, cut) = truncate_bytes("hello world", 5);
        assert!(cut);
        assert!(out.starts_with("hello"));
        assert!(out.contains("truncated"));
    }

    #[test]
    fn line_truncation_keeps_head_and_tail() {
        let text: String = (1..=100).map(|n| format!("line {n}\n")).collect();
        let (out, cut) = truncate_lines(&text, 10);
        assert!(cut);
        assert!(out.starts_with("line 1\n"));
        assert!(out.contains("[90 lines omitted]"));
        assert!(out.trim_end().ends_with("line 100"));
    }

    #[test]
    fn line_numbers_start_at_the_offset() {
        assert_eq!(format_line_numbers("a\nb", 9), "10: a\n11: b");
    }

    #[test]
    fn collapse_middle_marks_omitted_lines() {
        let text: String = (1..=10).map(|n| format!("{n}\n")).collect();
        assert_eq!(collapse_middle(&text, 2, 2), "1\n2\n... [6 lines omitted] ...\n9\n10");
    }

    #[test]
    fn token_estimate_scales_with_length() {
        assert!(estimate_tokens("a b c d e f") > 0);
        assert_eq!(estimate_tokens(""), 0);
    }
}
