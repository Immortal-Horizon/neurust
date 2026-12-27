//! Small text helpers used by context budgeting and compaction.

use std::fmt::Write;

/// Rough token estimate. Good enough for context budgeting and display.
#[must_use]
pub(crate) fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let chars = text.chars().count();
    chars / 4 + text.split_whitespace().count() / 2
}

/// Truncates text to `max_bytes`, appending an ellipsis marker when cut.
#[must_use]
pub(crate) fn truncate_bytes(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_string(), false);
    }
    const MARKER: &str = "\n... [truncated]";
    if max_bytes == 0 {
        return (String::new(), true);
    }
    let content_budget =
        if max_bytes >= MARKER.len() { max_bytes - MARKER.len() } else { max_bytes };
    let mut end = content_budget.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = text[..end].to_string();
    if max_bytes >= MARKER.len() {
        out.push_str(MARKER);
    }
    (out, true)
}

/// Keeps the first `head` and last `tail` lines, collapsing the middle.
#[must_use]
pub(crate) fn collapse_middle(text: &str, head: usize, tail: usize) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn truncation_reports_whether_it_cut() {
        assert_eq!(truncate_bytes("hello", 10), ("hello".to_string(), false));
        let (out, cut) = truncate_bytes("hello world", 5);
        assert!(cut);
        assert!(out.len() <= 5);
    }

    #[test]
    fn truncation_never_exceeds_the_rendered_byte_budget() {
        for budget in 0.."λabcdefghijk".len() {
            let (out, cut) = truncate_bytes("λabcdefghijk", budget);
            assert!(cut);
            assert!(out.len() <= budget);
            assert!(std::str::from_utf8(out.as_bytes()).is_ok());
        }
        let (out, cut) = truncate_bytes("0123456789", 20);
        assert!(!cut);
        assert_eq!(out, "0123456789");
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
