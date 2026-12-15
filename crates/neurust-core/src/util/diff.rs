//! Line diffing used by the edit/write tools, the session diff view and the TUI.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiffOp {
    Equal,
    Insert,
    Delete,
}

#[derive(Clone, Debug)]
pub struct DiffLine {
    pub op: DiffOp,
    pub text: String,
    pub old_index: Option<usize>,
    pub new_index: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct LineDiff {
    pub lines: Vec<DiffLine>,
}

impl LineDiff {
    #[must_use]
    pub fn added(&self) -> usize {
        self.lines.iter().filter(|line| line.op == DiffOp::Insert).count()
    }

    #[must_use]
    pub fn removed(&self) -> usize {
        self.lines.iter().filter(|line| line.op == DiffOp::Delete).count()
    }
}

/// Longest-common-subsequence line diff. Inputs larger than the limit fall back
/// to a wholesale replacement so pathological inputs cannot blow up memory.
#[must_use]
pub fn diff_lines(old: &str, new: &str) -> LineDiff {
    const MAX_CELLS: usize = 4_000_000;
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    if old_lines.len().saturating_mul(new_lines.len()) > MAX_CELLS {
        return LineDiff {
            lines: old_lines
                .iter()
                .enumerate()
                .map(|(index, text)| DiffLine {
                    op: DiffOp::Delete,
                    text: (*text).to_string(),
                    old_index: Some(index),
                    new_index: None,
                })
                .chain(new_lines.iter().enumerate().map(|(index, text)| DiffLine {
                    op: DiffOp::Insert,
                    text: (*text).to_string(),
                    old_index: None,
                    new_index: Some(index),
                }))
                .collect(),
        };
    }

    let n = old_lines.len();
    let m = new_lines.len();
    let mut table = vec![0u32; (n + 1) * (m + 1)];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            table[i * (m + 1) + j] = if old_lines[i] == new_lines[j] {
                table[(i + 1) * (m + 1) + j + 1] + 1
            } else {
                table[(i + 1) * (m + 1) + j].max(table[i * (m + 1) + j + 1])
            };
        }
    }

    let mut lines = Vec::with_capacity(n + m);
    let (mut i, mut j) = (0, 0);
    while i < n && j < m {
        if old_lines[i] == new_lines[j] {
            lines.push(DiffLine {
                op: DiffOp::Equal,
                text: old_lines[i].to_string(),
                old_index: Some(i),
                new_index: Some(j),
            });
            i += 1;
            j += 1;
        } else if table[(i + 1) * (m + 1) + j] >= table[i * (m + 1) + j + 1] {
            lines.push(DiffLine {
                op: DiffOp::Delete,
                text: old_lines[i].to_string(),
                old_index: Some(i),
                new_index: None,
            });
            i += 1;
        } else {
            lines.push(DiffLine {
                op: DiffOp::Insert,
                text: new_lines[j].to_string(),
                old_index: None,
                new_index: Some(j),
            });
            j += 1;
        }
    }
    while i < n {
        lines.push(DiffLine {
            op: DiffOp::Delete,
            text: old_lines[i].to_string(),
            old_index: Some(i),
            new_index: None,
        });
        i += 1;
    }
    while j < m {
        lines.push(DiffLine {
            op: DiffOp::Insert,
            text: new_lines[j].to_string(),
            old_index: None,
            new_index: Some(j),
        });
        j += 1;
    }
    LineDiff { lines }
}

/// Unified diff with `context` lines around each change.
#[must_use]
pub fn unified_diff(old: &str, new: &str, context: usize) -> String {
    let diff = diff_lines(old, new);
    let mut out = String::new();
    let mut index = 0;
    while index < diff.lines.len() {
        if diff.lines[index].op == DiffOp::Equal {
            index += 1;
            continue;
        }
        let start = index.saturating_sub(context);
        let mut end = index + 1;
        while end < diff.lines.len() {
            match diff.lines[end].op {
                DiffOp::Equal => {
                    let run = diff.lines[end..]
                        .iter()
                        .take_while(|line| line.op == DiffOp::Equal)
                        .count();
                    if run > context * 2 {
                        break;
                    }
                    end += run.min(context * 2);
                }
                _ => end += 1,
            }
        }
        let end = end.min(diff.lines.len());
        for line in &diff.lines[start..end] {
            let prefix = match line.op {
                DiffOp::Equal => ' ',
                DiffOp::Insert => '+',
                DiffOp::Delete => '-',
            };
            out.push(prefix);
            out.push_str(&line.text);
            out.push('\n');
        }
        index = end;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_a_single_line_change() {
        let diff = diff_lines("a\nb\nc", "a\nB\nc");
        assert_eq!(diff.added(), 1);
        assert_eq!(diff.removed(), 1);
        assert!(unified_diff("a\nb\nc", "a\nB\nc", 1).contains("-b\n+B\n"));
    }

    #[test]
    fn handles_insertions_and_deletions() {
        assert_eq!(diff_lines("", "hello").added(), 1);
        assert_eq!(diff_lines("hello", "").removed(), 1);
        let diff = diff_lines("a\nb\nc\nd", "a\nx\nd");
        assert_eq!(diff.added(), 1);
        assert_eq!(diff.removed(), 2);
    }

    #[test]
    fn identical_inputs_produce_no_delta() {
        let diff = diff_lines("same\nlines", "same\nlines");
        assert_eq!(diff.added(), 0);
        assert_eq!(diff.removed(), 0);
    }

    #[test]
    fn unified_diff_includes_context() {
        let old: String = (1..=20).map(|n| format!("line {n}\n")).collect();
        let mut new = old.clone();
        new = new.replace("line 10", "line ten");
        let out = unified_diff(&old, &new, 2);
        assert!(out.contains("line 9"));
        assert!(out.contains("+line ten"));
        assert!(!out.contains("line 1\n"));
    }

    #[test]
    fn huge_inputs_fall_back_to_full_replacement() {
        let old: String = (1..=5000).map(|n| format!("{n}\n")).collect();
        let new = format!("{old}extra\n");
        let diff = diff_lines(&old, &new);
        assert!(diff.lines.len() > 5000);
    }
}
