//! Glob matching for permission rules. `*` and `**` both match any run of
//! characters (including path separators) so a pattern like `rm *` covers
//! `rm -rf /`; a pattern without a slash also matches basenames, so `*.env`
//! matches `apps/web/.env`.

/// Does `text` match `pattern`?
#[must_use]
pub(crate) fn is_match(text: &str, pattern: &str) -> bool {
    let pattern = pattern.trim();
    if pattern == "*" || pattern == "**" || pattern.is_empty() {
        return true;
    }
    let normalized_text = text.replace('\\', "/");
    let normalized_pattern = pattern.replace('\\', "/").trim_start_matches("./").to_string();

    if glob_match(&normalized_text, &normalized_pattern) {
        return true;
    }
    // "src/main.rs" should match "*.rs" and "main.rs".
    let basename_pattern = !normalized_pattern.contains('/');
    if basename_pattern {
        let basename = normalized_text.rsplit('/').next().unwrap_or(&normalized_text);
        return glob_match(basename, &normalized_pattern);
    }
    let without_prefix = normalized_pattern.strip_prefix("**/").unwrap_or(&normalized_pattern);
    glob_match(&normalized_text, without_prefix)
}

/// Iterative wildcard matcher supporting `*`, `**` and `?`. Backtracking is
/// table-driven so both star forms handle arbitrary input.
#[must_use]
pub(crate) fn glob_match(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    let (n, m) = (t.len(), p.len());
    // dp[i][j] = t[i..] matches p[j..]
    let mut dp = vec![vec![false; m + 1]; n + 1];
    dp[n][m] = true;

    for i in (0..=n).rev() {
        for j in (0..m).rev() {
            dp[i][j] = match p[j] {
                '*' if j + 1 < m && p[j + 1] == '*' => dp[i][j + 2] || (i < n && dp[i + 1][j]),
                '*' => dp[i][j + 1] || (i < n && dp[i + 1][j]),
                '?' => i < n && dp[i + 1][j + 1],
                expected => i < n && t[i] == expected && dp[i + 1][j + 1],
            };
        }
    }
    dp[0][0]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(text: &str, pattern: &str) -> bool {
        is_match(text, pattern)
    }

    #[test]
    fn wildcards_match_everything() {
        assert!(m("anything", "*"));
        assert!(m("anything", "**"));
        assert!(m("", ""));
    }

    #[test]
    fn star_matches_within_a_segment() {
        assert!(m("git status", "git *"));
        assert!(m("git status --short", "git *"));
        assert!(!m("git push origin main", "git push"));
        assert!(m("git push origin main", "git push *"));
    }

    #[test]
    fn extension_patterns_match_nested_paths() {
        assert!(m("src/main.rs", "*.rs"));
        assert!(m("main.rs", "*.rs"));
        assert!(m("a/b/c.ts", "*.ts"));
        assert!(!m("src/main.rs", "*.ts"));
        assert!(m(".env", "*.env"));
        assert!(m("apps/web/.env", "*.env"));
        assert!(!m(".env.example", "*.env"));
    }

    #[test]
    fn recursive_patterns_cross_segments() {
        assert!(m("apps/web/index.tsx", "**/*.tsx"));
        assert!(m("index.tsx", "**/*.tsx"));
        assert!(m("src/lib/mod.rs", "src/**"));
    }

    #[test]
    fn question_mark_matches_one_character() {
        assert!(m("a.rs", "?.rs"));
        assert!(!m("ab.rs", "?.rs"));
    }

    #[test]
    fn prefixes_are_normalized() {
        assert!(m("src/main.rs", "./src/main.rs"));
        assert!(m("src\\main.rs", "src/main.rs"));
    }
}
