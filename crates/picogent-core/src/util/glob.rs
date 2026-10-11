//! Glob and file search helpers backed by the `ignore` walker, so gitignore
//! rules and hidden-file handling match what developers expect.

use globset::{Glob, GlobMatcher};
use ignore::WalkBuilder;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct GlobOptions {
    pub include_hidden: bool,
    pub respect_gitignore: bool,
    pub follow_symlinks: bool,
    pub max_depth: Option<usize>,
}

impl Default for GlobOptions {
    fn default() -> Self {
        GlobOptions {
            include_hidden: false,
            respect_gitignore: true,
            follow_symlinks: false,
            max_depth: None,
        }
    }
}

pub fn glob_paths(root: impl AsRef<Path>, pattern: &str, limit: usize, options: &GlobOptions) -> Vec<PathBuf> {
    let root = root.as_ref();
    let matcher = match build_matcher(pattern) {
        Some(matcher) => matcher,
        None => return Vec::new(),
    };
    let mut results = Vec::new();
    let absolute = pattern.starts_with('/') || pattern.starts_with('\\') || pattern.contains(':');
    for entry in WalkBuilder::new(root)
        .hidden(!options.include_hidden)
        .git_ignore(options.respect_gitignore)
        .require_git(false)
        .follow_links(options.follow_symlinks)
        .max_depth(options.max_depth)
        .build()
        .filter_map(Result::ok)
    {
        let path = entry.path();
        if path == root {
            continue;
        }
        let candidate = if absolute { path.to_path_buf() } else { strip_root(path, root) };
        if !matcher.is_match(&candidate) && !matcher.is_match(path) {
            continue;
        }
        let is_dir = entry.file_type().is_some_and(|kind| kind.is_dir());
        results.push((path.to_path_buf(), is_dir));
        if results.len() >= limit {
            break;
        }
    }
    sort_results(results)
}

fn sort_results(mut results: Vec<(PathBuf, bool)>) -> Vec<PathBuf> {
    results.sort_by(|a, b| match (a.1, b.1) {
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => a.0.cmp(&b.0),
    });
    results.into_iter().map(|(path, _)| path).collect()
}

fn strip_root(path: &Path, root: &Path) -> PathBuf {
    path.strip_prefix(root).map(Path::to_path_buf).unwrap_or_else(|_| path.to_path_buf())
}

/// Tries the pattern as given, then as a `**/`-prefixed pattern so bare names
/// like `*.rs` match at any depth.
pub fn build_matcher(pattern: &str) -> Option<GlobMatcher> {
    let normalized = pattern.trim_start_matches("./").replace('\\', "/");
    let candidates = [
        normalized.clone(),
        format!("**/{normalized}"),
        format!("{normalized}/**"),
    ];
    for candidate in candidates {
        if let Ok(glob) = Glob::new(&candidate) {
            return Some(glob.compile_matcher());
        }
    }
    None
}

pub fn glob_files(root: impl AsRef<Path>, pattern: &str, limit: usize) -> Vec<PathBuf> {
    glob_paths(root, pattern, limit, &GlobOptions::default())
        .into_iter()
        .filter(|path| path.is_file())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src").join("nested")).unwrap();
        std::fs::write(dir.path().join("src").join("lib.rs"), "fn main() {}").unwrap();
        std::fs::write(dir.path().join("src").join("nested").join("mod.rs"), "mod a;").unwrap();
        std::fs::write(dir.path().join("README.md"), "hi").unwrap();
        std::fs::write(dir.path().join(".hidden.rs"), "hidden").unwrap();
        std::fs::create_dir_all(dir.path().join("target")).unwrap();
        std::fs::write(dir.path().join(".gitignore"), "target/\n").unwrap();
        dir
    }

    #[test]
    fn globs_by_extension_at_any_depth() {
        let dir = tree();
        let found = glob_files(dir.path(), "*.rs", 50);
        assert!(found.iter().any(|p| p.ends_with("src/lib.rs")), "{found:?}");
        assert!(found.iter().any(|p| p.ends_with("src/nested/mod.rs")), "{found:?}");
        assert!(!found.iter().any(|p| p.ends_with(".hidden.rs")));
    }

    #[test]
    fn globs_respect_gitignore() {
        let dir = tree();
        std::fs::write(dir.path().join("target").join("crate.rs"), "junk").unwrap();
        let found = glob_files(dir.path(), "**/*.rs", 50);
        assert!(!found.iter().any(|p| p.starts_with(dir.path().join("target"))));
    }

    #[test]
    fn globs_can_include_hidden() {
        let dir = tree();
        let mut options = GlobOptions::default();
        options.include_hidden = true;
        let found = glob_paths(dir.path(), "*.rs", 50, &options);
        assert!(found.iter().any(|p| p.ends_with(".hidden.rs")));
    }

    #[test]
    fn directories_are_matched_too() {
        let dir = tree();
        let found = glob_paths(dir.path(), "src/**", 50, &GlobOptions::default());
        assert!(!found.is_empty());
    }

    #[test]
    fn invalid_patterns_match_nothing() {
        let dir = tree();
        assert!(glob_files(dir.path(), "[", 10).is_empty());
    }
}
