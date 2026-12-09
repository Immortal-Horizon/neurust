//! What the model is told about the repository it is working in.
//!
//! A model that knows the branch name and whether the tree is dirty reasons
//! differently: it will not suggest `git checkout main` on a dirty tree it never
//! saw, and it will not claim a change is committed.
//!
//! Two things here are load-bearing:
//!
//! `.git` is not always a directory. In a linked worktree or a submodule it is a
//! file whose only content is `gitdir: <path>`. Reading `.git/HEAD` directly
//! silently reports "not a repository" for every worktree.
//!
//! Absent is not clean. A repository we could not read is reported as `Unknown`,
//! not as `Clean`; telling a model a dirty tree is clean because a subprocess
//! failed is a confident wrong answer.

use futures_util::future::BoxFuture;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// Supplies repository context for an agent turn.
///
/// Hosts that enforce process isolation can run the fixed status query inside
/// their verified worker sandbox. If that backend is unavailable, they should
/// return an unknown snapshot instead of falling back to a host subprocess.
pub trait RepoStateProvider: Send + Sync {
    fn snapshot<'a>(&'a self, start: &'a Path, stop: &'a Path) -> BoxFuture<'a, RepoState>;
}

/// Compatibility provider for library hosts that have not installed a
/// sandboxed implementation.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProcessRepoStateProvider;

impl RepoStateProvider for ProcessRepoStateProvider {
    fn snapshot<'a>(&'a self, start: &'a Path, stop: &'a Path) -> BoxFuture<'a, RepoState> {
        Box::pin(async move { discover(start, stop) })
    }
}

/// A fail-closed provider for hosts that cannot safely launch the query.
#[derive(Clone, Copy, Debug, Default)]
pub struct UnavailableRepoStateProvider;

impl RepoStateProvider for UnavailableRepoStateProvider {
    fn snapshot<'a>(&'a self, _start: &'a Path, _stop: &'a Path) -> BoxFuture<'a, RepoState> {
        Box::pin(async { RepoState::default() })
    }
}

/// One path git reports as changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    Modified(String),
    Added(String),
    Deleted(String),
    Renamed { from: String, to: String },
    Untracked(String),
}

impl Change {
    /// The path a human would name.
    #[must_use]
    pub fn path(&self) -> &str {
        match self {
            Change::Modified(p) | Change::Added(p) | Change::Deleted(p) | Change::Untracked(p) => p,
            Change::Renamed { to, .. } => to,
        }
    }

    #[must_use]
    pub fn code(&self) -> &'static str {
        match self {
            Change::Modified(_) => "M",
            Change::Added(_) => "A",
            Change::Deleted(_) => "D",
            Change::Renamed { .. } => "R",
            Change::Untracked(_) => "?",
        }
    }
}

/// What is known about the working tree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cleanliness {
    /// Every changed path was read and listed.
    #[default]
    Clean,
    /// Changed paths were read, but there were more than the cap.
    Dirty { truncated: bool },
    /// The repository exists but could not be read.
    ///
    /// Distinct from `Clean` on purpose. `git` missing, `.git` unreadable and a
    /// broken `gitdir` pointer all land here, and each of them means the agent
    /// should not assume the tree is untouched.
    Unknown,
}

/// A snapshot of the repository at one moment.
#[derive(Clone, Debug, Default)]
pub struct RepoState {
    pub is_repo: bool,
    /// `None` on a detached HEAD.
    pub branch: Option<String>,
    pub detached: bool,
    pub cleanliness: Cleanliness,
    /// At most `CHANGE_LIMIT` entries; `Cleanliness::Dirty { truncated }` says
    /// whether that is the whole story.
    pub changes: Vec<Change>,
    /// How many paths changed in total, which is more than `changes.len()`
    /// whenever the list was capped.
    ///
    /// Carried separately because the count is the part the model needs and the
    /// list is the part it can only skim. Deriving one from the other reports a
    /// truncated list of forty as forty-one.
    pub changed_total: usize,
    /// True when git itself could not be run.
    pub git_missing: bool,
}

/// How many changed paths to name before summarising the rest.
///
/// A model does not read four hundred paths, and pasting them costs more than
/// knowing that there are four hundred. The count is reported either way.
pub const CHANGE_LIMIT: usize = 40;

/// Reads the repository state for `start`, walking up to `stop` inclusive.
///
/// The boundary matters and is not "the filesystem root". Stopping at the root
/// would find `$HOME/.git` on a machine where home is a repository and cheerfully
/// report on the user's dotfiles; the project's own tree is the outermost place
/// we are entitled to look.
///
/// Starting from the working directory rather than the workspace root is what
/// makes a subdirectory work: running in `repo/src/` and being told "not a git
/// repository" is a lie the model will act on.
#[must_use]
pub fn discover(start: &Path, stop: &Path) -> RepoState {
    match find_root(start, stop) {
        Some(root) => read_at(&root),
        None => {
            RepoState { is_repo: false, cleanliness: Cleanliness::Unknown, ..Default::default() }
        }
    }
}

/// Reads `root` on the assumption that it *is* the repository root.
///
/// [`discover`] is the one to call unless the root is already known.
#[must_use]
pub fn read_at(root: &Path) -> RepoState {
    read_at_with_status(root, porcelain(root))
}

/// Builds repository context from a host-supplied, bounded `git status`
/// result. `None` means the query could not be run or returned a failure.
///
/// This lets a host run Git inside its verified worker boundary while the
/// engine retains ownership of porcelain parsing and prompt representation.
#[must_use]
pub fn from_status_output(start: &Path, stop: &Path, status: Option<&str>) -> RepoState {
    match find_root(start, stop) {
        Some(root) => read_at_with_status(&root, status.map(split_porcelain)),
        None => {
            RepoState { is_repo: false, cleanliness: Cleanliness::Unknown, ..Default::default() }
        }
    }
}

/// Builds repository context from `git status --porcelain=v1 --branch -z`
/// output produced by a host-owned query.
///
/// Unlike [`from_status_output`], this parser does not inspect `.git`, `HEAD`,
/// or any other workspace path. A sandboxed host can therefore return only the
/// bounded query output, without granting the engine access to repository
/// metadata outside the sandbox. `None` means the host could not safely obtain
/// the output, so repository context is omitted.
#[must_use]
pub fn from_porcelain_v1_status_output(status: Option<&str>) -> RepoState {
    let Some(status) = status else { return RepoState::default() };
    let mut records = split_porcelain(status);
    let Some(header) = records.first().and_then(|record| parse_branch_header(record)) else {
        return RepoState {
            is_repo: true,
            cleanliness: Cleanliness::Unknown,
            ..Default::default()
        };
    };
    let changes = records.drain(1..).collect::<Vec<_>>();
    let changed_total = changes.len();
    RepoState {
        is_repo: true,
        branch: header.0,
        detached: header.1,
        cleanliness: if changed_total == 0 {
            Cleanliness::Clean
        } else {
            Cleanliness::Dirty { truncated: changed_total > CHANGE_LIMIT }
        },
        changes: changes.into_iter().take(CHANGE_LIMIT).map(|line| parse_line(&line)).collect(),
        changed_total,
        git_missing: false,
    }
}

fn read_at_with_status(root: &Path, lines: Option<Vec<String>>) -> RepoState {
    let Some(git_dir) = git_dir(root) else {
        return RepoState {
            is_repo: false,
            cleanliness: Cleanliness::Unknown,
            ..Default::default()
        };
    };
    let (branch, detached) = read_head(&git_dir);
    let mut state = RepoState {
        is_repo: true,
        branch,
        detached,
        cleanliness: Cleanliness::Unknown,
        changes: Vec::new(),
        changed_total: 0,
        git_missing: false,
    };
    match lines {
        None => {
            state.git_missing = true;
            state
        }
        Some(lines) => {
            state.changed_total = lines.len();
            state.changes =
                lines.into_iter().take(CHANGE_LIMIT).map(|line| parse_line(&line)).collect();
            state.cleanliness = match state.changed_total {
                0 => Cleanliness::Clean,
                _ => Cleanliness::Dirty { truncated: state.changed_total > CHANGE_LIMIT },
            };
            state
        }
    }
}

/// Walks up from `start` looking for a repository, never past `stop`.
fn find_root(start: &Path, stop: &Path) -> Option<PathBuf> {
    let mut current = Some(start);
    while let Some(dir) = current {
        if git_dir(dir).is_some() {
            return Some(dir.to_path_buf());
        }
        if dir == stop {
            return None;
        }
        current = dir.parent();
    }
    None
}

/// Reads the repository state under `root`, which must be the root itself.
#[must_use]
pub fn read(root: &Path) -> RepoState {
    read_at(root)
}

/// The real git directory for `root`, following a worktree's `gitdir:` pointer.
///
/// Returns `None` when this is not a repository at all.
fn git_dir(root: &Path) -> Option<PathBuf> {
    let dot_git = root.join(".git");
    let meta = std::fs::metadata(&dot_git).ok()?;
    if meta.is_dir() {
        return Some(dot_git);
    }
    // A file: `gitdir: <path>`. The path may be relative to `root`.
    let text = std::fs::read_to_string(&dot_git).ok()?;
    let target = text.trim().strip_prefix("gitdir:")?.trim();
    let path = PathBuf::from(target);
    let resolved = if path.is_absolute() { path } else { root.join(path) };
    // Trust the pointer but check it: a stale `gitdir` line should read as "no
    // repository", not as a panic on the next `.join`.
    resolved.is_dir().then_some(resolved)
}

/// Reads `HEAD` out of the git directory.
fn read_head(git_dir: &Path) -> (Option<String>, bool) {
    let Ok(text) = std::fs::read_to_string(git_dir.join("HEAD")) else {
        return (None, false);
    };
    let head = text.trim();
    match head.strip_prefix("ref: refs/heads/") {
        Some(branch) => (Some(branch.to_string()), false),
        // A raw object id: detached HEAD. Reporting it as a branch name would
        // put an opaque hash where a name belongs.
        _ => (None, head.len() >= 7),
    }
}

/// `git status --porcelain -z`, or `None` if git could not be run.
fn porcelain(root: &Path) -> Option<Vec<String>> {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["status", "--porcelain", "-z", "--untracked-files=normal"])
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Some(split_porcelain(&text))
}

/// Splits `-z` porcelain output into one entry per record.
///
/// Renames emit *two* NUL-separated records - the new path, then the old - so
/// they are re-joined here. Treating them as two separate changes would tell the
/// model a file was renamed and another was modified, neither of which is true.
fn split_porcelain(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut pending: Option<String> = None;
    for record in text.split('\0').filter(|r| !r.is_empty()) {
        if let Some(first) = pending.take() {
            out.push(format!("{first}\0{record}"));
            continue;
        }
        // Status sits in the first byte: R is a rename, C a copy. Checking the
        // first byte rather than the string is what lets "R  x" and "RM x" both
        // match, and the worktree status letter is irrelevant to the pairing.
        let is_paired = matches!(record.as_bytes().first(), Some(b'R' | b'C'));
        if is_paired {
            pending = Some(record.to_string());
        } else {
            out.push(record.to_string());
        }
    }
    out
}

fn parse_branch_header(record: &str) -> Option<(Option<String>, bool)> {
    let header = record.strip_prefix("## ")?;
    if header == "HEAD (no branch)" {
        return Some((None, true));
    }
    let header = header.strip_prefix("No commits yet on ").unwrap_or(header);
    let branch = header.split_once("...").map_or(header, |(branch, _)| branch);
    let branch = branch.split_once(" [").map_or(branch, |(branch, _)| branch);
    if branch.is_empty() {
        return None;
    }
    Some((Some(branch.to_owned()), false))
}

/// Parses one porcelain record. `XY path`, or `XY new\0old` for a rename.
fn parse_line(line: &str) -> Change {
    // Exactly two status bytes then one space. Splitting on the *first* space
    // would read "A  new.rs" as status "A" and leave a leading space in the
    // path, and " M f.rs" as status "", both wrong.
    if line.len() < 3 || !line.is_char_boundary(3) {
        return Change::Modified(line.to_string());
    }
    let (code, rest) = line.split_at(3);
    if !code.ends_with(' ') {
        return Change::Modified(line.to_string());
    }
    let mut halves = rest.splitn(2, '\0');
    let primary = halves.next().unwrap_or_default().to_string();
    if let Some(old) = halves.next() {
        return Change::Renamed { from: old.to_string(), to: primary };
    }
    let Some(status) = code.as_bytes().first() else {
        return Change::Modified(primary);
    };
    // The index status is the first byte; a deletion can appear in either
    // column, so test both rather than only the index.
    let deleted = code.as_bytes().contains(&b'D');
    match status {
        b'A' => Change::Added(primary),
        b'?' => Change::Untracked(primary),
        _ if deleted => Change::Deleted(primary),
        _ => Change::Modified(primary),
    }
}

/// Whether the cached snapshot is still current.
///
/// Git's own signal: the mtimes of `HEAD` and `index`. Cheap, and it means a
/// checkout or a stage invalidates the cache without a subprocess.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fingerprint {
    head: Option<SystemTime>,
    index: Option<SystemTime>,
    branch: Option<String>,
}

impl Fingerprint {
    #[must_use]
    pub fn of(root: &Path) -> Self {
        let Some(git_dir) = git_dir(root) else {
            return Self::default();
        };
        let mtime = |path: PathBuf| std::fs::metadata(path).ok().and_then(|m| m.modified().ok());
        let (branch, _) = read_head(&git_dir);
        Self { head: mtime(git_dir.join("HEAD")), index: mtime(git_dir.join("index")), branch }
    }
}

impl RepoState {
    /// A stable key for this snapshot, so an unchanged repository is not
    /// re-read on every turn.
    #[must_use]
    pub fn fingerprint(&self, root: &Path) -> Fingerprint {
        Fingerprint::of(root)
    }

    /// One line for the system prompt, or `None` when there is nothing worth
    /// saying.
    ///
    /// `None` for a clean tree is deliberate: "Git repository: yes, clean" on
    /// every single turn is noise the model has to read past.
    #[must_use]
    pub fn summary(&self, limit: usize) -> Option<String> {
        if !self.is_repo {
            return None;
        }
        let mut out = String::new();
        match (&self.branch, self.detached) {
            (Some(branch), _) => {
                write!(out, " on branch `{branch}`").ok();
            }
            (None, true) => out.push_str(" on a detached HEAD"),
            (None, false) => out.push_str(", branch unreadable"),
        }
        match self.cleanliness {
            Cleanliness::Clean => {
                out.push_str(", working tree clean");
            }
            Cleanliness::Dirty { truncated } => {
                let shown = self.changes.len();
                let total = self.changed_total.max(shown);
                write!(out, ", {total} uncommitted change{}", if total == 1 { "" } else { "s" })
                    .ok();
                for change in self.changes.iter().take(limit) {
                    write!(out, "\n  {} {}", change.code(), change.path()).ok();
                }
                if shown > limit {
                    write!(out, "\n  … and {} more", shown - limit).ok();
                } else if truncated {
                    write!(
                        out,
                        "\n  … and more ({} changes in total, showing {CHANGE_LIMIT})",
                        total
                    )
                    .ok();
                }
            }
            Cleanliness::Unknown => {
                // Never "clean". A git that would not run is not a tidy tree.
                let why = if self.git_missing {
                    "`git` is not on PATH"
                } else {
                    "git did not report a status"
                };
                write!(
                    out,
                    ", working tree UNKNOWN — {why}. Do not assume the tree is clean \
                     or that anything is committed."
                )
                .ok();
            }
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp() -> tempfile::TempDir {
        tempfile::tempdir().expect("tempdir")
    }

    fn write(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdir");
        std::fs::write(path, text).expect("write");
    }

    #[test]
    fn parses_sandbox_status_and_branch_without_reading_workspace_metadata() {
        let state = from_porcelain_v1_status_output(Some(
            "## feature/topic...origin/feature/topic [ahead 2, behind 1]\0 M src/main.rs\0?? notes.txt\0",
        ));

        assert!(state.is_repo);
        assert_eq!(state.branch.as_deref(), Some("feature/topic"));
        assert!(!state.detached);
        assert_eq!(state.changed_total, 2);
        assert_eq!(state.changes[0], Change::Modified("src/main.rs".into()));
        assert_eq!(state.changes[1], Change::Untracked("notes.txt".into()));
    }

    #[test]
    fn parses_unborn_and_detached_branch_headers_from_sandbox_status() {
        let unborn = from_porcelain_v1_status_output(Some("## No commits yet on initial\0"));
        assert_eq!(unborn.branch.as_deref(), Some("initial"));
        assert!(!unborn.detached);

        let detached = from_porcelain_v1_status_output(Some("## HEAD (no branch)\0"));
        assert_eq!(detached.branch, None);
        assert!(detached.detached);
    }

    #[test]
    fn unavailable_or_malformed_sandbox_status_never_reports_a_clean_repository() {
        let unavailable = from_porcelain_v1_status_output(None);
        assert_eq!(unavailable.summary(5), None);

        let malformed = from_porcelain_v1_status_output(Some(" M file.rs\0"));
        assert!(malformed.is_repo);
        assert_eq!(malformed.cleanliness, Cleanliness::Unknown);
        assert!(malformed.summary(5).expect("unknown repository summary").contains("UNKNOWN"));
    }

    /// A normal repository: `.git` is a directory.
    #[test]
    fn reads_a_plain_repository() {
        let dir = temp();
        let root = dir.path();
        write(&root.join(".git/HEAD"), "ref: refs/heads/main\n");

        let state = read(root);
        assert!(state.is_repo);
        assert_eq!(state.branch.as_deref(), Some("main"));
        assert!(!state.detached);
    }

    /// The bug this module exists to fix: in a linked worktree `.git` is a file.
    #[test]
    fn reads_a_worktree_where_dot_git_is_a_file() {
        let dir = temp();
        let root = dir.path().join("wt");
        // Real git writes `gitdir: <path>` with no space after the colon.
        write(&root.join(".git"), "gitdir: ../.git/worktrees/wt\n");
        write(&dir.path().join(".git/worktrees/wt/HEAD"), "ref: refs/heads/feature\n");

        let state = read(&root);
        assert!(state.is_repo, "a worktree was reported as not a repository");
        assert_eq!(state.branch.as_deref(), Some("feature"));
    }

    /// An absolute `gitdir:` is used as-is.
    #[test]
    fn reads_an_absolute_gitdir_pointer() {
        let dir = temp();
        let real = dir.path().join("real-git");
        write(&real.join("HEAD"), "ref: refs/heads/abs\n");
        let root = dir.path().join("wt");
        write(&root.join(".git"), &format!("gitdir: {}\n", real.display()));

        assert_eq!(read(&root).branch.as_deref(), Some("abs"));
    }

    /// A stale pointer must read as "not a repository", not panic on the join.
    #[test]
    fn a_stale_gitdir_pointer_is_not_a_repository() {
        let dir = temp();
        let root = dir.path();
        write(&root.join(".git"), "gitdir: ../gone/elsewhere\n");

        let state = read(root);
        assert!(!state.is_repo);
    }

    /// A detached HEAD is not a branch. Reporting the object id as a name puts
    /// a hash where a branch name belongs.
    #[test]
    fn a_detached_head_is_not_reported_as_a_branch() {
        let dir = temp();
        let root = dir.path();
        write(&root.join(".git/HEAD"), "3f2a1b9c4d5e6f708192a3b4c5d6e7f8091a2b3c\n");

        let state = read(root);
        assert_eq!(state.branch, None);
        assert!(state.detached);
        assert!(state.summary(5).expect("summary").contains("detached HEAD"));
    }

    #[test]
    fn not_a_repository_says_nothing() {
        let dir = temp();
        let state = read(dir.path());
        assert!(!state.is_repo);
        assert_eq!(state.summary(5), None, "a non-repo should produce no summary line");
    }

    /// A stale `gitdir` pointer must read as "not a repository", not panic.
    #[test]
    fn an_unreadable_tree_is_never_reported_as_clean() {
        // Constructed rather than produced by a subprocess: whether `git` is
        // installed on the machine running the tests would otherwise decide
        // whether this assertion runs at all.
        for git_missing in [true, false] {
            let state = RepoState {
                is_repo: true,
                branch: Some("main".into()),
                cleanliness: Cleanliness::Unknown,
                git_missing,
                ..Default::default()
            };
            let summary = state.summary(5).expect("summary");
            assert!(summary.contains("UNKNOWN"), "{summary}");
            // The *phrase*, not the word: the warning tells the model not to
            // assume the tree is clean, so a bare "clean" check fails on a
            // correct message.
            assert!(!summary.contains("tree clean"), "{summary}");
        }
    }

    #[test]
    fn parses_porcelain_records() {
        assert_eq!(parse_line(" M src/main.rs"), Change::Modified("src/main.rs".into()));
        assert_eq!(parse_line("A  new.rs"), Change::Added("new.rs".into()));
        assert_eq!(parse_line(" D gone.rs"), Change::Deleted("gone.rs".into()));
        assert_eq!(parse_line("?? scratch.txt"), Change::Untracked("scratch.txt".into()));
        assert_eq!(
            parse_line("R  new/name.rs\0old/name.rs"),
            Change::Renamed { from: "old/name.rs".into(), to: "new/name.rs".into() }
        );
    }

    /// A rename is two records. Reporting it as two changes would tell the
    /// model a file was renamed and another was modified, neither of which is true.
    #[test]
    fn a_rename_is_one_change_not_two() {
        let out = split_porcelain("R  new.rs\0old.rs\0 M other.rs\0");
        assert_eq!(out.len(), 2, "expected the rename and one modification: {out:?}");
        assert_eq!(
            parse_line(&out[0]),
            Change::Renamed { from: "old.rs".into(), to: "new.rs".into() }
        );
        assert_eq!(parse_line(&out[1]), Change::Modified("other.rs".into()));
    }

    #[test]
    fn a_clean_tree_summarises_in_one_line() {
        let state = RepoState {
            is_repo: true,
            branch: Some("main".into()),
            cleanliness: Cleanliness::Clean,
            ..Default::default()
        };
        assert_eq!(state.summary(5).as_deref(), Some(" on branch `main`, working tree clean"));
    }

    #[test]
    fn changes_are_listed_and_counted() {
        let state = RepoState {
            is_repo: true,
            branch: Some("main".into()),
            cleanliness: Cleanliness::Dirty { truncated: true },
            changes: vec![
                Change::Modified("a.rs".into()),
                Change::Untracked("b.txt".into()),
                Change::Deleted("c.rs".into()),
            ],
            changed_total: 12,
            ..Default::default()
        };
        let summary = state.summary(5).expect("summary");
        // The count is the *total*, not the number of rows we kept. Deriving it
        // from `changes.len()` reports a capped list as a longer one.
        assert!(summary.contains("12 uncommitted changes"), "{summary}");
        assert!(summary.contains("M a.rs"), "{summary}");
        assert!(summary.contains("? b.txt"), "{summary}");

        let short = state.summary(1).expect("summary");
        assert!(short.contains("and 2 more"), "{short}");
    }

    /// Truncation is the difference between "there are more" and "that is all
    /// of them", and the model needs to know which it is looking at.
    #[test]
    fn truncation_is_reported() {
        let base = RepoState {
            is_repo: true,
            branch: Some("main".into()),
            changes: vec![Change::Modified("a.rs".into())],
            changed_total: 1,
            ..Default::default()
        };
        let whole =
            RepoState { cleanliness: Cleanliness::Dirty { truncated: false }, ..base.clone() };
        // Exactly, because "1 uncommitted changes" is the kind of thing that
        // ships. Equality rather than `contains` so a stray letter cannot slip past.
        assert_eq!(
            whole.summary(5).as_deref(),
            Some(" on branch `main`, 1 uncommitted change\n  M a.rs")
        );

        let capped = RepoState {
            cleanliness: Cleanliness::Dirty { truncated: true },
            changed_total: 41,
            ..base
        };
        assert!(
            capped.summary(5).expect("summary").contains("41 uncommitted changes"),
            "a truncated list miscounted itself"
        );
    }

    /// The system prompt must not tell the model the tree is clean when we do
    /// not know. This is the assertion that would catch a regression to `Clean`.
    #[test]
    fn unknown_never_renders_as_clean() {
        for git_missing in [true, false] {
            let state = RepoState {
                is_repo: true,
                branch: Some("main".into()),
                cleanliness: Cleanliness::Unknown,
                git_missing,
                ..Default::default()
            };
            let summary = state.summary(5).expect("summary");
            assert!(summary.contains("UNKNOWN"), "{summary}");
            assert!(!summary.contains(", working tree clean"), "{summary}");
            assert!(summary.contains("Do not assume"), "{summary}");
        }
    }

    /// A path containing a space must survive the split; git quotes such paths
    /// and a naive `split(' ')` turns one file into two.
    ///
    /// The status is always exactly two bytes plus one separator space, so a
    /// third space belongs to the path.
    #[test]
    fn paths_with_spaces_are_not_split() {
        assert_eq!(parse_line(" M a b.rs").path(), "a b.rs");
        assert_eq!(parse_line("?? two words.txt").path(), "two words.txt");
        assert_eq!(parse_line("A  leading and trailing.txt").path(), "leading and trailing.txt");
    }

    /// Running from a subdirectory must still find the repository.
    ///
    /// This is the ordinary case, a run started in `repo/src/`, and before
    /// discovery existed it reported "not a git repository", which the model
    /// would then act on.
    #[test]
    fn discovery_walks_up_from_a_subdirectory() {
        let dir = temp();
        let root = dir.path();
        write(&root.join(".git/HEAD"), "ref: refs/heads/main\n");
        let nested = root.join("src/deep/deeper");
        std::fs::create_dir_all(&nested).expect("mkdir");

        let state = discover(&nested, root);
        assert!(state.is_repo, "a subdirectory of a repository was reported as not one");
        assert_eq!(state.branch.as_deref(), Some("main"));
    }

    /// The walk stops at the project. Without a boundary it would climb to the
    /// filesystem root and report on `$HOME/.git` - the user's dotfiles, not the
    /// project they asked about.
    #[test]
    fn discovery_does_not_climb_past_the_project() {
        let dir = temp();
        let root = dir.path();
        // A repository at the top, and a project boundary below it with none.
        write(&root.join(".git/HEAD"), "ref: refs/heads/home\n");
        let project = root.join("work/project");
        std::fs::create_dir_all(&project).expect("mkdir");

        let state = discover(&project, &project);
        assert!(
            !state.is_repo,
            "discovery escaped the project boundary and found an unrelated repository"
        );
    }
}
