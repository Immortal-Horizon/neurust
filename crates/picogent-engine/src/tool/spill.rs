//! Tool output that was too large to send, kept where the model can come back
//! for it.
//!
//! ## Why this exists
//!
//! Tool output is bounded, because an unbounded one takes the machine down. The
//! defect is what happens to the part that does not fit. It used to be dropped,
//! and `util/text.rs`'s own comment on the neighbouring helper says why that is
//! wrong: *"truncating the tail away throws away the part that matters: the error
//! at the end of a build."*
//!
//! `shell` already solved this — it spools every byte to a file and tells the
//! model to read again with a cursor — and `read` already solved it with
//! `offset`/`limit`. What was left was `webfetch`, `browser`, `sandbox`, and
//! **every error message**, none of which had anywhere to go back to. A
//! truncated error is the worst case: it is exactly when the model cannot ask
//! for the rest, because the rest is the diagnosis.
//!
//! So the output is kept, and the model is told where it is. The bound stops
//! costing information; it stops costing tokens.
//!
//! ## Why this directory is readable
//!
//! The file lands outside the workspace, where `read` would normally prompt for
//! `external_directory` permission — which would defeat the point, because a
//! prompt per spilled file is a prompt people answer `a` without reading.
//!
//! So the runner exempts *this directory and nothing else*, for the read action
//! only. The narrowness is the point:
//!
//! * It is a dedicated subtree, not the data directory. The database, the config
//!   and everything else in `data_dir()` stay outside it.
//! * Containment is checked after `resolve_path` has normalised the path, so
//!   `tool-output/../../tool-output/x` and a symlink both resolve to a real
//!   decision rather than a prefix match.
//! * No other action is exempt. A `write` naming this directory still fails the
//!   boundary check; the model may read what the harness wrote and may not write
//!   to where it writes.
//!
//! The alternative — teaching every future tool about this directory — is the
//! kind of thing that gets forgotten exactly once.
//!
//! ## Why the root is a parameter
//!
//! Every function here takes the directory it works in, and the public ones pass
//! [`root`]. That is so the tests can use a temporary directory instead of
//! writing into the real one — and `PICOGENT_DATA` cannot be set to arrange it,
//! because `std::env::set_var` is `unsafe` in edition 2024 and this project
//! carries a CI gate that forbids introducing any.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::time::Duration;

/// How long a spilled file is kept.
///
/// Matches the shell spool files, because they answer the same question and two
/// retention policies for two directories holding the same kind of thing is one
/// more number to get wrong.
pub const RETENTION: Duration = Duration::from_secs(7 * 24 * 60 * 60);

/// At most once a minute, so a session that spills fifty times does not walk the
/// directory fifty times.
const SWEEP_INTERVAL_MS: i64 = 60_000;

static LAST_SWEEP: AtomicI64 = AtomicI64::new(0);

/// The one directory the model may read without asking.
///
/// Under the host's data directory, so two hosts in one process spill into two
/// places rather than into one shared directory neither of them can account
/// for.
#[must_use]
pub fn root(identity: &crate::identity::Identity) -> PathBuf {
    identity.paths().data_dir.join("tool-output")
}

/// Where a given call's output is kept.
///
/// The session and call ids are provider-supplied strings, so they are sanitised
/// rather than trusted: a `../../` in a tool call id would otherwise write
/// outside the directory the exemption is scoped to, which is precisely the thing
/// the exemption must not allow.
#[must_use]
pub fn path_for(root: &Path, session_id: &str, call_id: &str) -> PathBuf {
    path_for_in(root, session_id, call_id)
}

fn path_for_in(root: &Path, session_id: &str, call_id: &str) -> PathBuf {
    root.join(sanitise(session_id)).join(format!("{}.txt", sanitise(call_id)))
}

/// Whether a resolved path is inside the spill directory.
///
/// Takes an already-resolved path. Callers must normalise first — the whole
/// point is that this is a containment check on a real path rather than a prefix
/// match on whatever the model typed.
#[must_use]
pub fn contains(root: &Path, path: &Path) -> bool {
    contains_in(root, path)
}

#[must_use]
fn contains_in(root: &Path, path: &Path) -> bool {
    let root = crate::tool::normalize(root);
    let path = crate::tool::normalize(path);
    path.starts_with(&root) && path != root
}

/// Bounds `text` to `limit` bytes, keeping the whole thing on disk when it does
/// not fit.
///
/// Returns the text to send and, when something was spilled, the path it went to.
/// The caller puts the path in the text and the metadata: a model told only in
/// metadata cannot use it, and one told only in prose cannot show it in a
/// transcript.
#[must_use]
pub fn bounded(root: &Path, text: &str, limit: usize, session_id: &str, call_id: &str) -> Spilled {
    bounded_in(root, text, limit, session_id, call_id)
}

fn bounded_in(root: &Path, text: &str, limit: usize, session_id: &str, call_id: &str) -> Spilled {
    if text.len() <= limit {
        return Spilled { path: None, total: 0, text: text.to_string() };
    }
    let total = text.len();
    // Named `kept`, not `text`: shadowing the parameter here is how the file ends
    // up holding the truncated head instead of the whole output, which is the
    // one thing this function exists to prevent.
    let (kept, truncated) = crate::util::truncate_bytes(text, limit);
    if !truncated {
        return Spilled { path: None, total, text: kept };
    }
    // A write that fails is not an error. The bound still applies, the model
    // still gets the head of the output, and the reason it cannot have the rest
    // is that the disk said no — a different failure from "there is no more",
    // and one the model cannot act on either way.
    Spilled { text: kept, total, path: write_in(root, session_id, call_id, text) }
}

/// A bounded text and where the rest of it went.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spilled {
    pub text: String,
    /// `None` when nothing was spilled, or when the write failed.
    pub path: Option<PathBuf>,
    /// Size of the whole output before it was bounded.
    total: usize,
}

impl Spilled {
    /// The note appended to the text so the model knows the rest exists.
    ///
    /// Written as a tool call the model can copy, rather than as a bare path it
    /// has to guess at: the model has no way to know this directory exists, and
    /// an unresolvable path is a thing it will try to `read` and fail on.
    #[must_use]
    pub fn note(&self) -> Option<String> {
        let path = self.path.as_ref()?;
        Some(format!(
            "\n\nThe full output ({total} bytes) was saved. Read it with:\n  read(path: \"{path}\")\n",
            total = self.total,
            path = path.display()
        ))
    }

    /// Total size of what was kept, or the size of what was sent.
    #[must_use]
    pub fn full_len(&self) -> usize {
        if self.path.is_some() { self.total } else { self.text.len() }
    }

    /// The metadata half: the same fact, in a place a user is already looking.
    #[must_use]
    pub fn metadata(&self) -> Option<serde_json::Value> {
        self.path.as_ref().map(|path| {
            serde_json::json!({
                "spilledTo": path.display().to_string(),
                "spilledBytes": self.total,
            })
        })
    }
}

/// Writes `text`, returning the path on success.
///
/// Refuses to overwrite. A retried call reuses its id, and silently replacing the
/// file would mean the model reads back something other than what the transcript
/// says it saved.
fn write_in(root: &Path, session_id: &str, call_id: &str, text: &str) -> Option<PathBuf> {
    let directory = root.join(sanitise(session_id));
    crate::util::fs::ensure(&directory).ok()?;

    let base = path_for_in(root, session_id, call_id);
    let mut chosen = base.clone();
    for attempt in 1..100 {
        if !chosen.exists() {
            break;
        }
        chosen = directory
            .join(format!("{stem}-{attempt}.txt", stem = base.file_stem()?.to_string_lossy()));
    }

    std::fs::write(&chosen, text).ok()?;
    sweep_throttled(root);
    Some(chosen)
}

/// Reduces a provider-supplied id to one safe path segment.
///
/// Anything outside `[A-Za-z0-9_-]` becomes `_`, and an id that reduces to
/// nothing becomes `x` — a path needs a segment, and an empty one would resolve
/// to the directory rather than to a file inside it.
fn sanitise(id: &str) -> String {
    let cleaned: String = id
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' { ch } else { '_' })
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() { "x".to_string() } else { trimmed.to_string() }
}

/// Deletes spilled files older than [`RETENTION`], and the session directories
/// they leave empty.
///
/// Bounded by time, not count. A count limit would delete the file a session
/// spilled an hour ago and is still reading, which is the one file worth
/// keeping; a time limit deletes files nobody has come back for, which are the
/// ones costing disk.
#[must_use]
pub fn sweep(root: &Path, now_ms: u64) -> usize {
    sweep_in(root, now_ms)
}

fn sweep_in(root: &Path, now_ms: u64) -> usize {
    let Ok(sessions) = std::fs::read_dir(root) else { return 0 };
    let mut removed = 0;
    for session in sessions.flatten() {
        let Ok(entries) = std::fs::read_dir(session.path()) else { continue };
        let mut empty = true;
        for entry in entries.flatten() {
            let Ok(metadata) = entry.metadata() else { continue };
            let age = now_ms.saturating_sub(modified_ms(&metadata));
            if age >= RETENTION.as_millis() as u64 {
                removed += usize::from(std::fs::remove_file(entry.path()).is_ok());
            } else {
                empty = false;
            }
        }
        if empty {
            let _ = std::fs::remove_dir(session.path());
        }
    }
    removed
}

/// Modification time in epoch milliseconds, or `0` when it cannot be read.
///
/// A file with an unreadable timestamp is treated as fresh rather than stale.
/// Deleting on a failed read would mean a filesystem that cannot answer a
/// metadata question also loses every spill on it.
fn modified_ms(metadata: &std::fs::Metadata) -> u64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|since| since.as_millis() as u64)
        .unwrap_or(0)
}

fn sweep_throttled(root: &Path) {
    let now = crate::time::now_ms() as i64;
    let last = LAST_SWEEP.load(Ordering::Relaxed);
    if last > 0 && now.saturating_sub(last) < SWEEP_INTERVAL_MS {
        return;
    }
    // Set before the walk, so concurrent spills skip it rather than all of them
    // doing it at once.
    LAST_SWEEP.store(now, Ordering::Relaxed);
    sweep_in(root, now as u64);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Output under the limit is sent whole, with no file and no note.
    ///
    /// The note is the thing to watch: a model told to read a file that was
    /// never written will go looking for it, and a hint about a file that does
    /// not exist is worse than no hint.
    #[test]
    fn output_under_the_limit_is_untouched() {
        let dir = tempfile::tempdir().unwrap();
        let spilled = bounded_in(dir.path(), "small", 1_000, "ses_1", "call_1");
        assert_eq!(spilled.text, "small");
        assert!(spilled.path.is_none());
        assert!(spilled.note().is_none());
        assert!(spilled.metadata().is_none());
        assert_eq!(spilled.full_len(), 5);
    }

    /// The whole case: output over the limit is bounded, kept, and pointed at.
    #[test]
    fn output_over_the_limit_is_kept_and_pointed_at() {
        let dir = tempfile::tempdir().unwrap();
        let body = "line of output\n".repeat(5_000);
        let spilled = bounded_in(dir.path(), &body, 1_000, "ses_1", "call_1");

        assert!(spilled.text.len() < 1_200, "the head was not bounded");
        assert!(spilled.text.contains("line of output"), "the head was lost");

        let path = spilled.path.as_ref().expect("the rest must go somewhere");
        let saved = std::fs::read_to_string(path).expect("the spilled file must be readable");
        assert_eq!(saved, body, "the file does not hold the whole output");
        assert!(saved.len() > 1_000, "and it is genuinely the bigger one");
        assert!(contains_in(dir.path(), path), "the file is outside the spill root");
    }

    /// The metadata is the same fact in a place a user is looking, and the two
    /// cannot disagree — a note pointing somewhere other than the transcript is
    /// worse than either alone.
    #[test]
    fn the_metadata_and_the_note_agree() {
        let dir = tempfile::tempdir().unwrap();
        let spilled = bounded_in(dir.path(), &"x".repeat(4_000), 1_000, "ses_1", "call_1");
        let metadata = spilled.metadata().expect("metadata");
        assert_eq!(metadata["spilledBytes"], serde_json::json!(4_000));
        let note = spilled.note().expect("note");
        assert!(note.contains("4000 bytes"), "{note}");
        assert!(
            note.contains(metadata["spilledTo"].as_str().unwrap_or_default()),
            "the note and the transcript disagree about the path: {note}"
        );
        assert!(note.contains("read(path:"), "the note must name the call: {note}");
    }

    /// A retried call reuses its id. Silently overwriting would mean the model
    /// reads back something other than what the transcript says it saved.
    #[test]
    fn a_retried_call_does_not_overwrite_what_it_saved_first() {
        let dir = tempfile::tempdir().unwrap();
        let first = bounded_in(dir.path(), &"a".repeat(4_000), 1_000, "ses_1", "call_1");
        let second = bounded_in(dir.path(), &"b".repeat(4_000), 1_000, "ses_1", "call_1");
        let first_path = first.path.expect("first");
        let second_path = second.path.expect("second");
        assert_ne!(first_path, second_path, "the retry clobbered the first");
        assert!(std::fs::read_to_string(&first_path).unwrap().starts_with('a'));
        assert!(std::fs::read_to_string(&second_path).unwrap().starts_with('b'));
    }

    /// Retention is by time, not count, and tested against a supplied `now` so
    /// the rule is verified rather than waited for a week to observe.
    #[test]
    fn the_sweep_removes_only_what_nobody_came_back_for() {
        let dir = tempfile::tempdir().unwrap();
        let spilled = bounded_in(dir.path(), &"x".repeat(4_000), 1_000, "ses_1", "call_1");
        let stale = spilled.path.expect("spilled");

        let week = crate::time::now_ms() + RETENTION.as_millis() as u64 + 60_000;
        assert_eq!(sweep_in(dir.path(), week), 1, "the stale file was kept");
        assert!(!stale.exists(), "{} survived the sweep", stale.display());

        let spilled = bounded_in(dir.path(), &"x".repeat(4_000), 1_000, "ses_1", "call_2");
        let fresh = spilled.path.expect("spilled");
        assert_eq!(sweep_in(dir.path(), crate::time::now_ms()), 0, "a fresh file was removed");
        assert!(fresh.exists(), "{} was removed while still readable", fresh.display());
    }

    /// Every spill lands under one root, whatever the ids say.
    ///
    /// The ids are provider-supplied. A `../../` in one that reached the
    /// filesystem would write outside the directory the read exemption is
    /// scoped to, which is the one thing that exemption must never allow.
    #[test]
    fn ids_cannot_escape_the_spill_directory() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        for (session, call) in [
            ("ses_1", "call_1"),
            ("../../../etc", "../../../etc/passwd"),
            ("a/b", "c/d"),
            ("", ""),
            ("..", ".."),
            ("ses 1", "call:1"),
        ] {
            let path = path_for_in(root, session, call);
            assert!(path.starts_with(root), "{session}/{call} escaped to {path:?}");
            // A file inside a real session directory: two segments, never one.
            assert_eq!(
                path.strip_prefix(root).ok().map(|rest| rest.components().count()),
                Some(2),
                "{session}/{call} produced {path:?}"
            );
        }
    }

    /// Containment is decided on a normalised path, not on the spelling.
    #[test]
    fn containment_survives_a_relative_path_back_out_and_back_in() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("tool-output");
        let real = path_for_in(&root, "ses_1", "call_1");
        assert!(contains_in(&root, &real), "{real:?}");
        let roundabout = root.join("ses_1").join("..").join("ses_1").join("call_1.txt");
        assert!(contains_in(&root, &roundabout), "{roundabout:?}");
        // The directory itself is not inside itself, or the whole root would be
        // readable as a file.
        assert!(!contains_in(&root, &root));
    }

    /// The exemption is the one directory, not the directory above it.
    ///
    /// A sibling named `tool-output.txt` is the trap: a prefix check rather than a
    /// containment check would call it a match.
    #[test]
    fn a_sibling_directory_is_not_inside_the_spill() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("tool-output");
        for sibling in [
            dir.path().join("state.db"),
            dir.path().join("sessions"),
            dir.path().join("tool-output.txt"),
            dir.path().join("tool-output-old"),
        ] {
            assert!(!contains_in(&root, &sibling), "{sibling:?} was called a match");
        }
    }

    #[test]
    fn sanitising_reduces_an_unusable_id_to_a_usable_segment() {
        assert_eq!(sanitise("ses_1"), "ses_1");
        assert_eq!(sanitise("a/b"), "a_b");
        assert_eq!(sanitise(""), "x");
        assert_eq!(sanitise("///"), "x");
    }

    /// The round trip, which is the thing that actually has to work.
    ///
    /// A file written where `read` cannot reach it is a file the model was told
    /// to go and look for and cannot find — worse than having said nothing. So
    /// this drives the real reader over a real spill and checks that what comes
    /// back is what went in.
    ///
    /// It lives here rather than in an integration test because the root is a
    /// parameter below and not overridable above: `PICOGENT_DATA` cannot be set
    /// to redirect it, because `set_var` is `unsafe` in edition 2024 and this
    /// project carries a CI gate forbidding any.
    #[tokio::test]
    async fn the_model_can_read_back_what_it_was_told_it_saved() {
        use crate::tool::{Tool, read::ReadTool};

        let dir = tempfile::tempdir().unwrap();
        let ctx = crate::tool::ToolContext {
            identity: std::sync::Arc::new(crate::identity::Identity::anonymous()),
            session_id: "ses_1".into(),
            message_id: "msg_1".into(),
            call_id: "call_1".into(),
            agent: crate::agent::Agent::fallback(),
            cwd: dir.path().to_path_buf(),
            workspace_root: dir.path().to_path_buf(),
            bus: crate::bus::Bus::new(4),
            permissions: None,
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
        };

        let body = "needle\n".repeat(20_000);
        let full = body.len();
        let spilled = bounded_in(dir.path(), &body, 30_000, &ctx.session_id, &ctx.call_id);
        let mut sent = spilled.text.clone();
        if let Some(note) = spilled.note() {
            sent.push_str(&note);
        }
        assert!(sent.len() < 31_000, "the bound was not applied: {}", sent.len());
        assert!(sent.contains("needle"), "the head was lost");

        let path = spilled.path.clone().expect("the rest must be kept somewhere");
        assert!(sent.contains(&path.display().to_string()), "the model was not told where");

        // And the call the note names actually works, through the real reader.
        //
        // `read` pages — 2000 lines a page — so "the round trip works" does not
        // mean one call returns the lot. It means the model can walk the whole
        // thing, which is the property that was missing before: output that used
        // to be dropped had no walk at all. So this follows the offsets rather
        // than asserting a single call, because a single call succeeding is also
        // what a truncated-and-discarded file looks like.
        let mut collected = String::new();
        let mut offset: Option<usize> = None;
        for _ in 0..64 {
            let path_text = path.display().to_string();
            let mut input = serde_json::json!({ "path": path_text });
            if let Some(offset) = offset {
                input["offset"] = serde_json::json!(offset);
            }
            let page = ReadTool
                .execute(&ctx, input)
                .await
                .expect("the model must be able to read back what it was told about");
            assert!(page.text.contains("needle"), "a page came back with none of it");
            collected.push_str(&page.text);
            // The marker names the next line, which is what makes the walk
            // possible without the model having to guess an offset.
            let Some(next) = next_offset(&page.text) else {
                break;
            };
            offset = Some(next);
        }
        assert!(collected.len() >= full, "paging reached {} of {full} bytes", collected.len());
        assert!(collected.contains("needle\n"), "the file came back mangled rather than short");
    }

    /// The offset `read` says to continue from, or `None` when the page was the
    /// last one.
    ///
    /// Parsed out of the reader's own marker rather than recomputed here: a test
    /// that recomputes it would pass against a reader whose marker had moved on
    /// without the paging following, which is the bug worth catching.
    fn next_offset(page: &str) -> Option<usize> {
        let marker = page.rfind("use offset=")?;
        let rest = &page[marker + "use offset=".len()..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        digits.parse().ok()
    }

    /// The exemption is what makes that call possible, and it is scoped to the
    /// read action. A `write` naming the same directory has to fail the boundary
    /// like anything else, or "the model may read what it was given" quietly
    /// becomes "the model may write wherever it is pointed".
    #[test]
    fn the_exemption_does_not_extend_to_writing() {
        use crate::tool::Tool;
        assert_eq!(crate::tool::read::ReadTool.permission_action(), "read");
        assert_ne!(
            crate::tool::write::WriteTool::new(Default::default()).permission_action(),
            "read",
            "if writes claimed the read action, `is_readable_spill` would exempt them too"
        );
    }
}
