//! `patch` end to end: what it writes, what it refuses to write, and what it
//! tells the permission layer before it does either.
//!
//! The unit tests in `util::patch` cover the format and the matcher. These cover
//! the things that are only true of the *tool*:
//!
//!   * all-or-nothing, which is a property of the order of operations and not of
//!     any function in particular,
//!   * that the permission layer and the workspace boundary learn the file names
//!     from the patch text rather than from a field, because there is no field,
//!   * that `patch` is gated as `edit`, so one rule covers all three ways of
//!     changing a file.
//!
//! All-or-nothing is the one that matters most. A patch that half-applies leaves
//! the model reasoning about a repository state it cannot see, and the tool
//! result that tells it so is a single word.

use picogent_engine::tool::patch::PatchTool;
use picogent_engine::tool::{Tool, ToolContext};
use serde_json::json;
use std::path::Path;

fn ctx(cwd: &Path) -> ToolContext {
    ToolContext {
        identity: std::sync::Arc::new(picogent_engine::identity::Identity::anonymous()),
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        session_id: "ses_1".to_string(),
        message_id: "msg_1".to_string(),
        call_id: "call_1".to_string(),
        agent: picogent_engine::agent::builtins(&picogent_engine::identity::Identity::anonymous())
            .into_iter()
            .next()
            .unwrap(),
        cwd: cwd.to_path_buf(),
        workspace_root: cwd.to_path_buf(),
        bus: picogent_engine::bus::Bus::new(8),
        permissions: None,
    }
}

fn tool() -> PatchTool {
    PatchTool::new(Default::default())
}

fn envelope(body: &str) -> String {
    json!({"patchText": format!("*** Begin Patch\n{body}\n*** End Patch")}).to_string()
}

/// A formatter that uppercases the file it is given.
///
/// One entry, one command, so the file has to arrive through `$FILE` — which is
/// how every built-in finds it, and the reason two files in one patch can be
/// formatted by one configured formatter at all.
///
/// The substituted path is single-quoted in both shells. A temp directory cannot
/// contain a single quote, and this is the same exposure every shipped built-in
/// has; it is a property of substituting a path into a command line, not of this
/// fixture.
fn upcaser() -> picogent_engine::tool::formatter::Entry {
    picogent_engine::tool::formatter::Entry {
        command: Some(if cfg!(windows) {
            vec![
                "powershell".into(),
                "-NoLogo".into(),
                "-NoProfile".into(),
                "-Command".into(),
                "[IO.File]::WriteAllText('$FILE', \
                 ([IO.File]::ReadAllText('$FILE')).ToUpper())"
                    .into(),
            ]
        } else {
            vec![
                "sh".into(),
                "-c".into(),
                "tr 'a-z' 'A-Z' < '$FILE' > '$FILE.out' && mv '$FILE.out' '$FILE'".into(),
            ]
        }),
        ..Default::default()
    }
}

#[tokio::test]
async fn adds_updates_and_deletes_in_one_call() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("keep.txt"), "keep\n").unwrap();
    std::fs::write(dir.path().join("gone.txt"), "gone\n").unwrap();

    let output = tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope(
                "*** Add File: fresh.txt\n+brand new\n\
                 *** Update File: keep.txt\n-keep\n+KEEP\n\
                 *** Delete File: gone.txt",
            ))
            .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(std::fs::read_to_string(dir.path().join("fresh.txt")).unwrap(), "brand new\n");
    assert_eq!(std::fs::read_to_string(dir.path().join("keep.txt")).unwrap(), "KEEP\n");
    assert!(!dir.path().join("gone.txt").exists(), "the delete did not happen");
    assert_eq!(output.metadata["count"], 3);
    assert_eq!(output.metadata["files"].as_array().unwrap().len(), 3);
}

/// The letters are the reference's, because a model that has read one patch
/// result can read the other without being told the convention.
#[tokio::test]
async fn reports_one_letter_per_file() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("gone.txt"), "gone\n").unwrap();
    std::fs::write(dir.path().join("keep.txt"), "keep\n").unwrap();

    let output = tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope(
                "*** Add File: fresh.txt\n+new\n*** Update File: keep.txt\n-keep\n+KEEP\n*** Delete File: gone.txt",
            ))
            .unwrap(),
        )
        .await
        .unwrap();

    let text = &output.text;
    assert!(text.starts_with("Success. Updated the following files:"), "{text}");
    assert!(text.contains("\nA fresh.txt"), "{text}");
    assert!(text.contains("\nM keep.txt"), "{text}");
    assert!(text.contains("\nD gone.txt"), "{text}");
}

/// A single-file patch fills the transcript's diff view; a multi-file one must
/// not, because there is no single diff and showing one would be a lie about
/// what changed.
#[tokio::test]
async fn a_single_file_patch_records_a_diff_and_a_multi_file_one_does_not() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("one.txt"), "before\n").unwrap();

    let single = tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope("*** Update File: one.txt\n-before\n+after")).unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(single.metadata["path"], "one.txt");
    assert_eq!(single.metadata["before"], "before\n");
    assert_eq!(single.metadata["after"], "after\n");

    std::fs::write(dir.path().join("two.txt"), "x\n").unwrap();
    let multi = tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope(
                "*** Update File: one.txt\n-after\n+again\n*** Update File: two.txt\n-x\n+y",
            ))
            .unwrap(),
        )
        .await
        .unwrap();
    assert!(
        multi.metadata.get("before").is_none(),
        "a four-line diff shown for a two-file patch is a diff of the wrong file"
    );
    assert_eq!(multi.metadata["files"].as_array().unwrap().len(), 2);
}

/// The property the whole ordering exists for: a patch whose *second* file has a
/// bad context must leave the first file untouched.
#[tokio::test]
async fn a_patch_that_fails_partway_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("first.txt"), "original\n").unwrap();
    std::fs::write(dir.path().join("second.txt"), "original\n").unwrap();

    let err = tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope(
                "*** Update File: first.txt\n-original\n+CHANGED\n\
                 *** Update File: second.txt\n-this is not in the file\n+CHANGED",
            ))
            .unwrap(),
        )
        .await
        .expect_err("the second hunk has no context to match");

    assert!(err.to_string().contains("second.txt"), "{err}");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("first.txt")).unwrap(),
        "original\n",
        "the first file was written even though the patch failed"
    );
    assert_eq!(std::fs::read_to_string(dir.path().join("second.txt")).unwrap(), "original\n");
}

/// Same thing, for a patch whose first hunk *deletes* a file. A delete that
/// cannot be undone by re-reading is the worst possible half-application.
#[tokio::test]
async fn a_patch_that_fails_after_a_delete_does_not_delete() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("doomed.txt"), "doomed\n").unwrap();
    std::fs::write(dir.path().join("other.txt"), "other\n").unwrap();

    tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope(
                "*** Delete File: doomed.txt\n*** Update File: other.txt\n-absent\n+CHANGED",
            ))
            .unwrap(),
        )
        .await
        .expect_err("the update has no context to match");

    assert!(dir.path().join("doomed.txt").exists(), "the delete was not rolled back");
}

/// Two hunks against one file: the second must see the first's result, or a
/// model that writes "add a helper, then call it" gets a patch that only works
/// if the hunks happen to run in file order.
#[tokio::test]
async fn two_hunks_against_one_file_compose() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("f.txt"), "head\n").unwrap();

    tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope(
                "*** Update File: f.txt\n-head\n+head\n+helper\n*** Update File: f.txt\n-helper\n+HELPER",
            ))
            .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(std::fs::read_to_string(dir.path().join("f.txt")).unwrap(), "head\nHELPER\n");
}

#[tokio::test]
async fn a_move_writes_the_destination_and_removes_the_source() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("old.txt"), "body\n").unwrap();

    tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope(
                "*** Update File: old.txt\n*** Move to: new.txt\n-body\n+NEW BODY",
            ))
            .unwrap(),
        )
        .await
        .unwrap();

    assert!(!dir.path().join("old.txt").exists(), "the source survived the move");
    assert_eq!(std::fs::read_to_string(dir.path().join("new.txt")).unwrap(), "NEW BODY\n");
}

/// A new file's parent directory may not exist. Creating it is not optional: an
/// `Add File` that reports success and writes nothing is the worst outcome.
#[tokio::test]
async fn an_add_creates_missing_directories() {
    let dir = tempfile::tempdir().unwrap();
    tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope("*** Add File: deep/nested/new.txt\n+content")).unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("deep/nested/new.txt")).unwrap(),
        "content\n"
    );
}

#[tokio::test]
async fn a_delete_of_a_missing_file_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let err = tool()
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope("*** Delete File: absent.txt")).unwrap(),
        )
        .await
        .expect_err("there is nothing to delete");
    assert!(err.to_string().contains("Failed to delete"), "{err}");
}

#[tokio::test]
async fn an_empty_patch_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let err = tool()
        .execute(&ctx(dir.path()), json!({"patchText": "*** Begin Patch\n*** End Patch"}))
        .await
        .expect_err("a patch naming no files does nothing");
    assert!(err.to_string().contains("empty patch"), "{err}");
}

/// The formatter runs on every file the patch wrote, not just the first, and
/// the model is told which. A patch that reformatted two files and reported one
/// leaves the model believing the other is as it wrote it.
#[tokio::test]
async fn the_formatter_runs_on_every_written_file() {
    let dir = tempfile::tempdir().unwrap();

    let config = {
        let mut entries = std::collections::BTreeMap::new();
        // `.go` because that is what `gofmt` claims. A `.txt` file matches no
        // built-in, and an entry with no `extensions` override inherits its
        // built-in's — which is the behaviour being relied on here, so the
        // fixture has to respect it.
        entries.insert("gofmt".to_string(), upcaser());
        picogent_engine::tool::formatter::Config::Named(entries)
    };

    let output = PatchTool::new(config)
        .execute(
            &ctx(dir.path()),
            serde_json::from_str(&envelope(
                "*** Add File: one.go\n+lower one\n*** Add File: two.go\n+lower two",
            ))
            .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(std::fs::read_to_string(dir.path().join("one.go")).unwrap(), "LOWER ONE\n");
    assert_eq!(std::fs::read_to_string(dir.path().join("two.go")).unwrap(), "LOWER TWO\n");
    let reported = output.text.matches("Reformatted by").count();
    assert_eq!(reported, 1, "one note naming both: {}", output.text);
    assert!(output.text.contains("gofmt"), "{}", output.text);
}

#[tokio::test]
async fn a_malformed_patch_names_the_line() {
    let dir = tempfile::tempdir().unwrap();
    let err = tool()
        .execute(
            &ctx(dir.path()),
            json!({"patchText": "*** Begin Patch\n*** Rewrite File: x\n*** End Patch"}),
        )
        .await
        .expect_err("there is no such header");
    assert!(err.to_string().contains("line 2"), "{err}");
}

// what the permission layer sees

/// The permission layer has to know which files a patch touches before the patch
/// is allowed to touch them, and there is no field it could read: the names are
/// inside the patch text. So this is the test that a tool whose payload *is* the
/// request can still be authorised.
#[test]
fn permission_resources_cover_every_file_the_patch_names() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("b.txt"), "b\n").unwrap();
    std::fs::write(dir.path().join("a.txt"), "a\n").unwrap();
    let context = ctx(dir.path());

    let mut resources = tool().permission_resources(
        &context,
        &serde_json::from_str(&envelope("*** Update File: a.txt\n-a\n+A\n*** Delete File: b.txt"))
            .unwrap(),
    );
    resources.sort();
    assert_eq!(resources, vec!["a.txt".to_string(), "b.txt".to_string()]);
}

/// Both ends of a move. A rule scoped to `src/**` that names only the source
/// would let the patch write into `build/**` without ever matching.
#[test]
fn a_move_is_authorised_at_both_ends() {
    let dir = tempfile::tempdir().unwrap();
    let context = ctx(dir.path());
    let mut resources = tool().permission_resources(
        &context,
        &serde_json::from_str(&envelope("*** Update File: a.txt\n*** Move to: b.txt\n-a\n+A"))
            .unwrap(),
    );
    resources.sort();
    assert_eq!(resources, vec!["a.txt".to_string(), "b.txt".to_string()]);
}

/// `patch` is gated as `edit`, so one rule covers all three ways of changing a
/// file. A user who allowed `edit` and then found `edit` unavailable and `patch`
/// available would conclude the rule did not apply.
#[test]
fn patch_is_gated_as_edit() {
    assert_eq!(tool().permission_action(), "edit");
    assert_eq!(
        picogent_engine::tool::edit::EditTool::new(Default::default()).permission_action(),
        "edit"
    );
}

/// Every path, not the first. A patch that names one file inside the workspace
/// and one outside it is the exact case a single-path check would wave through.
#[test]
fn the_boundary_check_sees_every_path_not_just_the_first() {
    let dir = tempfile::tempdir().unwrap();
    let context = ctx(dir.path());
    let paths = tool().boundary_paths(
        &context,
        &serde_json::from_str(&envelope(
            "*** Update File: inside.txt\n-a\n+A\n*** Add File: elsewhere.txt\n+x",
        ))
        .unwrap(),
    );
    assert_eq!(paths.len(), 2, "only the first path was checked: {paths:?}");
    assert!(paths.iter().all(|path| path.is_absolute()));
}

/// A patch that does not parse contributes no paths. That is the *unsafe*
/// direction, and it is unreachable only because `execute` fails on the same
/// parse before touching the filesystem — so this test asserts the thing that
/// makes it unreachable, rather than asserting the harmless half.
#[tokio::test]
async fn an_unparseable_patch_writes_nothing_however_few_paths_it_declared() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("victim.txt"), "intact\n").unwrap();
    let context = ctx(dir.path());

    assert!(
        tool().boundary_paths(&context, &json!({"patchText": "not a patch at all"})).is_empty(),
        "this test's premise: a patch that does not parse declares no paths"
    );

    tool()
        .execute(&context, json!({"patchText": "not a patch at all"}))
        .await
        .expect_err("and is rejected before any filesystem access");

    assert_eq!(std::fs::read_to_string(dir.path().join("victim.txt")).unwrap(), "intact\n");
}

/// The registry has to actually ship it, or every guarantee above is about a
/// tool no model can reach.
#[test]
fn the_registry_ships_patch() {
    let names = picogent_engine::registry::ToolRegistry::builtin().scope().names();
    assert!(names.contains(&"patch"), "registered: {names:?}");
}
