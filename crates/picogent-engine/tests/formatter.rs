//! The formatter that runs after the agent changes a file.
//!
//! This is the difference between an agent that writes code the project's own
//! checks accept and one that does not. An `edit` is a model reproducing text it
//! read a turn or two ago, so its indentation is a guess; a project with opinions
//! rewrites it. Without a formatter, the model's next `read` disagrees with its
//! own `edit` and it spends a turn finding out why.
//!
//! The unit tests in the module cover resolution — which formatter claims which
//! file. These cover the part that can only be checked by running the tool:
//!
//!   * that `after` in the metadata is what is on disk, not what was written,
//!   * that a formatter is only reported when it changed something,
//!   * that a formatter which cannot run does not fail the write that preceded
//!     it, since the write did its job either way.
//!
//! The last one is the design decision worth stating. Reporting a failed
//! formatter as a failed edit would teach the model to retry a write that
//! succeeded, which is worse than a file that needs formatting.

use picogent_engine::tool::edit::EditTool;
use picogent_engine::tool::formatter::{self, Config, Entry};
use picogent_engine::tool::write::WriteTool;
use picogent_engine::tool::{Tool, ToolContext};
use serde_json::json;
use std::path::Path;
use std::path::PathBuf;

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

/// A formatter that uppercases the file, in whichever shell this is running.
///
/// Not rustfmt: this is a test, and rustfmt's availability is a property of the
/// machine rather than of the code. The module's built-in table is tested
/// separately for what it claims; this is a formatter that definitely exists.
fn upcaser(path: &Path) -> Entry {
    Entry {
        command: Some(if cfg!(windows) {
            vec![
                "powershell".into(),
                "-NoLogo".into(),
                "-NoProfile".into(),
                "-Command".into(),
                // Parenthesised for the same reason as in the module's own
                // tests: `-replace` in an argument position reads as a
                // parameter name.
                "[IO.File]::WriteAllText($env:PICOGENT_TEST_FILE, \
                 ([IO.File]::ReadAllText($env:PICOGENT_TEST_FILE)).ToUpper())"
                    .into(),
            ]
        } else {
            vec![
                "sh".into(),
                "-c".into(),
                "tr 'a-z' 'A-Z' < \"$PICOGENT_TEST_FILE\" > \"$PICOGENT_TEST_FILE.out\" \
                 && mv \"$PICOGENT_TEST_FILE.out\" \"$PICOGENT_TEST_FILE\""
                    .into(),
            ]
        }),
        environment: [("PICOGENT_TEST_FILE".to_string(), path.display().to_string())]
            .into_iter()
            .collect(),
        ..Default::default()
    }
}

/// `formatter = true` with every entry the table knows about pointed at
/// `upcaser`, keyed by extension so the test does not depend on which built-in
/// claims which file.
fn claiming(path: &Path) -> Config {
    let mut entries = std::collections::BTreeMap::new();
    entries.insert("gofmt".to_string(), upcaser(path));
    Config::Named(entries)
}

/// The extension a given extension-only entry should claim.
///
/// `go` is used throughout: it is claimed by a built-in with no marker, so the
/// test never has to plant a configuration file to get a formatter involved.
fn gofile(dir: &Path) -> PathBuf {
    dir.join("main.go")
}

#[tokio::test]
async fn a_write_is_reformatted_on_disk_and_the_metadata_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let file = gofile(dir.path());
    let context = ctx(dir.path());

    let output = WriteTool::new(claiming(&file))
        .execute(&context, json!({"path": "main.go", "content": "package main"}))
        .await
        .unwrap();

    assert_eq!(std::fs::read_to_string(&file).unwrap(), "PACKAGE MAIN");
    assert_eq!(
        output.metadata["after"], "PACKAGE MAIN",
        "metadata says what was written, so the model's next read of the file \
         is a surprise it has to spend a turn explaining"
    );
    assert_eq!(
        output.metadata["formatted"], "gofmt",
        "the formatter is named so a project can tell which tool rewrote its file"
    );
    assert!(
        output.text.contains("Reformatted by"),
        "the text must say the file on disk is not what was written: {}",
        output.text
    );
}

#[tokio::test]
async fn a_write_with_no_formatter_leaves_the_file_exactly_as_written() {
    let dir = tempfile::tempdir().unwrap();
    let file = gofile(dir.path());
    let output = WriteTool::new(Config::Disabled)
        .execute(&ctx(dir.path()), json!({"path": "main.go", "content": "package main"}))
        .await
        .unwrap();

    assert_eq!(std::fs::read_to_string(&file).unwrap(), "package main");
    assert_eq!(output.metadata["after"], "package main");
    assert_eq!(output.metadata["formatted"], json!(null));
    assert!(!output.text.contains("Reformatted"), "silence is the default: {}", output.text);
}

/// An already-formatted file is the common case, and reporting it every time
/// would make "Reformatted" unreadable — every write in the project would claim
/// to have been reformatted and none of them would.
#[tokio::test]
async fn a_write_the_formatter_agrees_with_is_not_reported_as_reformatted() {
    let dir = tempfile::tempdir().unwrap();
    let file = gofile(dir.path());

    let output = WriteTool::new(claiming(&file))
        .execute(&ctx(dir.path()), json!({"path": "main.go", "content": "package main"}))
        .await
        .unwrap();

    // `package main` and `PACKAGE MAIN` differ, so this is the *other* case: run
    // it twice and the second write is already what the formatter would produce.
    let second = WriteTool::new(claiming(&file))
        .execute(&ctx(dir.path()), json!({"path": "main.go", "content": "PACKAGE MAIN"}))
        .await
        .unwrap();

    assert_eq!(output.metadata["formatted"], "gofmt");
    assert_eq!(
        second.metadata["formatted"],
        json!(null),
        "the second write was already conformant"
    );
    assert!(!second.text.contains("Reformatted"), "{}", second.text);
}

/// The write succeeded, so the formatter failing must not change that.
///
/// This is the assertion that keeps the feature from becoming a liability: a
/// project with a formatter this machine cannot run is the normal case for
/// everyone but the formatter's author, and it must not start failing writes.
#[tokio::test]
async fn a_formatter_that_cannot_start_does_not_fail_the_write() {
    let dir = tempfile::tempdir().unwrap();
    let config = Config::Named(
        [(
            "gofmt".to_string(),
            Entry {
                command: Some(vec!["definitely-not-a-real-formatter-xyz".into(), "$FILE".into()]),
                ..Default::default()
            },
        )]
        .into_iter()
        .collect(),
    );

    let output = WriteTool::new(config)
        .execute(&ctx(dir.path()), json!({"path": "main.go", "content": "package main"}))
        .await
        .expect("the write landed, so the turn continues");

    assert_eq!(std::fs::read_to_string(gofile(dir.path())).unwrap(), "package main");
    assert_eq!(output.metadata["formatted"], json!(null));
    assert!(!output.text.contains("Reformatted"));
}

/// `edit` runs the formatter too, over the whole file rather than the region it
/// changed.
#[tokio::test]
async fn an_edit_is_reformatted_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let file = gofile(dir.path());
    std::fs::write(&file, "package main\n\nfunc old() {}\n").unwrap();

    let output = EditTool::new(claiming(&file))
        .execute(
            &ctx(dir.path()),
            json!({"path": "main.go", "oldString": "func old() {}", "newString": "func next() {}"}),
        )
        .await
        .unwrap();

    assert_eq!(std::fs::read_to_string(&file).unwrap(), "PACKAGE MAIN\n\nFUNC NEXT() {}\n");
    assert_eq!(output.metadata["after"], "PACKAGE MAIN\n\nFUNC NEXT() {}\n");
    assert!(output.text.contains("Reformatted by"), "{}", output.text);
}

/// An edit into a project whose formatter cannot run is still an edit.
#[tokio::test]
async fn an_edit_whose_formatter_cannot_start_still_lands() {
    let dir = tempfile::tempdir().unwrap();
    let file = gofile(dir.path());
    std::fs::write(&file, "package main\n").unwrap();

    let config = Config::Named(
        [(
            "gofmt".to_string(),
            Entry {
                command: Some(vec!["definitely-not-a-real-formatter-xyz".into(), "$FILE".into()]),
                ..Default::default()
            },
        )]
        .into_iter()
        .collect(),
    );

    EditTool::new(config)
        .execute(
            &ctx(dir.path()),
            json!({"path": "main.go", "oldString": "package main", "newString": "package other"}),
        )
        .await
        .expect("the edit landed");

    assert_eq!(std::fs::read_to_string(&file).unwrap(), "package other\n");
}

/// The formatter runs from the workspace root, not from wherever the file
/// happens to be, because that is where every toolchain puts its config.
#[tokio::test]
async fn the_formatter_runs_from_the_workspace_root() {
    let dir = tempfile::tempdir().unwrap();
    let nested = dir.path().join("src/inner");
    std::fs::create_dir_all(&nested).unwrap();
    let file = nested.join("main.go");
    std::fs::write(dir.path().join("marker-in-root"), "").unwrap();

    let mut entry = upcaser(&file);
    // The formatter reports where it ran. A formatter that resolved relative to
    // the file's own directory would find nothing.
    entry.command = Some(if cfg!(windows) {
        vec![
            "powershell".into(),
            "-NoLogo".into(),
            "-NoProfile".into(),
            "-Command".into(),
            "if (Test-Path marker-in-root) { \
             [IO.File]::WriteAllText($env:PICOGENT_TEST_FILE, 'FROM ROOT') }"
                .into(),
        ]
    } else {
        vec![
            "sh".into(),
            "-c".into(),
            "if [ -f marker-in-root ]; then printf 'FROM ROOT' > \"$PICOGENT_TEST_FILE\"; fi"
                .into(),
        ]
    });

    let config = Config::Named([("gofmt".to_string(), entry)].into_iter().collect());
    WriteTool::new(config)
        .execute(&ctx(dir.path()), json!({"path": "src/inner/main.go", "content": "package inner"}))
        .await
        .unwrap();

    assert_eq!(std::fs::read_to_string(&file).unwrap(), "FROM ROOT");
}

/// `formatter = false`, or no key at all, formats nothing — including when the
/// project has a formatter installed and the file is one it claims.
#[tokio::test]
async fn formatting_is_off_unless_it_was_asked_for() {
    let dir = tempfile::tempdir().unwrap();
    // A configured `rustfmt.toml`, so the only thing stopping the built-in is
    // that nobody turned formatting on.
    std::fs::write(dir.path().join("rustfmt.toml"), "").unwrap();

    WriteTool::new(Config::Disabled)
        .execute(&ctx(dir.path()), json!({"path": "main.rs", "content": "fn other(){}"}))
        .await
        .unwrap();

    assert_eq!(std::fs::read_to_string(dir.path().join("main.rs")).unwrap(), "fn other(){}");
}

/// The default `Config` has to be the off state, or a `Config::default()` built
/// somewhere without the user's settings starts rewriting files.
#[test]
fn the_default_configuration_formats_nothing() {
    assert!(formatter::for_path(&Config::default(), Path::new("main.go")).is_none());
    assert!(formatter::for_path(&Config::default(), Path::new("main.rs")).is_none());
}
