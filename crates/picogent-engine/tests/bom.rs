//! The UTF-8 BOM, across every tool that touches a file.
//!
//! Written from a probe rather than from the source. The probe ran the real
//! tools against a file whose first three bytes are `EF BB BF` and found three
//! different failure modes in three different tools, which is worse than one
//! consistent one because nothing about the behaviour was predictable:
//!
//! - `patch` **failed outright** on any chunk touching line 1. Its matcher is
//!   line-anchored and U+FEFF is not whitespace in Rust, so line 1 was
//!   `"\u{feff}use strict"` and the model's was `"use strict"` — no tier of a
//!   four-tier matcher can call those the same line. The error said "Failed to
//!   expected lines", naming neither the marker nor line 1.
//! - `write` **dropped it silently.** Read a BOM'd file, write new content, and
//!   the marker was gone. Nothing failed, nothing was reported.
//! - `edit` got away with it **by accident**: the marker is a prefix, so a needle
//!   starting at line 1's content still matches as a substring — three bytes in,
//!   mid-line.
//!
//! And `read` showed the marker to the model as an invisible character after the
//! line number. Terminals render U+FEFF as zero-width, so the model read
//! `1: use strict` while the bytes said something else, and whether it
//! reproduced the marker on the way back was a coin flip. That is the failure
//! mode with the worst properties: intermittent, and invisible to both
//! participants.
//!
//! The rule now is that the marker never reaches the model and never reaches a
//! matcher, and comes back on write because the file had it — not because
//! anything in the turn asked for it.

use picogent_engine::tool::edit::EditTool;
use picogent_engine::tool::patch::PatchTool;
use picogent_engine::tool::read::ReadTool;
use picogent_engine::tool::write::WriteTool;
use picogent_engine::tool::{Tool, ToolContext};
use serde_json::json;
use std::path::{Path, PathBuf};

const BOM: &str = "\u{feff}";

fn ctx(cwd: &Path) -> ToolContext {
    ToolContext {
        identity: std::sync::Arc::new(picogent_engine::identity::Identity::anonymous()),
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        session_id: "ses_1".into(),
        message_id: "msg_1".into(),
        call_id: "call_1".into(),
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

/// Writes a file with a real UTF-8 BOM, by bytes rather than by string, so the
/// fixture cannot accidentally agree with a bug that treats the marker as text.
fn marked(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(body.as_bytes());
    std::fs::write(&path, bytes).unwrap();
    path
}

fn plain(dir: &Path, name: &str, body: &str) -> PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, body).unwrap();
    path
}

fn bytes_of(path: &Path) -> Vec<u8> {
    std::fs::read(path).unwrap()
}

fn assert_marked(path: &Path, what: &str) {
    let bytes = bytes_of(path);
    assert!(
        bytes.starts_with(&[0xEF, 0xBB, 0xBF]),
        "{what}: the marker is gone — first bytes are {:02X?}",
        &bytes[..bytes.len().min(6)]
    );
}

fn assert_unmarked(path: &Path, what: &str) {
    let bytes = bytes_of(path);
    assert!(
        !bytes.starts_with(&[0xEF, 0xBB, 0xBF]),
        "{what}: a marker appeared that nobody asked for — first bytes are {:02X?}",
        &bytes[..bytes.len().min(6)]
    );
}

// what the model sees

/// The single change that makes the other three consistent: the model is never
/// shown the marker, so it can neither copy it nor be confused by it, and there
/// is nothing for it to get wrong.
#[tokio::test]
async fn read_never_shows_the_marker() {
    let dir = tempfile::tempdir().unwrap();
    marked(dir.path(), "a.txt", "use strict\nconst x = 1;\n");

    let output = ReadTool.execute(&ctx(dir.path()), json!({"path": "a.txt"})).await.unwrap();

    assert!(
        !output.text.contains(BOM),
        "the model was shown an invisible character after the line number: {:?}",
        output.text
    );
    assert!(output.text.contains("use strict"), "{}", output.text);
    assert!(output.text.starts_with("1: use strict"), "{}", output.text);
}

// edit

/// Was an accident before: the needle matched as a substring three bytes in.
/// Now it matches at offset zero of the text, and the marker survives the write.
#[tokio::test]
async fn edit_on_line_one_of_a_marked_file_works_and_keeps_the_marker() {
    let dir = tempfile::tempdir().unwrap();
    let path = marked(dir.path(), "a.txt", "use strict\nconst x = 1;\n");

    EditTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"path": "a.txt", "oldString": "use strict\nconst x = 1;", "newString": "use strict\nconst x = 2;"}),
        )
        .await
        .expect("a two-line needle starting at line 1 must match a marked file");

    assert_marked(&path, "edit");
    let text = String::from_utf8(bytes_of(&path)).unwrap();
    assert_eq!(text, "\u{feff}use strict\nconst x = 2;\n");
}

/// The real Windows case: marked *and* CRLF. The two were fixed in separate
/// commits and this is where they meet — the marker is three bytes before a
/// `\r\n` and the offset remapping counts `\r`s.
#[tokio::test]
async fn a_marked_crlf_file_survives_an_edit_with_both_intact() {
    let dir = tempfile::tempdir().unwrap();
    let path = marked(dir.path(), "a.txt", "one\r\ntwo\r\nthree\r\n");

    EditTool::new(Default::default())
        .execute(&ctx(dir.path()), json!({"path": "a.txt", "oldString": "two", "newString": "TWO"}))
        .await
        .unwrap();

    assert_eq!(
        bytes_of(&path),
        b"\xef\xbb\xbfone\r\nTWO\r\nthree\r\n".to_vec(),
        "the marker and every line ending must survive"
    );
}

/// A model that reads a file through `read` never sees the marker, so it cannot
/// ask to keep it. It must not be able to lose it either.
#[tokio::test]
async fn a_model_omitting_the_marker_cannot_strip_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = marked(dir.path(), "a.txt", "keep me\n");

    EditTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"path": "a.txt", "oldString": "keep me", "newString": "kept"}),
        )
        .await
        .unwrap();

    assert_marked(&path, "edit stripped the marker");
    // The trailing newline was outside the needle and stays, as it would in any
    // other edit.
    assert_eq!(String::from_utf8(bytes_of(&path)).unwrap(), "\u{feff}kept\n");
}

/// A file the model creates *with* a marker keeps it. Otherwise there is no way
/// to make one, and a project that expects them has no way to say so.
#[tokio::test]
async fn a_marker_the_model_supplies_is_honoured_on_a_file_that_had_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = plain(dir.path(), "a.txt", "before\n");

    EditTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"path": "a.txt", "oldString": "before", "newString": "\u{feff}after"}),
        )
        .await
        .unwrap();

    assert_marked(&path, "the model's own marker was discarded");
}

// write

/// The silent data loss. Nothing reported this; the marker simply was not in the
/// file afterwards, and the next `read` of it looked normal.
#[tokio::test]
async fn rewriting_a_marked_file_keeps_the_marker() {
    let dir = tempfile::tempdir().unwrap();
    let path = marked(dir.path(), "a.txt", "old content\n");

    WriteTool::new(Default::default())
        .execute(&ctx(dir.path()), json!({"path": "a.txt", "content": "new content\n"}))
        .await
        .unwrap();

    assert_marked(&path, "write dropped the marker");
    assert_eq!(String::from_utf8(bytes_of(&path)).unwrap(), "\u{feff}new content\n");
}

#[tokio::test]
async fn creating_a_file_with_a_model_supplied_marker_keeps_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fresh.txt");

    WriteTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"path": "fresh.txt", "content": "\u{feff}marked from birth\n"}),
        )
        .await
        .unwrap();

    assert_marked(&path, "a brand new file lost the marker it was created with");
}

/// A file with no marker must not acquire one. The rule is "the file's marker
/// wins", and that has to mean *no marker* as much as *a marker* — otherwise
/// every rewritten file grows three bytes nobody asked for.
#[tokio::test]
async fn rewriting_an_unmarked_file_does_not_add_a_marker() {
    let dir = tempfile::tempdir().unwrap();
    let path = plain(dir.path(), "a.txt", "old\n");

    WriteTool::new(Default::default())
        .execute(&ctx(dir.path()), json!({"path": "a.txt", "content": "new\n"}))
        .await
        .unwrap();

    assert_unmarked(&path, "write invented a marker");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "new\n");
}

// patch

/// The outright failure. Four tiers of tolerance and none of them can call
/// `"\u{feff}use strict"` and `"use strict"` the same line, because the marker is
/// not whitespace — so every chunk touching line 1 of a marked file was
/// unmatchable, and the error named neither the marker nor the line.
#[tokio::test]
async fn a_chunk_on_line_one_of_a_marked_file_applies() {
    let dir = tempfile::tempdir().unwrap();
    let path = marked(dir.path(), "a.txt", "use strict\nconst x = 1;\n");

    PatchTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"patchText": "*** Begin Patch\n*** Update File: a.txt\n-use strict\n+USE STRICT\n*** End Patch"}),
        )
        .await
        .expect("a chunk on line 1 of a marked file must apply");

    assert_marked(&path, "patch");
    assert_eq!(String::from_utf8(bytes_of(&path)).unwrap(), "\u{feff}USE STRICT\nconst x = 1;\n");
}

/// The `@@` context seek is a whole-line comparison too, so this failed for the
/// same reason and would have sent the model off to check its context string.
///
/// The context is a whole *line*, not a fragment of one, and the body is matched
/// strictly after it — both matching the reference. The first is deliberate: a
/// substring context matches every line containing it, so `@@ return` would
/// resolve to whichever `return` came first and the patch would land in a
/// function nobody named.
#[tokio::test]
async fn a_context_header_naming_line_one_resolves() {
    let dir = tempfile::tempdir().unwrap();
    marked(dir.path(), "a.txt", "fn target() {\n    let x = 1;\n}\nfn other() {}\n");

    PatchTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"patchText": "*** Begin Patch\n*** Update File: a.txt\n@@ fn target() {\n-    let x = 1;\n+    let x = 2;\n*** End Patch"}),
        )
        .await
        .expect("a context header naming line 1 must resolve");

    assert_eq!(
        String::from_utf8(bytes_of(&dir.path().join("a.txt"))).unwrap(),
        "\u{feff}fn target() {\n    let x = 2;\n}\nfn other() {}\n"
    );
}

#[tokio::test]
async fn a_multi_line_chunk_starting_at_line_one_applies() {
    let dir = tempfile::tempdir().unwrap();
    marked(dir.path(), "a.txt", "use strict\nconst x = 1;\nconst y = 2;\n");

    PatchTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"patchText": "*** Begin Patch\n*** Update File: a.txt\n-use strict\n-const x = 1;\n+use strict\n+const x = 9;\n*** End Patch"}),
        )
        .await
        .expect("a multi-line chunk starting at line 1 must apply");

    assert_eq!(
        String::from_utf8(bytes_of(&dir.path().join("a.txt"))).unwrap(),
        "\u{feff}use strict\nconst x = 9;\nconst y = 2;\n"
    );
}

#[tokio::test]
async fn an_add_file_with_a_marker_in_the_patch_keeps_it() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fresh.txt");

    PatchTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"patchText": "*** Begin Patch\n*** Add File: fresh.txt\n+\u{feff}marked from birth\n*** End Patch"}),
        )
        .await
        .unwrap();

    assert_marked(&path, "add file lost its marker");
}

#[tokio::test]
async fn an_add_file_without_a_marker_gets_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fresh.txt");

    PatchTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"patchText": "*** Begin Patch\n*** Add File: fresh.txt\n+plain\n*** End Patch"}),
        )
        .await
        .unwrap();

    assert_unmarked(&path, "add file invented a marker");
}

/// A move has to carry the marker to the destination, or renaming a marked file
/// is how you lose one.
#[tokio::test]
async fn a_move_carries_the_marker_to_the_destination() {
    let dir = tempfile::tempdir().unwrap();
    let from = marked(dir.path(), "old.txt", "body\n");

    PatchTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"patchText": "*** Begin Patch\n*** Update File: old.txt\n*** Move to: new.txt\n-body\n+NEW\n*** End Patch"}),
        )
        .await
        .unwrap();

    assert!(!from.exists());
    assert_marked(&dir.path().join("new.txt"), "move dropped the marker");
}

// the reported diff

/// The diff view renders `before` against `after`. A marker on one side only
/// would show line 1 as changed by an edit that never touched it — which is the
/// kind of phantom change a user stops trusting the view over.
#[tokio::test]
async fn the_reported_diff_pair_has_the_marker_removed_from_both_sides() {
    let dir = tempfile::tempdir().unwrap();
    marked(dir.path(), "a.txt", "use strict\nconst x = 1;\n");

    let output = EditTool::new(Default::default())
        .execute(
            &ctx(dir.path()),
            json!({"path": "a.txt", "oldString": "const x = 1;", "newString": "const x = 2;"}),
        )
        .await
        .unwrap();

    let before = output.metadata["before"].as_str().unwrap();
    let after = output.metadata["after"].as_str().unwrap();
    assert!(!before.contains(BOM), "before carried a marker: {before:?}");
    assert!(!after.contains(BOM), "after carried a marker: {after:?}");
    assert_eq!(before, "use strict\nconst x = 1;\n");
    assert_eq!(after, "use strict\nconst x = 2;\n");
    assert_eq!(output.metadata["bom"], true, "the file is still marked and says so");
}

#[tokio::test]
async fn write_reports_the_marker_state_it_actually_wrote() {
    let dir = tempfile::tempdir().unwrap();
    marked(dir.path(), "a.txt", "old\n");

    let output = WriteTool::new(Default::default())
        .execute(&ctx(dir.path()), json!({"path": "a.txt", "content": "new\n"}))
        .await
        .unwrap();

    assert_eq!(output.metadata["bom"], true);
    assert_eq!(output.metadata["before"], "old\n", "no phantom change on line 1");
    assert_eq!(output.metadata["after"], "new\n");
}

// instructions

/// An `AGENTS.md` written by an editor that emits a marker is the single most
/// likely marked file in a repository, and it lands at the very front of the
/// system prompt. `trim` does not remove U+FEFF — it is not whitespace in Rust —
/// so before this the prompt began with an invisible character that no amount of
/// model reasoning accounts for.
#[test]
fn an_instruction_file_does_not_carry_a_marker_into_the_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("AGENTS.md");
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(b"Always run the tests.\n");
    std::fs::write(&path, bytes).unwrap();

    let instruction = picogent_engine::instructions::read(&path).expect("loaded");
    assert!(!instruction.content.contains(BOM), "{:?}", instruction.content);
    assert_eq!(instruction.content, "Always run the tests.");

    // And the same through directory discovery, which is how it is actually
    // reached in a session.
    let found = picogent_engine::instructions::discover_in(
        &[dir.path().to_path_buf()],
        &picogent_engine::identity::Identity::anonymous(),
    );
    assert_eq!(found.len(), 1);
    assert!(!found[0].content.contains(BOM), "{:?}", found[0].content);
}

// the formatter

/// Every shipped built-in preserves a marker, so this only exercises a configured
/// command that strips one — which is the case the re-assertion exists for. A
/// file that quietly ceases to be marked between the write and the model's next
/// read is the same silent corruption the rest of this is about.
#[tokio::test]
async fn a_formatter_that_strips_the_marker_has_it_put_back() {
    let dir = tempfile::tempdir().unwrap();
    let path = marked(dir.path(), "main.go", "package main\n");

    let config = picogent_engine::tool::formatter::Config::Named(
        [(
            "gofmt".to_string(),
            picogent_engine::tool::formatter::Entry {
                // Rewrites the file through a method that does not carry a BOM.
                command: Some(if cfg!(windows) {
                    vec![
                        "powershell".into(),
                        "-NoLogo".into(),
                        "-NoProfile".into(),
                        "-Command".into(),
                        "[IO.File]::WriteAllText('$FILE', \
                         (([IO.File]::ReadAllText('$FILE')).ToUpper()))"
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
            },
        )]
        .into_iter()
        .collect(),
    );

    WriteTool::new(config)
        .execute(&ctx(dir.path()), json!({"path": "main.go", "content": "package main\n"}))
        .await
        .unwrap();

    assert_eq!(
        bytes_of(&path),
        b"\xef\xbb\xbfPACKAGE MAIN\n".to_vec(),
        "the formatter's rewrite dropped the marker and nothing put it back"
    );
}

/// The other direction, which is the one a "just add it back" implementation
/// silently gets wrong: a formatter that adds a marker to a file that had none
/// must not be believed. Three bytes appearing is the same corruption as three
/// bytes vanishing, and neither shows up in a diff.
#[tokio::test]
async fn a_formatter_that_adds_the_marker_to_an_unmarked_file_has_it_removed() {
    let dir = tempfile::tempdir().unwrap();
    let path = plain(dir.path(), "main.go", "package main\n");

    let config = picogent_engine::tool::formatter::Config::Named(
        [(
            "gofmt".to_string(),
            picogent_engine::tool::formatter::Entry {
                // Rewrites through a path that prepends a marker.
                command: Some(if cfg!(windows) {
                    vec![
                        "powershell".into(),
                        "-NoLogo".into(),
                        "-NoProfile".into(),
                        "-Command".into(),
                        // `[char]0xFEFF` rather than a `u{}` escape, because
                        // Windows PowerShell is 5.1 and has no such escape — it
                        // writes the four characters instead of the one, which
                        // is a fixture that passes for the wrong reason.
                        "[IO.File]::WriteAllText('$FILE', \
                         [string][char]0xFEFF + (([IO.File]::ReadAllText('$FILE')).ToUpper()))"
                            .into(),
                    ]
                } else {
                    vec![
                        "sh".into(),
                        "-c".into(),
                        // A shell cannot write U+FEFF as a literal byte, so it is
                        // spelled out — which is also how a real formatter that
                        // inserts one has to do it.
                        "printf '\\357\\273\\277' > '$FILE.out' \
                         && tr 'a-z' 'A-Z' < '$FILE' >> '$FILE.out' \
                         && mv '$FILE.out' '$FILE'"
                            .into(),
                    ]
                }),
                ..Default::default()
            },
        )]
        .into_iter()
        .collect(),
    );

    WriteTool::new(config)
        .execute(&ctx(dir.path()), json!({"path": "main.go", "content": "package main\n"}))
        .await
        .unwrap();

    assert_unmarked(&path, "a formatter invented a marker on a file that had none");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "PACKAGE MAIN\n");
}
