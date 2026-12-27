//! A prompt the user writes once and invokes by name.
//!
//! The unit tests cover substitution. This covers the path that matters: a
//! command file on disk, discovered, expanded, and the expanded text actually
//! what would be sent.

#![cfg(feature = "workspace")]

use neurust::command;

fn discover_commands(root: &std::path::Path) -> Vec<neurust::command::Command> {
    neurust_workspace::discover_commands(
        root,
        root,
        &neurust::identity::Identity::anonymous(),
        &[],
        None,
    )
}

fn write(root: &std::path::Path, name: &str, body: &str) {
    let path = root.join(name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, body).unwrap();
}

#[test]
fn a_command_on_disk_becomes_an_expansion() {
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        "commands/review.md",
        "---\ndescription: Review the diff\n---\n\nReview the changes since HEAD. \
         The diff touches:\n!`git diff --stat`\n",
    );

    let commands = discover_commands(dir.path());
    assert_eq!(commands.len(), 1);
    assert_eq!(commands[0].name, "review");

    let plan = command::plan("/review", &commands).expect("review is a command, so it plans");
    assert!(plan.segments.iter().any(|segment| matches!(
        segment,
        command::CommandSegment::Shell(command) if command == "git diff --stat"
    )));
    let expansion = plan
        .finish(&["1 file changed, 2 insertions(+), 1 deletion(-)".into()])
        .expect("the sandboxed shell result completes the expansion");
    assert!(expansion.text.contains("Review the changes since HEAD."), "{}", expansion.text);
    // The shell step ran. A template whose backticks survive into the prompt is a
    // template the model cannot act on.
    assert!(!expansion.text.contains("!`"), "{}", expansion.text);
    assert!(!expansion.text.contains('`'), "{}", expansion.text);
}

#[test]
fn a_command_is_not_a_message_that_starts_with_a_slash() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "commands/review.md", "Review the diff.\n");
    let commands = discover_commands(dir.path());

    for plain in ["/reviews", "//review", "see /review for details", ""] {
        assert!(command::resolve(plain, &commands).is_none(), "{plain:?} should not have expanded");
    }
}

/// A `/name` that exists but cannot be built must not send the raw command line.
///
/// Falling back would put `/deploy` into the conversation as though the command
/// had run, and the model has no way to tell that from the user having typed
/// those characters on purpose.
#[test]
fn a_command_that_cannot_expand_is_reported_not_sent() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "commands/deploy.md", "Deploy with:\n!`exit 7`\n");
    let commands = discover_commands(dir.path());

    assert!(command::resolve("/deploy", &commands).is_none(), "a failed step must not expand");
    assert_eq!(
        command::check_expansion("/deploy", &commands),
        Err("/deploy could not be expanded -- a shell step in it failed, so nothing was sent"
            .into())
    );
    // And an ordinary message is not caught by the same report.
    assert_eq!(command::check_expansion("hello", &commands), Ok(()));
}

/// `agent:` and `model:` must come out of the frontmatter and be handed on.
///
/// This is here because they were nearly shipped as decoration: parsed, accepted,
/// returned, and ignored by both front ends. A field that reads as set, is set,
/// and changes nothing is the same defect as the plugin module that was deleted
/// two commits ago.
#[test]
fn a_command_can_ask_for_a_different_agent_and_model() {
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        "commands/review.md",
        "+++\ndescription = \"Review\"\nagent = \"reviewer\"\nmodel = \"anthropic/claude-opus-4-1\"\n+++\n\nReview.\n",
    );

    let expansion =
        command::resolve("/review", &discover_commands(dir.path())).expect("review is a command");
    assert_eq!(expansion.agent.as_deref(), Some("reviewer"));
    assert_eq!(expansion.model.as_deref(), Some("anthropic/claude-opus-4-1"));
    assert_eq!(expansion.text, "Review.");
}

/// And a command with neither must not invent them, or every prompt would carry
/// a switch that changes nothing.
#[test]
fn a_plain_command_asks_for_nothing() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "commands/review.md", "Review.\n");
    let expansion =
        command::resolve("/review", &discover_commands(dir.path())).expect("review is a command");
    assert!(expansion.agent.is_none());
    assert!(expansion.model.is_none());
    assert!(!expansion.subagent);
}

/// Discovery follows the same nearest-first rule as skills, so a project command
/// shadows a global one rather than the other way round.
#[test]
fn the_nearest_command_wins() {
    let dir = tempfile::tempdir().unwrap();
    write(dir.path(), "commands/release.md", "Global release.\n");
    let project = dir.path().join("project");
    write(&project, "commands/release.md", "Project release.\n");

    let commands = neurust::filesystem_workspace::discover_commands(
        &project,
        &project,
        &neurust::identity::Identity::anonymous(),
        &[],
        None,
    );
    assert_eq!(commands.len(), 1, "a global and a project command is not two commands");
    assert!(commands[0].template.contains("Project"), "{}", commands[0].template);
}
