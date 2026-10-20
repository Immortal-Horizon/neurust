//! Skills must reach the model, and not at a price that grows with the number of
//! them.
//!
//! This exercises the whole path — discovery, prompt assembly, and the request
//! the provider actually receives. A skill that loads and never appears anywhere
//! the model can see is the Phase-3 defect again: code that looks finished and
//! does nothing.

use picogent_engine::agent::Agent;
use picogent_engine::tool::{Tool, ToolContext};
use std::path::{Path, PathBuf};

fn environment(dir: &Path) -> picogent_engine::prompt::Environment<'_> {
    picogent_engine::prompt::Environment {
        cwd: dir,
        workspace_root: dir,
        platform: "test",
        date: "2026-01-01".to_string(),
        username: None,
        git: None,
        instructions: &[],
        agents: &[],
    }
}

fn context(dir: &Path) -> ToolContext {
    ToolContext {
        identity: std::sync::Arc::new(picogent_engine::identity::Identity::anonymous()),
        session_id: "ses_test".into(),
        message_id: "msg_test".into(),
        call_id: "call_1".into(),
        agent: Agent::fallback(),
        cwd: dir.to_path_buf(),
        workspace_root: dir.to_path_buf(),
        bus: picogent_engine::bus::Bus::new(8),
        permissions: None,
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
    }
}

fn write_skill(root: &Path, name: &str, frontmatter: &str, body: &str) {
    let directory = root.join("skills").join(name);
    std::fs::create_dir_all(&directory).unwrap();
    // The closing delimiter is part of the format, not decoration: frontmatter
    // that never closes has no boundary, and a parser that guesses where it
    // ended is a parser whose guess a test should never depend on.
    std::fs::write(directory.join("SKILL.md"), format!("{frontmatter}\n---\n\n{body}\n")).unwrap();
}

fn release_skill(root: &Path) -> PathBuf {
    write_skill(
        root,
        "release",
        "---\nname: release\ndescription: Cut a release",
        "Bump the version before tagging.",
    );
    root.to_path_buf()
}

/// The skill is offered, and the body is reachable — one line in the prompt, the
/// rest on request.
///
/// Both halves matter. A catalog entry with no way to load it is a dead end; a
/// loadable skill that was never offered is invisible.
#[tokio::test]
async fn a_discovered_skill_is_offered_and_loadable() {
    let dir = tempfile::tempdir().unwrap();
    release_skill(dir.path());

    // The same discovery the session runtime uses.
    let skills = picogent_engine::session::discover_skills(
        dir.path(),
        dir.path(),
        &picogent_engine::identity::Identity::anonymous(),
    );
    assert!(!skills.is_empty(), "the skill should have been discovered");

    let agent = Agent::fallback();
    let prompt = picogent_engine::prompt::system(
        &agent,
        &[],
        &environment(dir.path()),
        &skills,
        &picogent_engine::identity::Identity::anonymous(),
    );

    assert!(prompt.text().contains("# Skills"), "no skills section");
    assert!(prompt.text().contains("`release`"), "the skill must be named: {prompt}");
    assert!(
        prompt.text().contains("Cut a release"),
        "the description is the only thing the model has to go on: {prompt}"
    );

    let tool = picogent_engine::tool::skill::SkillTool::new(skills);
    let output = tool
        .execute(&context(dir.path()), serde_json::json!({"id": "release"}))
        .await
        .expect("a catalogued skill must load");
    assert!(
        output.text.contains("Bump the version before tagging."),
        "the tool must return the body: {}",
        output.text
    );
}

/// The reason the body is not in the prompt.
///
/// A skill nobody used still costs a full round of context, on every request,
/// forever — because the system prompt is the longest-lived part of the
/// conversation. Forty unused skills is a real fraction of the window.
#[test]
fn an_unused_skill_body_is_not_in_the_prompt() {
    let dir = tempfile::tempdir().unwrap();
    release_skill(dir.path());
    let skills = picogent_engine::session::discover_skills(
        dir.path(),
        dir.path(),
        &picogent_engine::identity::Identity::anonymous(),
    );
    let prompt = picogent_engine::prompt::system(
        &Agent::fallback(),
        &[],
        &environment(dir.path()),
        &skills,
        &picogent_engine::identity::Identity::anonymous(),
    );
    assert!(
        !prompt.text().contains("Bump the version before tagging."),
        "the body is back in the prompt: {prompt}"
    );
}

/// Adding skills must not make every request more expensive.
#[test]
fn the_prompt_does_not_grow_with_the_number_of_skills() {
    let dir = tempfile::tempdir().unwrap();
    release_skill(dir.path());
    let agent = Agent::fallback();
    let one = picogent_engine::prompt::system(
        &agent,
        &[],
        &environment(dir.path()),
        &picogent_engine::session::discover_skills(
            dir.path(),
            dir.path(),
            &picogent_engine::identity::Identity::anonymous(),
        ),
        &picogent_engine::identity::Identity::anonymous(),
    );

    for index in 0..20 {
        write_skill(
            dir.path(),
            &format!("filler-{index}"),
            &format!("---\ndescription: Filler number {index}"),
            &"detailed guidance that costs a great deal to send. ".repeat(40),
        );
    }
    let twenty_one = picogent_engine::prompt::system(
        &agent,
        &[],
        &environment(dir.path()),
        &picogent_engine::session::discover_skills(
            dir.path(),
            dir.path(),
            &picogent_engine::identity::Identity::anonymous(),
        ),
        &picogent_engine::identity::Identity::anonymous(),
    );

    // 20 skills × ~1.8 KiB of body would be ~36 KiB inline. A catalog line each
    // is a couple of hundred bytes. The bound is loose on purpose: it is here to
    // fail loudly if the bodies come back, not to pin an exact number.
    assert!(
        twenty_one.text().len() < one.text().len() + 4096,
        "21 skills added {} bytes; the bodies are back in the prompt",
        twenty_one.text().len() as isize - one.text().len() as isize
    );
    assert!(twenty_one.text().contains("`filler-19`"), "every skill must be listed");
    assert!(
        !twenty_one.text().contains("detailed guidance that costs"),
        "a body leaked into the prompt"
    );
}

/// The escape hatch for the lazy default.
#[test]
fn autoinvoke_false_keeps_the_body_in_the_prompt() {
    let dir = tempfile::tempdir().unwrap();
    write_skill(
        dir.path(),
        "deploy",
        "---\ndescription: Deploy\nautoinvoke: false",
        "Run the pipeline.",
    );
    let skills = picogent_engine::session::discover_skills(
        dir.path(),
        dir.path(),
        &picogent_engine::identity::Identity::anonymous(),
    );
    let prompt = picogent_engine::prompt::system(
        &Agent::fallback(),
        &[],
        &environment(dir.path()),
        &skills,
        &picogent_engine::identity::Identity::anonymous(),
    );
    assert!(prompt.text().contains("Run the pipeline."), "{prompt}");
}

/// Without any skills on disk, the section is absent rather than an empty
/// heading — which read like a failure to load.
#[test]
fn no_skills_on_disk_means_no_section() {
    let dir = tempfile::tempdir().unwrap();
    let skills = picogent_engine::session::discover_skills(
        dir.path(),
        dir.path(),
        &picogent_engine::identity::Identity::anonymous(),
    );
    assert!(skills.is_empty());
    let prompt = picogent_engine::prompt::system(
        &Agent::fallback(),
        &[],
        &environment(dir.path()),
        &[],
        &picogent_engine::identity::Identity::anonymous(),
    );
    assert!(!prompt.text().contains("# Skills"), "{prompt}");
}

/// A `@name` in the user's message injects the body whether or not the model
/// would have chosen it — the escape hatch for a model that stopped reaching for
/// a skill it used to be given for free.
#[test]
fn naming_a_skill_in_the_message_injects_it() {
    let dir = tempfile::tempdir().unwrap();
    release_skill(dir.path());
    let skills = picogent_engine::session::discover_skills(
        dir.path(),
        dir.path(),
        &picogent_engine::identity::Identity::anonymous(),
    );

    let (text, found) =
        picogent_engine::skill::resolve_mentions("ship it with @release please", &skills);
    assert_eq!(found.matched, vec!["release".to_string()]);
    assert!(text.contains("Bump the version before tagging."), "{text}");
    assert!(text.contains("@release"), "the user must still see what they typed: {text}");
}
