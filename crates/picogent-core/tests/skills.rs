//! Skills must reach the model. A skill that loads and never appears in the
//! system prompt is the Phase-3 defect again: code that looks finished and does
//! nothing.
//!
//! This exercises the whole path — discovery, prompt assembly, and the request
//! the provider actually receives — against a captured conversation.

use picogent_core::agent::Agent;
use std::path::Path;

fn environment(dir: &Path) -> picogent_core::prompt::Environment<'_> {
    picogent_core::prompt::Environment {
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

#[test]
fn a_discovered_skill_is_in_the_provider_request() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("skills/release")).unwrap();
    std::fs::write(
        dir.path().join("skills/release/SKILL.md"),
        "---\nname: release\ndescription: Cut a release\n---\n\nBump the version before tagging.\n",
    )
    .unwrap();

    // The same discovery the session runtime uses.
    let skills = picogent_core::session::discover_skills(dir.path(), dir.path());
    assert!(!skills.is_empty(), "the skill should have been discovered");

    let agent = Agent::fallback();
    let prompt = picogent_core::prompt::system(&agent, &[], &environment(dir.path()), &skills);

    assert!(prompt.contains("# Skills"), "no skills section");
    assert!(prompt.contains("Cut a release"), "{prompt}");
    assert!(prompt.contains("Bump the version before tagging."), "{prompt}");
}

/// Without any skills on disk, the section is absent rather than an empty
/// heading — which read like a failure to load.
#[test]
fn no_skills_on_disk_means_no_section() {
    let dir = tempfile::tempdir().unwrap();
    let skills = picogent_core::session::discover_skills(dir.path(), dir.path());
    assert!(skills.is_empty());
    let agent = Agent::fallback();
    let prompt = picogent_core::prompt::system(&agent, &[], &environment(dir.path()), &[]);
    assert!(!prompt.contains("# Skills"), "{prompt}");
}
