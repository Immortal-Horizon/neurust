//! Skills: markdown-defined capability bundles that inject instructions and
//! tools.
//!
//! A skill is a directory holding a `SKILL.md` with frontmatter and a body, plus
//! optional sibling files the skill reads as its own reference material. Cheap
//! to write, cheap to load, and the highest-value-per-line thing in this phase —
//! the agent gains a capability the user can write in five minutes.
//!
//! ## What a skill actually contributes
//!
//! * **instructions** — appended to the system prompt when the skill is active.
//! * **tools** — named, from the built-in registry. A skill does not invent
//!   tools it does not have; it gates the ones that exist. That is deliberate:
//!   a skill declaring a tool that is not registered is a skill that silently
//!   does nothing.
//! * **files** — sibling markdown the model can read with `read` when it needs
//!   the detail. Listed by path so the prompt stays short and the file is only
//!   fetched if the skill is used.
//!
//! ## Naming
//!
//! One directory per skill; the directory name is the skill name. Files are
//! discovered and sorted, so the result is deterministic.

use crate::config::markdown;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

/// Frontmatter fields a skill may set.
///
/// `rename_all = "camelCase"` because the JSON config uses that shape and skill
/// authors should not have to remember a second convention.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct SkillMeta {
    pub name: Option<String>,
    pub description: Option<String>,
    /// Tools this skill enables, restricted to. Empty means "all of them".
    pub tools: Vec<String>,
    /// True when the skill needs the model to be told about it.
    pub active: Option<bool>,
    /// Where the skill came from, for a report or a hint.
    #[serde(skip)]
    pub source: Option<PathBuf>,
}

/// A loaded skill.
#[derive(Clone, Debug)]
pub struct Skill {
    pub name: String,
    pub description: String,
    /// Instructions appended to the system prompt.
    pub instructions: String,
    /// Tools the skill enables, restricted to.
    pub tools: Vec<String>,
    /// Sibling markdown the model can read for detail.
    pub files: Vec<PathBuf>,
    /// Where it was loaded from.
    pub source: PathBuf,
}

impl Skill {
    /// A one-line summary for a prompt or a listing.
    pub fn summary(&self) -> String {
        if self.description.is_empty() {
            self.name.clone()
        } else {
            format!("{} — {}", self.name, self.description)
        }
    }

    /// True when the skill has something to say. A skill with no instructions
    /// and no files and no tools is decoration, and should not be advertised.
    pub fn is_real(&self) -> bool {
        !self.instructions.trim().is_empty() || !self.files.is_empty()
    }
}

/// Loads every skill under `root`.
///
/// A file named `SKILL.md` or `skill.md` is a skill; other markdown in the same
/// directory is reference material the skill can point at. Directories with
/// neither are skipped rather than erroring, because a stray file should not
/// stop the others loading.
pub fn load(root: &Path) -> Vec<Skill> {
    let Ok(entries) = std::fs::read_dir(root) else { return Vec::new() };
    let mut directories: Vec<PathBuf> =
        entries.flatten().map(|entry| entry.path()).filter(|path| path.is_dir()).collect();
    directories.sort();

    let mut skills = Vec::new();
    for directory in directories {
        if let Some(skill) = load_one(&directory) {
            skills.push(skill);
        }
    }
    skills
}

/// Loads one skill directory.
pub fn load_one(directory: &Path) -> Option<Skill> {
    let mut entry = None;
    for name in ["SKILL.md", "skill.md", "index.md"] {
        let candidate = directory.join(name);
        if candidate.is_file() {
            entry = Some(candidate);
            break;
        }
    }
    let entry = entry?;
    let text = std::fs::read_to_string(&entry).ok()?;
    let parsed = markdown::parse(&text);
    let meta: Value = parsed.data;
    if !meta.is_object() {
        // Frontmatter that is not an object is unusable, and loading a skill
        // with the wrong shape is how a skill silently does nothing.
        return None;
    }
    let meta: SkillMeta = serde_json::from_value(meta.clone()).ok()?;

    let name = meta
        .name
        .clone()
        .or_else(|| directory.file_name().map(|name| name.to_string_lossy().to_string()))
        .unwrap_or_else(|| "skill".to_string());

    let mut files = Vec::new();
    if let Ok(entries) = std::fs::read_dir(directory) {
        let mut siblings: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| path.is_file() && path != &entry)
            .collect();
        siblings.sort();
        files = siblings;
    }

    Some(Skill {
        name,
        description: meta.description.unwrap_or_default(),
        instructions: parsed.body,
        tools: meta.tools,
        files,
        source: entry,
    })
}

/// The instructions a skill injects, or the model has no way to know it exists.
pub fn instructions_for(skill: &Skill) -> String {
    let mut out = String::new();
    if !skill.description.is_empty() {
        out.push_str(&format!("# Skill: {}\n\n", skill.name));
        out.push_str(&format!("{}\n\n", skill.description));
    } else {
        out.push_str(&format!("# Skill: {}\n\n", skill.name));
    }
    out.push_str(skill.instructions.trim());
    if !skill.files.is_empty() {
        out.push_str("\n\n## Files to read when you need the detail\n");
        for file in &skill.files {
            out.push_str(&format!("- `{}`\n", file.display()));
        }
    }
    out
}

/// Whether a skill is available for a given agent's tool map.
///
/// A skill gating on a tool the agent has switched off is not an error; it just
/// does not apply. Reporting that is better than advertising a capability the
/// model cannot use.
pub fn applies_to(skill: &Skill, agent: &crate::agent::Agent) -> bool {
    if skill.tools.is_empty() {
        return true;
    }
    skill.tools.iter().any(|tool| agent.tools.get(tool).copied().unwrap_or(true))
}

/// Renders a skill for a listing.
pub fn describe(skill: &Skill) -> Value {
    json!({
        "name": skill.name,
        "description": skill.description,
        "tools": skill.tools,
        "files": skill.files.iter().map(|file| file.display().to_string()).collect::<Vec<_>>(),
        "source": skill.source.display().to_string(),
        "instructionsBytes": skill.instructions.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(dir: &Path, relative: &str, body: &str) {
        let path = dir.join(relative);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(path, body).unwrap();
    }

    #[test]
    fn a_skill_loads_from_a_directory() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        write(
            root,
            "release/SKILL.md",
            "---\nname: release\ndescription: Cut a release\n---\n\nBump the version, then tag.\n",
        );
        write(root, "release/checklist.md", "Run the tests first.\n");

        let skills = load(root);
        assert_eq!(skills.len(), 1);
        let skill = &skills[0];
        assert_eq!(skill.name, "release");
        assert_eq!(skill.description, "Cut a release");
        assert!(skill.instructions.contains("Bump the version"));
        assert_eq!(skill.files.len(), 1);
        assert!(skill.files[0].ends_with("checklist.md"));
    }

    /// The directory name is the fallback when the frontmatter has none.
    #[test]
    fn the_directory_name_is_the_fallback() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "deploy/SKILL.md", "Ship it.\n");

        let skills = load(dir.path());
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].name, "deploy");
    }

    /// A directory with no skill file is skipped, not fatal.
    #[test]
    fn a_directory_without_a_skill_file_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "notes.md", "just a note");
        write(dir.path(), "release/SKILL.md", "Release.\n");
        assert_eq!(load(dir.path()).len(), 1);
    }

    /// A missing root is empty, not an error: agents and sessions must not fail
    /// to start because there are no skills anywhere.
    #[test]
    fn a_missing_root_is_empty() {
        let missing = Path::new("/picogent-definitely-not-here");
        assert!(load(missing).is_empty());
    }

    /// The instructions are what the model actually sees, so they must name the
    /// skill and point at its files.
    #[test]
    fn instructions_name_the_skill_and_list_its_files() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "audit/SKILL.md", "---\ndescription: Audit\n---\n\nRead the diff.\n");
        write(dir.path(), "audit/rubric.md", "Check for lies.\n");

        let skill = &load(dir.path())[0];
        let instructions = instructions_for(skill);
        assert!(instructions.contains("Skill: audit"), "{instructions}");
        assert!(instructions.contains("Read the diff."), "{instructions}");
        assert!(instructions.contains("rubric.md"), "{instructions}");
    }

    /// A skill with no instructions and no files is decoration.
    #[test]
    fn an_empty_skill_is_not_real() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "empty/SKILL.md", "");
        let skill = &load(dir.path())[0];
        assert!(!skill.is_real());
    }

    /// Tools are carried through, so the caller can gate on them.
    #[test]
    fn tools_are_carried_through() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "test-skill/SKILL.md",
            "---\ntools:\n  - shell\n  - read\n---\n\nRun them.\n",
        );

        let skill = &load(dir.path())[0];
        assert_eq!(skill.tools, vec!["shell".to_string(), "read".to_string()]);
    }

    /// A skill gating on a tool the agent disabled does not apply — and that has
    /// to be visible, or the prompt advertises it anyway.
    #[test]
    fn a_skill_gated_on_a_disabled_tool_does_not_apply() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "test-skill/SKILL.md", "---\ntools:\n  - shell\n---\n\nRun.\n");
        let skill = &load(dir.path())[0];

        let mut agent = crate::agent::Agent::fallback();
        assert!(applies_to(skill, &agent), "an enabled tool should let it apply");
        agent.tools.insert("shell".to_string(), false);
        assert!(!applies_to(skill, &agent), "a disabled gate should stop it applying");
    }

    /// Concurrent directories must not race. Sorted order means the result is
    /// deterministic, which is what a prompt needs.
    #[test]
    fn load_order_is_deterministic() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["delta", "alpha", "charlie"] {
            write(dir.path(), &format!("{name}/SKILL.md"), "Body.\n");
        }
        let first: Vec<String> = load(dir.path()).into_iter().map(|s| s.name).collect();
        let second: Vec<String> = load(dir.path()).into_iter().map(|s| s.name).collect();
        assert_eq!(first, second);
        assert_eq!(first, vec!["alpha", "charlie", "delta"]);
    }

    /// Skills must reach the prompt. A skill that loads but never appears in the
    /// system prompt is the Phase-3 defect all over again: code that looks
    /// finished and does nothing.
    #[test]
    fn a_skill_reaches_the_system_prompt() {
        let dir = tempfile::tempdir().unwrap();
        write(
            dir.path(),
            "audit/SKILL.md",
            "---\ndescription: Audit a diff\n---\n\nRead the diff before judging.\n",
        );

        let skills = load(dir.path());
        assert_eq!(skills.len(), 1);
        let guidance: Vec<crate::prompt::ToolGuidance> = Vec::new();
        let env = crate::prompt::Environment {
            cwd: dir.path(),
            workspace_root: dir.path(),
            platform: "test",
            date: "2026-01-01".to_string(),
            username: None,
            git: None,
            instructions: &[],
            agents: &[],
        };
        let agent = crate::agent::Agent::fallback();
        let prompt = crate::prompt::system(&agent, &guidance, &env, &skills);

        assert!(prompt.contains("# Skills"), "the prompt has no skills section: {prompt}");
        assert!(prompt.contains("audit"), "{prompt}");
        assert!(prompt.contains("Read the diff before judging."), "{prompt}");
    }

    /// With no skills, the section is absent rather than an empty heading.
    #[test]
    fn no_skills_means_no_section() {
        let dir = tempfile::tempdir().unwrap();
        let guidance: Vec<crate::prompt::ToolGuidance> = Vec::new();
        let env = crate::prompt::Environment {
            cwd: dir.path(),
            workspace_root: dir.path(),
            platform: "test",
            date: "2026-01-01".to_string(),
            username: None,
            git: None,
            instructions: &[],
            agents: &[],
        };
        let agent = crate::agent::Agent::fallback();
        let prompt = crate::prompt::system(&agent, &guidance, &env, &[]);
        assert!(!prompt.contains("# Skills"), "{prompt}");
    }

    /// Discovery finds skills in the conventional places and dedupes by name,
    /// closest first.
    #[test]
    fn discovery_dedupes_by_name_closest_first() {
        let workspace = tempfile::tempdir().unwrap();
        let nested = tempfile::tempdir().unwrap();
        // The workspace root copy, and a nested one that should win.
        write(
            workspace.path(),
            "skills/dup/SKILL.md",
            "---\ndescription: from root\n---\n\nroot body\n",
        );
        write(
            nested.path(),
            "skills/dup/SKILL.md",
            "---\ndescription: from nested\n---\n\nnested body\n",
        );

        let found = crate::session::discover_skills(nested.path(), workspace.path());
        let dup: Vec<&crate::skill::Skill> =
            found.iter().filter(|skill| skill.name == "dup").collect();
        assert_eq!(dup.len(), 1, "a name must appear once, closest first");
        assert_eq!(dup[0].description, "from nested", "the closer copy must win");

        // An empty directory is empty, not an error.
        let empty = tempfile::tempdir().unwrap();
        assert!(crate::session::discover_skills(empty.path(), empty.path()).is_empty());
    }
}
