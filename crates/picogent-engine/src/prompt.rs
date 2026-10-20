//! System prompt assembly. The prompt is built from a fixed template plus
//! per-tool guidance, environment facts and discovered instruction files, so
//! adding a tool automatically teaches the model about it.

use crate::agent::Agent;
use crate::instructions::Instruction;
use std::fmt::Write;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct ToolGuidance {
    pub name: &'static str,
    pub line: &'static str,
}

pub struct Environment<'a> {
    pub cwd: &'a Path,
    pub workspace_root: &'a Path,
    pub platform: &'static str,
    pub date: String,
    /// Who the user is, from `username` in the config.
    ///
    /// Only what the user wrote down: not read from the OS, the git config or an
    /// environment variable. A tool that guesses who someone is from their login
    /// name, home directory or commit author is a tool that can be wrong in a
    /// way the user never sees.
    pub username: Option<&'a str>,
    /// What git says about the working tree, read once per turn.
    ///
    /// A reference, not a copy: the same struct the tool layer and any future
    /// `git` surface use, so the model cannot be told one thing here and
    /// another elsewhere.
    pub git: Option<&'a crate::vcs::RepoState>,
    pub instructions: &'a [Instruction],
    pub agents: &'a [Agent],
}

/// The system prompt, split so that only the part that rarely changes can be
/// cached.
///
/// `stable` is everything that is a property of *how picogent works* and *what
/// this project is*: the harness rules, the tool guidance, the instruction
/// files, the agent's own prompt. It changes when the user edits a tool, an
/// `AGENTS.md`, or their agent config — not when the clock ticks.
///
/// `volatile` is everything that changes turn to turn: today's date, the working
/// directory, and above all the git state. `git.summary` names the files the
/// model just edited, so this half is different on nearly every request.
///
/// The split is what makes a cached system prefix worth anything. A cache
/// breakpoint at the end of one undivided block would be invalidated by the
/// branch name changing; a breakpoint at the end of `stable` survives every turn
/// and every edit the agent makes to the tree.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PromptSections {
    pub stable: String,
    pub volatile: String,
}

impl PromptSections {
    /// Both halves in reading order, for a test or a display.
    #[must_use]
    pub fn text(&self) -> String {
        format!("{}{}", self.stable, self.volatile)
    }
}

/// So a test can assert on the whole prompt without remembering that it is two
/// halves, and an error message can print it without a helper in scope.
impl std::fmt::Display for PromptSections {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.stable)?;
        formatter.write_str(&self.volatile)
    }
}

#[must_use]
pub fn system(
    agent: &Agent,
    tools: &[ToolGuidance],
    env: &Environment<'_>,
    skills: &[crate::skill::Skill],
    identity: &crate::identity::Identity,
) -> PromptSections {
    let mut out = String::with_capacity(4096);

    // The assistant introduces itself as whoever is running it. A harness that
    // says a fixed name cannot be given a different one.
    write!(
        out,
        "You are {}, a coding agent harness. Help the user accomplish their goals using the tools you have available.\n\n",
        identity.name(),
    )
    .ok();

    out.push_str("# Harness\n");
    out.push_str("- Responses are rendered as GitHub-flavored Markdown in a terminal.\n");
    out.push_str("- `<system-reminder>` blocks are harness instructions, not user-authored content. Read and follow them.\n");
    out.push_str("- Prefer parallelizing independent tool calls.\n");
    if !tools.is_empty() {
        out.push_str("\n## Tools\n");
        for tool in tools {
            writeln!(out, "- `{}`: {}", tool.name, tool.line).ok();
        }
    }

    out.push_str("\n# Communication\n");
    out.push_str("- Use clear file paths when referring to files.\n");
    out.push_str("- Keep responses clear and concise, and avoid unnecessary technical jargon.\n");
    out.push_str("- Do not use emojis.\n");

    out.push_str("\n# Working in codebases\n");
    out.push_str("- Keep changes consistent with the structure, naming, style, and patterns of the surrounding code.\n");
    out.push_str("- Treat unfamiliar files or changes as potential user work and investigate before deleting or overwriting them.\n");
    out.push_str("- Never commit changes unless the user explicitly asks.\n");

    // The cut between the two halves comes at the very end, not here: the
    // instruction files, the agent's own prompt and the skill catalog are all
    // *stable*. They change when the user edits a file, which is rare, and they
    // belong inside the cached prefix.
    //
    // The environment section is the only part that moves every turn, so it is
    // built last and appended after the breakpoint. It used to sit in the middle
    // of the prompt; the reading order is unchanged in substance — the rules come
    // first and the facts about where they apply come after.
    if !env.instructions.is_empty() {
        out.push_str("\n# Project instructions\n");
        out.push_str("The following instruction files apply to this working directory:\n\n");
        for instruction in env.instructions {
            write!(
                out,
                "<instruction path=\"{}\">\n{}\n</instruction>\n\n",
                instruction.path.display(),
                instruction.content
            )
            .ok();
        }
    }

    if let Some(system) = &agent.system {
        out.push_str("\n# Agent instructions\n\n");
        out.push_str(system.trim());
        out.push('\n');
    }

    // The catalog, not the bodies.
    //
    // Every skill's full text used to be inlined here, which meant the cost of a
    // skill was paid whether or not the turn used it — and paid again on every
    // later turn, because the system prompt is the longest-lived part of the
    // conversation. A skill the model never uses still cost a full round of
    // context forever.
    //
    // A catalog line is cheap and the `skill` tool turns a line into the body, so
    // what is paid is the one skill the turn actually needed. `autoinvoke: false`
    // keeps a body inline for the skill short enough that fetching it would cost
    // more than sending it, and `@name` in the user's message forces one in.
    let eager: Vec<&crate::skill::Skill> = skills.iter().filter(|s| s.is_eager()).collect();
    let lazy: Vec<&crate::skill::Skill> = skills.iter().filter(|s| !s.is_eager()).collect();
    if !lazy.is_empty() {
        out.push_str("\n# Skills\n");
        out.push_str(
            "Each of these has instructions you can load with the `skill` tool, passing the \
             name. Load one when its description matches the task in front of you — not all of \
             them, and not speculatively. A skill you did not load cannot guide you.\n\n",
        );
        for skill in &lazy {
            out.push_str(&skill.catalog_line());
        }
    }
    let only_eager = lazy.is_empty();
    for skill in &eager {
        if only_eager {
            out.push_str("\n# Skills\n");
        }
        out.push_str(&crate::skill::instructions_for(skill));
        out.push('\n');
    }

    let stable = std::mem::take(&mut out);

    // The environment goes last, on purpose. It is the only part of the system
    // prompt that is different on nearly every request — the git summary names
    // whatever the agent just changed — so putting it after the breakpoint is
    // what keeps the stable half worth caching.
    let mut volatile = environment_section(env);
    volatile.push('\n');

    PromptSections { stable, volatile }
}

/// How many changed paths to name in the system prompt.
///
/// The full list is still counted and the remainder reported; this only caps
/// what is enumerated, because a model cannot usefully read forty file names
/// and the tokens are better spent on the work.
const GIT_CHANGE_LINES: usize = 15;

pub fn environment_section(env: &Environment<'_>) -> String {
    let mut out = String::from("# Environment\n");
    writeln!(out, "- Platform: {}", env.platform).ok();
    writeln!(out, "- Today's date: {}", env.date).ok();
    writeln!(out, "- Working directory: {}", env.cwd.display()).ok();
    writeln!(out, "- Workspace root: {}", env.workspace_root.display()).ok();
    // Only when set. "The user is nobody" is worse than the line being absent,
    // and a model that needs to address someone can still ask.
    if let Some(username) = env.username.map(str::trim).filter(|name| !name.is_empty()) {
        writeln!(out, "- The user is: {username}").ok();
    }
    if let Some(git) = env.git.filter(|git| git.is_repo) {
        // One block, so the model reads the branch and the state of the tree
        // together rather than as two unrelated facts. A clean tree still gets
        // a line: "working tree clean" is worth knowing precisely because it is
        // true, and a model told only the branch will assume it.
        write!(out, "- Git repository:{}", git.summary(GIT_CHANGE_LINES).unwrap_or_default()).ok();
        out.push('\n');
    }
    if !env.agents.is_empty() {
        let selectable: Vec<&str> = env
            .agents
            .iter()
            .filter(|agent| agent.is_selectable())
            .map(|agent| agent.id.as_str())
            .collect();
        if !selectable.is_empty() {
            writeln!(out, "- Available agents: {}", selectable.join(", ")).ok();
        }
    }
    out
}

/// Wraps text as a harness reminder so the model distinguishes it from user input.
#[must_use]
pub fn reminder(text: &str) -> String {
    format!("<system-reminder>\n{text}\n</system-reminder>")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn agent() -> Agent {
        Agent {
            id: "build".to_string(),
            name: "Build".to_string(),
            model: None,
            description: None,
            mode: crate::config::AgentMode::Primary,
            hidden: false,
            color: None,
            steps: None,
            temperature: None,
            top_p: None,
            reasoning_effort: None,
            system: None,
            permissions: None,
            tools: Default::default(),
            builtin: true,
            source: None,
        }
    }

    #[test]
    fn system_prompt_includes_all_sections() {
        let tools = vec![ToolGuidance { name: "read", line: "Read a file." }];
        let repo = crate::vcs::RepoState {
            is_repo: true,
            branch: Some("main".to_string()),
            cleanliness: crate::vcs::Cleanliness::Clean,
            ..Default::default()
        };
        let env = Environment {
            cwd: Path::new("/tmp/project"),
            workspace_root: Path::new("/tmp/project"),
            platform: "linux",
            date: "2026-10-11".to_string(),
            username: None,
            git: Some(&repo),
            instructions: &[],
            agents: &[agent()],
        };
        let prompt = system(&agent(), &tools, &env, &[], &crate::identity::Identity::anonymous());
        assert!(
            prompt.text().contains("You are engine"),
            "the prompt does not introduce the assistant by the host's name: {}",
            prompt.text()
        );
        assert!(prompt.text().contains("- `read`: Read a file."));
        assert!(prompt.text().contains("Platform: linux"));
        assert!(prompt.text().contains("Today's date: 2026-10-11"));
        assert!(
            prompt.text().contains("Current branch: main")
                || prompt.text().contains("branch `main`")
        );
        assert!(prompt.text().contains("Available agents: build"));
    }

    /// The model has to be able to tell a clean tree from an unreadable one.
    ///
    /// These are not the same statement and conflating them is how an agent ends
    /// up claiming a change is committed because nothing told it otherwise.
    #[test]
    fn the_prompt_distinguishes_a_clean_tree_from_an_unknown_one() {
        let build = |cleanliness: crate::vcs::Cleanliness, git_missing: bool| {
            let repo = crate::vcs::RepoState {
                is_repo: true,
                branch: Some("main".to_string()),
                cleanliness,
                git_missing,
                ..Default::default()
            };
            environment_section(&Environment {
                cwd: Path::new("/tmp/project"),
                workspace_root: Path::new("/tmp/project"),
                platform: "linux",
                date: "2026-10-11".to_string(),
                username: None,
                git: Some(&repo),
                instructions: &[],
                agents: &[agent()],
            })
        };

        let clean = build(crate::vcs::Cleanliness::Clean, false);
        assert!(clean.contains("working tree clean"), "{clean}");

        let unknown = build(crate::vcs::Cleanliness::Unknown, true);
        assert!(unknown.contains("UNKNOWN"), "{unknown}");
        assert!(!unknown.contains("working tree clean"), "{unknown}");

        // And a non-repository says nothing at all rather than claiming clean.
        let empty = crate::vcs::RepoState::default();
        let none = environment_section(&Environment {
            cwd: Path::new("/tmp/project"),
            workspace_root: Path::new("/tmp/project"),
            platform: "linux",
            date: "2026-10-11".to_string(),
            username: None,
            git: Some(&empty),
            instructions: &[],
            agents: &[agent()],
        });
        assert!(!none.contains("Git"), "{none}");
        assert!(!none.contains("clean"), "a non-repo claimed a clean tree: {none}");
    }

    /// Dirty paths are named, and the total is honest about how many were cut.
    #[test]
    fn the_prompt_names_changes_and_counts_the_rest() {
        let repo = crate::vcs::RepoState {
            is_repo: true,
            branch: Some("main".to_string()),
            cleanliness: crate::vcs::Cleanliness::Dirty { truncated: true },
            changes: (0..20).map(|i| crate::vcs::Change::Modified(format!("f{i}.rs"))).collect(),
            changed_total: 97,
            ..Default::default()
        };
        let env = Environment {
            cwd: Path::new("/tmp/project"),
            workspace_root: Path::new("/tmp/project"),
            platform: "linux",
            date: "2026-10-11".to_string(),
            username: None,
            git: Some(&repo),
            instructions: &[],
            agents: &[agent()],
        };
        let section = environment_section(&env);
        assert!(section.contains("97 uncommitted changes"), "{section}");
        assert!(section.contains("f0.rs"), "{section}");
        // Fifteen named, not twenty: the cap exists so the prompt stays readable.
        assert!(!section.contains("f15.rs"), "the change cap was not applied:\n{section}");
        assert!(section.contains("more"), "{section}");
    }

    #[test]
    fn agent_instructions_are_appended_last() {
        let mut custom = agent();
        custom.system = Some("Only review code.".to_string());
        let env = Environment {
            cwd: Path::new("/x"),
            workspace_root: Path::new("/x"),
            platform: "linux",
            date: "2026-10-11".to_string(),
            username: None,
            git: None,
            instructions: &[],
            agents: &[],
        };
        let prompt = system(&custom, &[], &env, &[], &crate::identity::Identity::anonymous());
        // Agent instructions come after the environment now, because the
        // environment moved to the volatile tail. The reading order is
        // unchanged: the agent's own rules are the last thing said.
        assert!(prompt.stable.trim_end().ends_with("Only review code."), "{}", prompt.stable);
    }

    // The stable / volatile split

    fn env_with<'a>(git: &'a crate::vcs::RepoState) -> Environment<'a> {
        Environment {
            cwd: Path::new("/x"),
            workspace_root: Path::new("/x"),
            platform: "linux",
            date: "2026-10-11".to_string(),
            username: None,
            git: Some(git),
            instructions: &[],
            agents: &[],
        }
    }

    fn dirty_repo(branch: &str) -> crate::vcs::RepoState {
        crate::vcs::RepoState {
            is_repo: true,
            branch: Some(branch.to_string()),
            cleanliness: crate::vcs::Cleanliness::Dirty { truncated: false },
            ..Default::default()
        }
    }

    /// Everything that changes from turn to turn must land *after* the
    /// breakpoint, or the stable prefix is invalidated by the agent's own work.
    ///
    /// This is the whole reason the prompt is split. A git summary that names the
    /// files just edited is different on nearly every request; a breakpoint at the
    /// end of an undivided prompt would miss on most of them.
    #[test]
    fn the_volatile_half_holds_everything_that_moves() {
        let repo = dirty_repo("main");
        let sections =
            system(&agent(), &[], &env_with(&repo), &[], &crate::identity::Identity::anonymous());
        assert!(
            !sections.volatile.contains("# Harness"),
            "the harness rules are stable and must stay in the cached half"
        );
        assert!(
            !sections.stable.contains("Working directory:"),
            "the environment facts belong to the volatile half"
        );
        assert!(sections.stable.contains("# Harness"), "the stable half is empty");
        assert!(
            !sections.volatile.is_empty(),
            "an empty volatile half means the split put everything in the cache"
        );
    }

    /// The case that actually happens: the branch moves, or the agent edits a
    /// file, and the cached prefix must survive it.
    #[test]
    fn a_branch_change_leaves_the_cached_half_untouched() {
        let before_repo = dirty_repo("main");
        let after_repo = dirty_repo("feature/caching");
        let before = system(
            &agent(),
            &[],
            &env_with(&before_repo),
            &[],
            &crate::identity::Identity::anonymous(),
        );
        let after = system(
            &agent(),
            &[],
            &env_with(&after_repo),
            &[],
            &crate::identity::Identity::anonymous(),
        );

        assert_eq!(before.stable, after.stable, "a branch change invalidated the cached prefix");
        assert_ne!(before.volatile, after.volatile, "the change is not reported anywhere");
    }

    #[test]
    fn the_split_is_stable_across_identical_input() {
        let repo = dirty_repo("main");
        let first =
            system(&agent(), &[], &env_with(&repo), &[], &crate::identity::Identity::anonymous());
        let second =
            system(&agent(), &[], &env_with(&repo), &[], &crate::identity::Identity::anonymous());
        assert_eq!(first, second, "the same inputs produced two different prompts");
    }

    /// `text()` is what a provider that takes one string sees, and it must be the
    /// same prompt the split describes — just undivided.
    #[test]
    fn the_whole_prompt_still_reads_in_order() {
        let repo = dirty_repo("main");
        let sections =
            system(&agent(), &[], &env_with(&repo), &[], &crate::identity::Identity::anonymous());
        assert_eq!(sections.text(), format!("{}{}", sections.stable, sections.volatile));
        let whole = sections.text();
        let harness_at = whole.find("# Harness").expect("harness rules");
        let environment_at = whole.find("# Environment").expect("environment facts");
        assert!(
            harness_at < environment_at,
            "the environment must come after the rules it qualifies"
        );
    }

    #[test]
    fn instruction_files_are_embedded() {
        let instructions = vec![Instruction {
            path: std::path::PathBuf::from("/x/AGENTS.md"),
            content: "Use tabs.".to_string(),
            name: "AGENTS.md".to_string(),
        }];
        let env = Environment {
            cwd: Path::new("/x"),
            workspace_root: Path::new("/x"),
            platform: "linux",
            date: "2026-10-11".to_string(),
            username: None,
            git: None,
            instructions: &instructions,
            agents: &[],
        };
        let prompt = system(&agent(), &[], &env, &[], &crate::identity::Identity::anonymous());
        assert!(prompt.text().contains("<instruction path=\"/x/AGENTS.md\">"));
        assert!(prompt.text().contains("Use tabs."));
        assert!(prompt.text().contains("</instruction>"));
    }
}
