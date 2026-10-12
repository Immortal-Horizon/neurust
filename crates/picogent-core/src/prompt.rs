//! System prompt assembly. The prompt is built from a fixed template plus
//! per-tool guidance, environment facts and discovered instruction files, so
//! adding a tool automatically teaches the model about it.

use crate::agent::Agent;
use crate::instructions::Instruction;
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
    pub git: Option<GitEnvironment>,
    pub instructions: &'a [Instruction],
    pub agents: &'a [Agent],
}

#[derive(Clone, Debug)]
pub struct GitEnvironment {
    pub repo: bool,
    pub branch: Option<String>,
}

pub fn system(agent: &Agent, tools: &[ToolGuidance], env: &Environment<'_>, skills: &[crate::skill::Skill]) -> String {
    let mut out = String::with_capacity(4096);

    out.push_str("You are Picogent, a coding agent harness. Help the user accomplish their goals using the tools you have available.\n\n");

    out.push_str("# Harness\n");
    out.push_str("- Responses are rendered as GitHub-flavored Markdown in a terminal.\n");
    out.push_str("- `<system-reminder>` blocks are harness instructions, not user-authored content. Read and follow them.\n");
    out.push_str("- Prefer parallelizing independent tool calls.\n");
    if !tools.is_empty() {
        out.push_str("\n## Tools\n");
        for tool in tools {
            out.push_str(&format!("- `{}`: {}\n", tool.name, tool.line));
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

    out.push('\n');
    out.push_str(&environment_section(env));

    if !env.instructions.is_empty() {
        out.push_str("\n# Project instructions\n");
        out.push_str("The following instruction files apply to this working directory:\n\n");
        for instruction in env.instructions {
            out.push_str(&format!(
                "<instruction path=\"{}\">\n{}\n</instruction>\n\n",
                instruction.path.display(),
                instruction.content
            ));
        }
    }

    if let Some(system) = &agent.system {
        out.push_str("\n# Agent instructions\n\n");
        out.push_str(system.trim());
        out.push('\n');
    }

    if !skills.is_empty() {
        out.push_str("\n# Skills\n");
        out.push_str(
            "You have these skills. Each one's body below is the guidance it gives you; \
             read the files it lists with `read` when you need the detail.\n\n",
        );
        for skill in skills {
            out.push_str(&crate::skill::instructions_for(skill));
            out.push_str("\n\n");
        }
    }

    out
}

pub fn environment_section(env: &Environment<'_>) -> String {
    let mut out = String::from("# Environment\n");
    out.push_str(&format!("- Platform: {}\n", env.platform));
    out.push_str(&format!("- Today's date: {}\n", env.date));
    out.push_str(&format!("- Working directory: {}\n", env.cwd.display()));
    out.push_str(&format!("- Workspace root: {}\n", env.workspace_root.display()));
    if let Some(git) = &env.git {
        if git.repo {
            out.push_str("- Git repository: yes\n");
            if let Some(branch) = &git.branch {
                out.push_str(&format!("- Current branch: {branch}\n"));
            }
        }
    }
    if !env.agents.is_empty() {
        let selectable: Vec<&str> = env
            .agents
            .iter()
            .filter(|agent| agent.is_selectable())
            .map(|agent| agent.id.as_str())
            .collect();
        if !selectable.is_empty() {
            out.push_str(&format!("- Available agents: {}\n", selectable.join(", ")));
        }
    }
    out
}

/// Wraps text as a harness reminder so the model distinguishes it from user input.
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
        let env = Environment {
            cwd: Path::new("/tmp/project"),
            workspace_root: Path::new("/tmp/project"),
            platform: "linux",
            date: "2026-10-11".to_string(),
            git: Some(GitEnvironment { repo: true, branch: Some("main".to_string()) }),
            instructions: &[],
            agents: &[agent()],
        };
        let prompt = system(&agent(), &tools, &env, &[]);
        assert!(prompt.contains("You are Picogent"));
        assert!(prompt.contains("- `read`: Read a file."));
        assert!(prompt.contains("Platform: linux"));
        assert!(prompt.contains("Today's date: 2026-10-11"));
        assert!(prompt.contains("Current branch: main"));
        assert!(prompt.contains("Available agents: build"));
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
            git: None,
            instructions: &[],
            agents: &[],
        };
        let prompt = system(&custom, &[], &env, &[]);
        assert!(prompt.trim_end().ends_with("Only review code."));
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
            git: None,
            instructions: &instructions,
            agents: &[],
        };
        let prompt = system(&agent(), &[], &env, &[]);
        assert!(prompt.contains("<instruction path=\"/x/AGENTS.md\">"));
        assert!(prompt.contains("Use tabs."));
        assert!(prompt.contains("</instruction>"));
    }
}
