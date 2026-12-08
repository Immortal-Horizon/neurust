//! Agents: the built-in set, plus agents defined in markdown files and in the
//! `agent` section of the configuration.

use crate::config::{AgentConfig, AgentMode, Config, PermissionSpec};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const BUILD: &str = "build";
pub const PLAN: &str = "plan";
pub const GENERAL: &str = "general";

const AGENT_DIRS: &[&str] = &["agent", "agents", "mode", "modes"];

#[derive(Clone, Debug, Serialize)]
pub struct Agent {
    pub id: String,
    pub name: String,
    pub model: Option<String>,
    pub description: Option<String>,
    pub mode: AgentMode,
    pub hidden: bool,
    pub color: Option<String>,
    pub steps: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub system: Option<String>,
    pub permissions: Option<PermissionSpec>,
    pub tools: HashMap<String, bool>,
    pub builtin: bool,
    pub source: Option<PathBuf>,
}

impl Agent {
    #[must_use]
    pub fn is_selectable(&self) -> bool {
        self.mode != AgentMode::Subagent && !self.hidden
    }

    #[must_use]
    pub fn label(&self) -> String {
        self.name.clone()
    }

    /// Minimal agent used when configuration is unavailable.
    #[must_use]
    pub fn fallback() -> Self {
        Agent {
            id: BUILD.to_string(),
            name: "Build".to_string(),
            model: None,
            description: None,
            mode: AgentMode::Primary,
            hidden: false,
            color: None,
            steps: None,
            temperature: None,
            top_p: None,
            reasoning_effort: None,
            system: None,
            permissions: None,
            tools: HashMap::new(),
            builtin: true,
            source: None,
        }
    }
}

/// Collects every agent that applies, in increasing precedence order:
/// built-ins, TOML configuration, then markdown files.
#[must_use]
pub fn load(config: &Config, identity: &crate::identity::Identity) -> Vec<Agent> {
    let mut agents: Vec<Agent> = builtins(identity);
    let mut index: HashMap<String, usize> =
        agents.iter().enumerate().map(|(i, a)| (a.id.clone(), i)).collect();

    for (id, item) in &config.agent {
        if item.disabled {
            if let Some(position) = index.get(id).copied() {
                agents.remove(position);
                index = agents.iter().enumerate().map(|(i, a)| (a.id.clone(), i)).collect();
            }
            continue;
        }
        apply(&mut agents, &mut index, id, item, None);
    }

    for dir in &config.dirs {
        for name in AGENT_DIRS {
            let root = dir.join(name);
            if !root.is_dir() {
                continue;
            }
            let mut files = Vec::new();
            collect_markdown(&root, &mut files);
            files.sort();
            for file in files {
                let text = match crate::config::markdown::read_document(&file) {
                    Ok(text) => text,
                    Err(error) => {
                        tracing::warn!(path = %file.display(), %error, "ignoring unreadable agent document");
                        continue;
                    }
                };
                let parsed = crate::config::markdown::parse_toml(&text);
                let item = match decode(&parsed.data) {
                    Ok(item) => item,
                    Err(error) => {
                        tracing::warn!(path = %file.display(), %error, "ignoring agent with invalid frontmatter");
                        continue;
                    }
                };
                let id = file
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().to_string())
                    .unwrap_or_else(|| "agent".to_string());
                if item.disabled {
                    if let Some(position) = index.get(&id).copied() {
                        agents.remove(position);
                        index = agents.iter().enumerate().map(|(i, a)| (a.id.clone(), i)).collect();
                    }
                    continue;
                }
                let mut merged = item;
                if merged.system.is_none() && !parsed.body.is_empty() {
                    merged.system = Some(parsed.body);
                }
                apply(&mut agents, &mut index, &id, &merged, Some(file));
            }
        }
    }

    agents.sort_by(|a, b| a.id.cmp(&b.id));
    agents
}

fn decode(data: &crate::config::markdown::FrontmatterData) -> Result<AgentConfig, String> {
    data.deserialize()
}

fn apply(
    agents: &mut Vec<Agent>,
    index: &mut HashMap<String, usize>,
    id: &str,
    item: &AgentConfig,
    source: Option<PathBuf>,
) {
    let entry = match index.get(id).copied() {
        Some(position) => &mut agents[position],
        None => {
            agents.push(Agent {
                id: id.to_string(),
                name: title_case(id),
                model: None,
                description: None,
                mode: AgentMode::Primary,
                hidden: false,
                color: None,
                steps: None,
                temperature: None,
                top_p: None,
                reasoning_effort: None,
                system: None,
                permissions: None,
                tools: HashMap::new(),
                builtin: false,
                source: None,
            });
            let position = agents.len() - 1;
            index.insert(id.to_string(), position);
            &mut agents[position]
        }
    };

    if let Some(model) = &item.model {
        entry.model = Some(model.clone());
    }
    if let Some(description) = &item.description {
        entry.description = Some(description.clone());
    }
    if let Some(mode) = item.mode {
        entry.mode = mode;
    }
    entry.hidden = item.hidden;
    if let Some(color) = &item.color {
        entry.color = Some(color.clone());
    }
    if let Some(steps) = item.steps {
        entry.steps = Some(steps);
    }
    entry.temperature = item.temperature.or(entry.temperature);
    entry.top_p = item.top_p.or(entry.top_p);
    if let Some(effort) = &item.reasoning_effort {
        entry.reasoning_effort = Some(effort.clone());
    }
    if let Some(system) = &item.system {
        entry.system = Some(system.clone());
    }
    if item.permissions.is_some() {
        entry.permissions = item.permissions.clone();
    }
    for (tool, enabled) in &item.tools {
        entry.tools.insert(tool.clone(), *enabled);
    }
    if source.is_some() {
        entry.builtin = false;
        entry.source = source;
    }
}

#[must_use]
pub fn get<'a>(agents: &'a [Agent], id: &str) -> Option<&'a Agent> {
    agents.iter().find(|agent| agent.id == id)
}

#[must_use]
pub fn default_id(config: &Config, agents: &[Agent]) -> String {
    if let Some(id) = &config.default_agent
        && get(agents, id).is_some_and(|agent| agent.is_selectable())
    {
        return id.clone();
    }
    if get(agents, BUILD).is_some_and(|agent| agent.is_selectable()) {
        return BUILD.to_string();
    }
    agents
        .iter()
        .find(|agent| agent.is_selectable())
        .map(|agent| agent.id.clone())
        .unwrap_or_else(|| BUILD.to_string())
}

fn collect_markdown(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut paths: Vec<PathBuf> =
        entries.filter_map(Result::ok).map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            collect_markdown(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "md") {
            out.push(path);
        }
    }
}

fn title_case(id: &str) -> String {
    let mut chars = id.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

#[must_use]
pub fn builtins(identity: &crate::identity::Identity) -> Vec<Agent> {
    vec![
        Agent {
            id: BUILD.to_string(),
            name: "Build".to_string(),
            model: None,
            description: Some("The default agent. Executes tools based on configured permissions.".to_string()),
            mode: AgentMode::Primary,
            hidden: false,
            color: None,
            steps: None,
            temperature: None,
            top_p: None,
            reasoning_effort: None,
            system: None,
            // No rules of its own: the configured ruleset governs, and `ask`
            // (the default) prompts the user.
            permissions: None,
            tools: HashMap::new(),
            builtin: true,
            source: None,
        },
        Agent {
            id: PLAN.to_string(),
            name: "Plan".to_string(),
            model: None,
            description: Some(
                "Read-only agent for exploring the codebase and planning work before implementation.".to_string(),
            ),
            mode: AgentMode::Primary,
            hidden: false,
            color: None,
            steps: None,
            temperature: None,
            top_p: None,
            reasoning_effort: None,
            system: Some(PLAN_PROMPT.to_string()),
            permissions: Some(PermissionSpec(vec![
                crate::config::PermissionRule {
                    action: "edit".to_string(),
                    resource: "*".to_string(),
                    effect: crate::config::Effect::Deny,
                },
                crate::config::PermissionRule {
                    action: "edit".to_string(),
                    resource: format!(
                        "{}*",
                        identity.paths().config_dir.join("plan").join("").to_string_lossy()
                    ),
                    effect: crate::config::Effect::Allow,
                },
            ])),
            tools: HashMap::new(),
            builtin: true,
            source: None,
        },
        Agent {
            id: GENERAL.to_string(),
            name: "General".to_string(),
            model: None,
            description: Some(
                "General-purpose agent for researching complex questions and executing multi-step tasks."
                    .to_string(),
            ),
            mode: AgentMode::Subagent,
            hidden: false,
            color: None,
            steps: None,
            temperature: None,
            top_p: None,
            reasoning_effort: None,
            system: None,
            permissions: None,
            tools: HashMap::new(),
            builtin: true,
            source: None,
        },
    ]
}

const PLAN_PROMPT: &str = r#"You are the planning agent. You are read-only: you may inspect the codebase, run read-only commands and think out loud, but you must not create, modify or delete any file.

Your job is to turn the user's request into a concrete, actionable plan.

- Investigate before answering; quote real file paths and line numbers.
- Present the plan as a short numbered list of steps, each naming the files it touches.
- Call out risks, unknowns and decisions the user needs to make.
- Do not write code or make edits; hand implementation back to the user.
- When the user asks you to implement, explain that they should switch to the build agent."#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtins_are_present_and_selectable() {
        let agents = builtins(&crate::identity::Identity::anonymous());
        assert_eq!(agents.len(), 3);
        assert!(
            agents.iter().all(|agent| agent.is_selectable() || agent.mode == AgentMode::Subagent)
        );
        assert!(get(&agents, BUILD).is_some());
    }

    #[test]
    fn plan_agent_denies_edits() {
        let agents = builtins(&crate::identity::Identity::anonymous());
        let plan = get(&agents, PLAN).unwrap();
        let rules = plan.permissions.as_ref().unwrap().rules();
        assert!(
            rules
                .iter()
                .any(|rule| rule.action == "edit" && rule.effect == crate::config::Effect::Deny)
        );
    }

    #[test]
    fn config_overrides_builtins() {
        let mut config = Config::default();
        config.agent.insert(
            BUILD.to_string(),
            AgentConfig { model: Some("openai/gpt-5".to_string()), ..Default::default() },
        );
        let agents = load(&config, &crate::identity::Identity::anonymous());
        assert_eq!(get(&agents, BUILD).unwrap().model.as_deref(), Some("openai/gpt-5"));
    }

    #[test]
    fn markdown_agents_add_and_override() {
        let dir = tempfile::tempdir().unwrap();
        let agent_dir = dir.path().join("agent");
        std::fs::create_dir_all(&agent_dir).unwrap();
        std::fs::write(
            agent_dir.join("reviewer.md"),
            "+++\nmodel = 'anthropic/claude-sonnet-4-6'\nmode = 'subagent'\n+++\nYou review code.\n",
        )
        .unwrap();
        let config = Config { dirs: vec![dir.path().to_path_buf()], ..Config::default() };
        let agents = load(&config, &crate::identity::Identity::anonymous());
        let reviewer = agents.iter().find(|agent| agent.id == "reviewer").unwrap();
        assert_eq!(reviewer.mode, AgentMode::Subagent);
        assert_eq!(reviewer.system.as_deref(), Some("You review code."));
        assert_eq!(reviewer.name, "Reviewer");
    }
}
