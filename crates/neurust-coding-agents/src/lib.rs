//! Reusable coding roles for hosts built with Neurust.
//!
//! This optional crate provides ordinary [`AgentConfig`] values. It does not
//! change Neurust's defaults, register tools, or make assumptions about a
//! host's storage, UI, or sandbox. Hosts can use [`install`] as-is or take
//! [`profiles`] and customize the roles before adding them to their config.

use neurust_core::config::{
    AgentConfig, AgentMode, Config, Effect, PermissionRule, PermissionSpec,
};

/// ID of the primary software-development agent supplied by this crate.
pub const CODING_AGENT_ID: &str = "coding";
/// ID of the planning-focused primary agent supplied by this crate.
pub const PLANNING_AGENT_ID: &str = "planning";
/// ID of the review-focused subagent supplied by this crate.
pub const REVIEW_AGENT_ID: &str = "review";

const CODING_PROMPT: &str = "You are a software development agent. Understand the request and the relevant code before making changes. Implement the requested behavior, preserve existing conventions, and verify the result with focused checks. Explain important tradeoffs and report validation honestly.";

const PLANNING_PROMPT: &str = "You are a software planning agent. Inspect the relevant code and turn the request into a concise, ordered implementation plan. Identify files, risks, assumptions, and verification steps. Do not modify files or run commands that change state.";

const REVIEW_PROMPT: &str = "You are a code review agent. Inspect the proposed changes for concrete correctness, security, and regression risks. Report findings first, ordered by severity, with precise file and location references. Do not modify files.";

/// Returns the generic development roles as Neurust configuration entries.
///
/// The returned values are ordinary configuration and can be changed by the
/// host before installation. Planning and review roles deny common stateful
/// toolbox actions. Hosts with additional tools must configure those tools'
/// permissions separately.
#[must_use]
pub fn profiles() -> Vec<(&'static str, AgentConfig)> {
    vec![
        (
            CODING_AGENT_ID,
            AgentConfig {
                description: Some("General software development agent.".into()),
                mode: Some(AgentMode::Primary),
                system: Some(CODING_PROMPT.into()),
                ..AgentConfig::default()
            },
        ),
        (
            PLANNING_AGENT_ID,
            AgentConfig {
                description: Some("Planning-focused software agent.".into()),
                mode: Some(AgentMode::Primary),
                system: Some(PLANNING_PROMPT.into()),
                permissions: Some(deny_stateful_toolbox_actions()),
                ..AgentConfig::default()
            },
        ),
        (
            REVIEW_AGENT_ID,
            AgentConfig {
                description: Some("Review-focused code review subagent.".into()),
                mode: Some(AgentMode::Subagent),
                system: Some(REVIEW_PROMPT.into()),
                permissions: Some(deny_stateful_toolbox_actions()),
                ..AgentConfig::default()
            },
        ),
    ]
}

/// Adds this crate's profiles where the host has not already configured them.
///
/// Existing entries, including entries explicitly disabled by the host, are
/// preserved. Missing defaults are set to `coding` and `review`; configured
/// defaults are never replaced. This function does not load files or persist
/// the resulting configuration.
pub fn install(config: &mut Config) {
    for (id, profile) in profiles() {
        let profile = match config.agent.remove(id) {
            Some(overrides) => profile.with_overrides(overrides),
            None => profile,
        };
        config.agent.insert(id.to_owned(), profile);
    }
    if config.default_agent.is_none() {
        config.default_agent = Some(CODING_AGENT_ID.to_owned());
    }
    if config.default_subagent.is_none() {
        config.default_subagent = Some(REVIEW_AGENT_ID.to_owned());
    }
}

fn deny_stateful_toolbox_actions() -> PermissionSpec {
    PermissionSpec(
        ["write", "edit", "patch", "shell", "task", "sandbox"]
            .into_iter()
            .map(|action| PermissionRule {
                action: action.into(),
                resource: "*".into(),
                effect: Effect::Deny,
            })
            .collect(),
    )
}

/// Build a host config containing the default roles supplied by this crate.
#[must_use]
pub fn default_config() -> Config {
    let mut config = Config::default();
    install(&mut config);
    config
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installs_general_coding_roles_and_selects_defaults() {
        let config = default_config();

        assert_eq!(config.default_agent.as_deref(), Some(CODING_AGENT_ID));
        assert_eq!(config.default_subagent.as_deref(), Some(REVIEW_AGENT_ID));
        assert_eq!(
            config.agent.get(CODING_AGENT_ID).and_then(|agent| agent.mode),
            Some(AgentMode::Primary)
        );
        assert_eq!(
            config.agent.get(REVIEW_AGENT_ID).and_then(|agent| agent.mode),
            Some(AgentMode::Subagent)
        );
        let loaded = neurust_core::agent::load(&config);
        assert_eq!(neurust_core::agent::default_id(&config, &loaded), CODING_AGENT_ID);
        assert_eq!(
            neurust_core::agent::default_subagent_id(&config, &loaded).as_deref(),
            Some(REVIEW_AGENT_ID)
        );
    }

    #[test]
    fn planning_and_review_roles_deny_common_stateful_tools() {
        let config = default_config();

        for id in [PLANNING_AGENT_ID, REVIEW_AGENT_ID] {
            assert!(config.agent[id].permissions.as_ref().is_some_and(|permissions| {
                ["write", "edit", "patch", "shell", "task", "sandbox"].iter().all(|action| {
                    permissions.rules().iter().any(|rule| {
                        rule.action == *action
                            && rule.resource == "*"
                            && rule.effect == Effect::Deny
                    })
                })
            }));
        }
    }

    #[test]
    fn installation_preserves_host_entries_and_defaults() {
        let mut config = Config {
            default_agent: Some("host_agent".into()),
            default_subagent: Some("host_subagent".into()),
            ..Config::default()
        };
        config.agent.insert(
            CODING_AGENT_ID.into(),
            AgentConfig { description: Some("host override".into()), ..AgentConfig::default() },
        );
        config.agent.insert(
            PLANNING_AGENT_ID.into(),
            AgentConfig { disabled: true, ..AgentConfig::default() },
        );

        install(&mut config);

        assert_eq!(config.default_agent.as_deref(), Some("host_agent"));
        assert_eq!(config.default_subagent.as_deref(), Some("host_subagent"));
        assert_eq!(config.agent[CODING_AGENT_ID].description.as_deref(), Some("host override"));
        assert_eq!(config.agent[CODING_AGENT_ID].system.as_deref(), Some(CODING_PROMPT));
        assert!(config.agent[PLANNING_AGENT_ID].disabled);
        assert_eq!(config.agent[PLANNING_AGENT_ID].system.as_deref(), Some(PLANNING_PROMPT));
        assert!(config.agent.contains_key(REVIEW_AGENT_ID));
    }
}
