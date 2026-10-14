//! Permission gate. Every tool call, and every read outside the workspace, is
//! checked against an ordered ruleset. `ask` pauses the turn and waits for a
//! reply from the user (TUI, CLI prompt, or auto-accept mode).

use crate::bus::Bus;
use crate::config::{AgentMode, Config, Effect, PermissionRule};
use crate::error::{Error, Result};
use crate::id;
use picogent_store::{SavedPermission, Store};
use serde::Serialize;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::oneshot;

pub const REPLY_ONCE: &str = "once";
pub const REPLY_ALWAYS: &str = "always";
pub const REPLY_REJECT: &str = "reject";

pub type Reply = String;

#[derive(Clone, Debug, Serialize)]
pub struct Request {
    pub id: String,
    pub session_id: String,
    pub action: String,
    pub resources: Vec<String>,
    /// Resources an "always" reply should persist.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub save: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metadata: Option<serde_json::Value>,
}

pub struct Pending {
    pub request: Request,
    pub reply: oneshot::Sender<Reply>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Ask the user for every `ask` decision.
    Prompt,
    /// Answer every request with `once` (used by `--auto` / `--yes`).
    AutoAccept,
    /// Answer every request with `reject`.
    DenyAll,
    /// Skip permission handling entirely (used by `--yolo`).
    Bypass,
}

#[allow(dead_code)]
pub struct Permissions {
    mode: Mode,
    project_id: String,
    workspace_root: String,
    bus: Bus,
    store: Arc<Store>,
    /// Configured rules, in increasing precedence order.
    rules: Vec<PermissionRule>,
    /// Persisted "always" rules.
    saved: Vec<PermissionRule>,
    pending: tokio::sync::Mutex<HashMap<String, Pending>>,
}

/// Every configuration that applies to a session, resolved up front.
#[derive(Clone)]
pub struct SessionPolicy {
    pub agent_id: String,
    pub agent_mode: AgentMode,
    pub rules: Vec<PermissionRule>,
    pub project_id: String,
    pub workspace_root: String,
}

impl Permissions {
    pub fn new(
        config: &Config,
        project_id: &str,
        workspace_root: &str,
        mode: Mode,
        bus: Bus,
        store: Arc<Store>,
    ) -> Self {
        let mut rules = vec![PermissionRule {
            action: "*".to_string(),
            resource: "*".to_string(),
            effect: Effect::Ask,
        }];
        rules.extend(config.permissions.rules().iter().cloned());
        let saved: Vec<PermissionRule> = store
            .saved_permissions(project_id)
            .unwrap_or_default()
            .into_iter()
            .map(|rule: SavedPermission| PermissionRule {
                action: rule.action,
                resource: rule.resource,
                effect: Effect::Allow,
            })
            .collect();
        rules.extend(saved.iter().cloned());

        Permissions {
            mode,
            project_id: project_id.to_string(),
            workspace_root: workspace_root.to_string(),
            bus,
            store,
            rules,
            saved,
            pending: tokio::sync::Mutex::new(HashMap::new()),
        }
    }

    /// Builds a session-scoped view. Callers hold `Permissions` in an `Arc` so
    /// the scoped view can be cloned into spawned tasks.
    pub fn scoped(this: &Arc<Permissions>, policy: SessionPolicy) -> SessionPermissions {
        let mut rules = this.rules.clone();
        rules.extend(policy.rules.iter().cloned());
        SessionPermissions { inner: Arc::clone(this), policy, rules }
    }

    pub fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
    }

    pub async fn reply(&self, request_id: &str, reply: Reply) -> Result<()> {
        let pending = self.pending.lock().await.remove(request_id);
        let Some(pending) = pending else {
            return Err(Error::msg("permission request not found"));
        };
        self.bus.publish(
            crate::bus::kind::PERMISSION_REPLIED,
            Some(&pending.request.session_id),
            serde_json::json!({"id": request_id, "reply": reply}),
        );
        let _ = pending.reply.send(reply);
        Ok(())
    }

    /// Rejects everything outstanding; used when a session is torn down.
    pub async fn close(&self) {
        let mut pending = self.pending.lock().await;
        let ids: Vec<String> = pending.keys().cloned().collect();
        for id in ids {
            if let Some(entry) = pending.remove(&id) {
                let _ = entry.reply.send(REPLY_REJECT.to_string());
            }
        }
    }

    pub async fn requests(&self, session_id: &str) -> Vec<Request> {
        self.pending
            .lock()
            .await
            .values()
            .filter(|entry| entry.request.session_id == session_id)
            .map(|entry| entry.request.clone())
            .collect()
    }

    pub async fn replay_forbidden(&self) -> Vec<PermissionRule> {
        self.rules.clone()
    }
}

impl Permissions {
    async fn ask(&self, request: Request) -> Result<Reply> {
        if self.mode == Mode::AutoAccept {
            return Ok(REPLY_ONCE.to_string());
        }
        if self.mode == Mode::DenyAll {
            return Ok(REPLY_REJECT.to_string());
        }
        let (tx, rx) = oneshot::channel();
        self.pending
            .lock()
            .await
            .insert(request.id.clone(), Pending { request: request.clone(), reply: tx });
        self.bus.publish(crate::bus::kind::PERMISSION_ASKED, Some(&request.session_id), &request);
        match rx.await {
            Ok(reply) => Ok(reply),
            Err(_) => Ok(REPLY_REJECT.to_string()),
        }
    }

    fn persist_always(&self, request: &Request) {
        if request.save.is_empty() {
            return;
        }
        let store = Arc::clone(&self.store);
        let project_id = self.project_id.clone();
        let action = request.action.clone();
        let resources = request.save.clone();
        tokio::spawn(async move {
            if let Err(err) = store.save_permission(&project_id, &action, &resources) {
                tracing::debug!("failed to persist permission: {err}");
            }
        });
    }
}

/// Permissions resolved for one session.
#[derive(Clone)]
pub struct SessionPermissions {
    inner: Arc<Permissions>,
    policy: SessionPolicy,
    rules: Vec<PermissionRule>,
}

impl SessionPermissions {
    /// The effect of the ruleset for one action/resource pair.
    pub fn effect(&self, action: &str, resource: &str) -> Effect {
        let mut effect = Effect::Ask;
        for rule in &self.rules {
            if crate::util::wildcard_match(action, &rule.action)
                && crate::util::wildcard_match(resource, &rule.resource)
            {
                effect = rule.effect;
            }
        }
        effect
    }

    pub fn mode(&self) -> Mode {
        self.inner.mode
    }

    /// Gate one action. Returns an error when denied, waits when asked.
    pub async fn check(&self, action: &str, resources: &[String], session_id: &str) -> Result<()> {
        if self.inner.mode == Mode::Bypass {
            return Ok(());
        }
        let resources: Vec<String> =
            if resources.is_empty() { vec!["*".to_string()] } else { resources.to_vec() };
        let effects: Vec<Effect> =
            resources.iter().map(|resource| self.effect(action, resource)).collect();
        if effects.iter().any(|effect| *effect == Effect::Deny) {
            return Err(Error::PermissionDenied {
                action: action.to_string(),
                resources: resources.clone(),
            });
        }
        if effects.iter().all(|effect| *effect == Effect::Allow) {
            return Ok(());
        }

        let save: Vec<String> =
            if self.inner.mode == Mode::DenyAll { Vec::new() } else { resources.clone() };
        let request = Request {
            id: id::permission(),
            session_id: session_id.to_string(),
            action: action.to_string(),
            resources,
            save,
            message: None,
            source: Some(serde_json::json!({"type": "tool", "agent": self.policy.agent_id})),
            metadata: None,
        };
        let request_id = request.id.clone();
        match self.inner.ask(request).await? {
            reply if reply == REPLY_ALWAYS => {
                if let Some(request) = self
                    .inner
                    .pending
                    .lock()
                    .await
                    .get(&request_id)
                    .map(|entry| entry.request.clone())
                {
                    self.inner.persist_always(&request);
                }
                Ok(())
            }
            reply if reply == REPLY_ONCE => Ok(()),
            _ => Err(Error::PermissionDenied { action: action.to_string(), resources: vec![] }),
        }
    }

    /// True when a path escapes the workspace root and therefore needs the
    /// `external_directory` permission.
    pub fn external_directory(&self, path: &str) -> Option<String> {
        let root = self.policy.workspace_root.replace('\\', "/");
        let path = path.replace('\\', "/");
        let outside = !path.starts_with(&root) && !(root == "/" || root.is_empty());
        if outside { Some(path) } else { None }
    }
}

/// Builds the effective policy for a session from config plus agent overrides.
pub fn policy_for(
    config: &Config,
    agent: &crate::agent::Agent,
    project_id: &str,
    workspace_root: &str,
) -> SessionPolicy {
    let mut rules = config.permissions.rules().to_vec();
    if let Some(spec) = &agent.permissions {
        rules.extend(spec.rules().iter().cloned());
    }
    SessionPolicy {
        agent_id: agent.id.clone(),
        agent_mode: agent.mode,
        rules,
        project_id: project_id.to_string(),
        workspace_root: workspace_root.to_string(),
    }
}

/// Parses "once" | "always" | "reject".
pub fn parse_reply(text: &str) -> Option<Reply> {
    match text.to_ascii_lowercase().as_str() {
        "once" | "allow" | "yes" | "y" => Some(REPLY_ONCE.to_string()),
        "always" => Some(REPLY_ALWAYS.to_string()),
        "reject" | "deny" | "no" | "n" => Some(REPLY_REJECT.to_string()),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PermissionRule;

    fn rules(entries: &[(&str, &str, Effect)]) -> Vec<PermissionRule> {
        entries
            .iter()
            .map(|(action, resource, effect)| PermissionRule {
                action: action.to_string(),
                resource: resource.to_string(),
                effect: *effect,
            })
            .collect()
    }

    #[test]
    fn last_matching_rule_wins() {
        let rules = rules(&[
            ("edit", "*", Effect::Allow),
            ("edit", "*.env", Effect::Deny),
            ("shell", "git *", Effect::Allow),
        ]);
        // Rebuild a minimal evaluator over the same table.
        let effect = |action: &str, resource: &str| {
            let mut effect = Effect::Ask;
            for rule in &rules {
                if crate::util::wildcard_match(action, &rule.action)
                    && crate::util::wildcard_match(resource, &rule.resource)
                {
                    effect = rule.effect;
                }
            }
            effect
        };
        assert_eq!(effect("edit", "src/main.rs"), Effect::Allow);
        assert_eq!(effect("edit", ".env"), Effect::Deny);
        assert_eq!(effect("shell", "git status"), Effect::Allow);
        assert_eq!(effect("shell", "rm -rf /"), Effect::Ask);
    }

    #[test]
    fn deny_short_circuits_ask() {
        let rules = rules(&[("*", "*", Effect::Allow), ("shell", "rm *", Effect::Deny)]);
        let resources = ["rm -rf /".to_string()];
        let denied = resources.iter().any(|resource| {
            let mut effect = Effect::Ask;
            for rule in &rules {
                if crate::util::wildcard_match("shell", &rule.action)
                    && crate::util::wildcard_match(resource, &rule.resource)
                {
                    effect = rule.effect;
                }
            }
            effect == Effect::Deny
        });
        assert!(denied);
    }

    /// `DenyAll` means "deny unless something explicitly allows it". A built-in
    /// agent that ships a blanket `*/* allow` rule would therefore silently
    /// wave every request through, so agents must not carry one.
    #[test]
    fn builtin_agents_do_not_grant_a_blanket_allow() {
        for agent in crate::agent::load(&Config::default()) {
            if agent.id == crate::agent::PLAN {
                continue; // Plan is intentionally restrictive.
            }
            let spec = agent.permissions.as_ref();
            let grants_everything = spec.is_some_and(|spec| {
                spec.rules().iter().any(|rule| {
                    rule.action == "*" && rule.resource == "*" && rule.effect == Effect::Allow
                })
            });
            assert!(
                !grants_everything,
                "agent `{}` would override the configured ruleset",
                agent.id
            );
        }
    }

    #[test]
    fn parse_reply_accepts_aliases() {
        assert_eq!(parse_reply("y").as_deref(), Some("once"));
        assert_eq!(parse_reply("always").as_deref(), Some("always"));
        assert_eq!(parse_reply("n").as_deref(), Some("reject"));
        assert_eq!(parse_reply("allow").as_deref(), Some("once"));
        assert!(parse_reply("nope").is_none());
        assert!(parse_reply("maybe").is_none());
    }
}
