//! Permission gate. Every tool call, and every read outside the workspace, is
//! checked against an ordered ruleset. `ask` pauses the turn and waits for a
//! reply from the user (TUI, CLI prompt, or auto-accept mode).

use crate::bus::Bus;
use crate::config::{AgentMode, Config, Effect, PermissionRule};
use crate::error::{Error, Result};
use crate::id;
use crate::log::PermissionStore;
use crate::model::SavedPermission;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use tokio::sync::oneshot;

pub const REPLY_ONCE: &str = "once";
pub const REPLY_ALWAYS: &str = "always";
pub const REPLY_REJECT: &str = "reject";
/// Schema identifier for non-secret host context attached to permission
/// requests. The permission engine transports this value without interpreting
/// host-specific fields.
pub const PERMISSION_REQUEST_METADATA_SCHEMA: &str = "neurust.permission-boundary.v1";

/// The permission action for touching a path outside the workspace.
///
/// Its own action rather than a resource pattern on `read`/`write`/`edit`,
/// because "this file is outside the project" is a different question from "may
/// I edit this file", and a user who allows edits under `src/**` has not
/// thereby agreed to edits under `/etc`.
pub const ACTION_EXTERNAL_DIRECTORY: &str = "external_directory";
pub const ACTION_EXTERNAL_INSTRUCTION: &str = "external_instruction";

/// The separate approval required before writing through a workspace hard link.
pub const ACTION_HARDLINK_WRITE: &str = "workspace_hardlink_write";

/// The separate approval required to read a likely credential file in a workspace.
pub const ACTION_SENSITIVE_WORKSPACE_READ: &str = "sensitive_workspace_read";

pub type Reply = String;

/// Host policy hook for adjusting a matching permission rule.
///
/// The engine owns rule ordering and matching. A host can add domain-specific
/// constraints without teaching Neurust about that host's tools or syntax.
pub trait RuleEffectPolicy: Send + Sync {
    /// Returns the effect this host assigns to one already-matched rule.
    fn effect_for_rule(&self, action: &str, resource: &str, rule: &PermissionRule) -> Effect;
}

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

/// One tool name and the resources that an unattended policy permits it to use.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ToolResourceGrant {
    pub name: String,
    pub resources: Vec<String>,
    /// Structured command patterns for tools that launch executables.
    /// Argument patterns match one argv element each, and the count must match
    /// exactly so a grant cannot acquire additional flags through a wildcard.
    #[serde(default)]
    pub commands: Vec<CommandGrant>,
    /// Hard memory ceiling for one supervised worker call.
    pub memory_bytes: u64,
    /// Hard process-count ceiling for one supervised worker call.
    pub process_count: u32,
    /// Explicit unattended approval to read common secret files with this tool.
    #[serde(default)]
    pub allow_sensitive_reads: bool,
}

/// One executable and an exact-length argv pattern admitted by an unattended task.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CommandGrant {
    pub executable: String,
    pub args: Vec<String>,
}

/// A structured executable invocation supplied by a tool call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandInvocation {
    pub executable: String,
    pub args: Vec<String>,
}

/// A host and TCP port granted to one exact tool by an unattended policy.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EgressGrant {
    /// The tool name this destination grant applies to.
    pub tool: String,
    /// A DNS host name or IP address, without a scheme or path.
    pub host: String,
    /// TCP ports the tool may contact at `host`.
    pub ports: Vec<u16>,
}

/// Exact tool, resource, and network restrictions for unattended execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    #[default]
    Secure,
    Minimal,
    Off,
}

/// Network reach available to a host-defined capability. This is independent
/// of the process and filesystem sandbox mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NetworkScope {
    #[default]
    BrokeredDestinations,
    DirectPublic,
    PrivateOnly,
    Unrestricted,
}

/// A host-owned capability selection captured for a session or scheduled task.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SandboxSelection {
    #[serde(default)]
    pub mode: SandboxMode,
    #[serde(default)]
    pub acknowledged: bool,
    /// Optional network scope for capabilities that support network profiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub network_scope: Option<NetworkScope>,
    /// Explicit acknowledgement required for unrestricted network access.
    #[serde(default)]
    pub network_scope_acknowledged: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ToolAccessPolicy {
    pub tools: Vec<ToolResourceGrant>,
    pub egress: Vec<EgressGrant>,
    /// Host-defined capability IDs and their acknowledged isolation modes.
    #[serde(default)]
    pub sandbox_modes: BTreeMap<String, SandboxSelection>,
    /// Explicit unattended opt-in to writes that may affect paths outside the workspace.
    #[serde(default)]
    pub allow_hardlink_writes: bool,
}

/// Administrator-owned ceilings captured when a session turn is admitted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SystemToolCeiling {
    pub allowed_tools: Option<Vec<String>>,
    pub egress: Option<Vec<EgressGrant>>,
    pub max_memory_bytes: Option<u64>,
    pub max_process_count: Option<u32>,
    pub require_strong_sandbox: bool,
    /// Maximum mode for each host-defined capability ID. Omitted IDs have no
    /// mode-specific ceiling beyond `require_strong_sandbox`.
    pub sandbox_mode_max: Option<BTreeMap<String, SandboxMode>>,
    /// Allowed network scopes for host-defined capabilities. An omitted ID
    /// has no additional network-scope ceiling.
    pub network_scope_allow: Option<BTreeMap<String, Vec<NetworkScope>>>,
}

impl SystemToolCeiling {
    #[must_use]
    pub fn allows_sandbox_mode(&self, capability: &str, mode: SandboxMode) -> bool {
        if self.require_strong_sandbox && mode != SandboxMode::Secure {
            return false;
        }
        self.sandbox_mode_max
            .as_ref()
            .and_then(|ceilings| ceilings.get(capability))
            .is_none_or(|maximum| mode <= *maximum)
    }

    #[must_use]
    pub fn allows_network_scope(&self, capability: &str, scope: NetworkScope) -> bool {
        self.network_scope_allow
            .as_ref()
            .and_then(|ceilings| ceilings.get(capability))
            .is_none_or(|allowed| allowed.contains(&scope))
    }

    #[must_use]
    pub fn allows_tool(&self, tool: &str) -> bool {
        self.allowed_tools.as_ref().is_none_or(|allowed| allowed.iter().any(|name| name == tool))
    }

    #[must_use]
    pub fn allows_egress(&self, tool: &str, host: &str, port: u16) -> bool {
        let Some(egress) = &self.egress else { return true };
        egress.iter().any(|grant| {
            grant.tool == tool
                && grant.host.eq_ignore_ascii_case(host)
                && grant.ports.contains(&port)
        })
    }
}

/// How a permission request is answered.
///
/// The mode controls how a session handles permission requests. Hosts choose
/// which modes to offer and persist the selected mode per session.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::permission::Mode;
///
/// assert_eq!(Mode::Prompt, Mode::Prompt);
/// assert_ne!(Mode::Prompt, Mode::Bypass);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    /// Ask the host's interaction handler for every `ask` decision.
    Prompt,
    /// Approve each request once without asking the interaction handler.
    AutoAccept,
    /// Reject each request without asking the interaction handler.
    #[default]
    DenyAll,
    /// Skip permission handling. Hosts decide whether this mode is available
    /// and which additional safeguards it requires.
    Bypass,
}

impl Mode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prompt => "prompt",
            Self::AutoAccept => "auto_accept",
            Self::DenyAll => "deny_all",
            Self::Bypass => "bypass",
        }
    }
}

impl std::str::FromStr for Mode {
    type Err = ();

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "prompt" => Ok(Self::Prompt),
            "auto_accept" => Ok(Self::AutoAccept),
            "deny_all" => Ok(Self::DenyAll),
            "bypass" => Ok(Self::Bypass),
            _ => Err(()),
        }
    }
}

#[allow(dead_code)]
pub struct Permissions {
    mode: Mode,
    project_id: String,
    workspace_root: String,
    bus: Bus,
    permission_store: Arc<dyn PermissionStore>,
    /// Configured rules, in increasing precedence order.
    rules: Vec<PermissionRule>,
    /// Persisted "always" rules. Scoped views share this snapshot so revocation
    /// takes effect on future permission checks without rebuilding sessions.
    saved: Arc<std::sync::RwLock<Arc<[PermissionRule]>>>,
    /// Rules granted by an "always" reply during this process.
    ///
    /// Separate from `saved` because `SessionPermissions` snapshots the ruleset
    /// when a session is scoped; a rule saved after that would otherwise take
    /// effect only on the next run, and the user would be asked again.
    ///
    /// A std lock around an `Arc` snapshot, not an async lock around the `Vec`:
    /// readers are on the hot path and need no await, and an async lock read
    /// with `try_read` would drop every approved rule while a writer held it.
    ///
    /// `Arc<[T]>` because the list is never mutated in place: a writer copies,
    /// appends and swaps, and readers only look.
    approved: std::sync::RwLock<Arc<[PermissionRule]>>,
    pending: tokio::sync::Mutex<HashMap<String, Pending>>,
    rule_effect_policy: Option<Arc<dyn RuleEffectPolicy>>,
    tool_access: Option<Arc<ToolAccessPolicy>>,
    system_tool_ceiling: std::sync::RwLock<Arc<SystemToolCeiling>>,
    session_tool_access: std::sync::RwLock<HashMap<String, Arc<ToolAccessPolicy>>>,
    session_egress_allowlist:
        std::sync::RwLock<HashMap<String, Arc<[crate::tool::NetworkDestination]>>>,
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
    #[must_use]
    pub fn new(
        config: &Config,
        project_id: &str,
        workspace_root: &str,
        mode: Mode,
        bus: Bus,
        state: Arc<dyn PermissionStore>,
    ) -> Self {
        Self::new_with_tool_access(config, project_id, workspace_root, mode, bus, state, None)
    }

    /// Constructs permissions with an additional exact tool-name allowlist.
    #[must_use]
    pub fn new_with_tool_access(
        config: &Config,
        project_id: &str,
        workspace_root: &str,
        mode: Mode,
        bus: Bus,
        state: Arc<dyn PermissionStore>,
        tool_access: Option<ToolAccessPolicy>,
    ) -> Self {
        let mut rules = vec![PermissionRule {
            action: "*".to_string(),
            resource: "*".to_string(),
            effect: Effect::Ask,
        }];
        rules.extend(config.permissions.rules().iter().cloned());
        let saved: Vec<PermissionRule> = state
            .saved_permissions(project_id)
            .unwrap_or_default()
            .into_iter()
            .map(|rule: SavedPermission| PermissionRule {
                action: rule.action,
                resource: rule.resource,
                effect: Effect::Allow,
            })
            .collect();
        Permissions {
            mode,
            project_id: project_id.to_string(),
            workspace_root: workspace_root.to_string(),
            bus,
            permission_store: state,
            rules,
            saved: Arc::new(std::sync::RwLock::new(Arc::from(saved))),
            approved: std::sync::RwLock::new(Arc::from(Vec::new())),
            pending: tokio::sync::Mutex::new(HashMap::new()),
            rule_effect_policy: None,
            tool_access: tool_access.map(Arc::new),
            system_tool_ceiling: std::sync::RwLock::new(Arc::new(SystemToolCeiling::default())),
            session_tool_access: std::sync::RwLock::new(HashMap::new()),
            session_egress_allowlist: std::sync::RwLock::new(HashMap::new()),
        }
    }

    /// Adds host-owned behavior to matching permission rules.
    #[must_use]
    pub fn with_rule_effect_policy(mut self, policy: Arc<dyn RuleEffectPolicy>) -> Self {
        self.rule_effect_policy = Some(policy);
        self
    }

    /// Replaces the administrator ceiling for turns admitted after this call.
    pub fn set_system_tool_ceiling(&self, ceiling: SystemToolCeiling) {
        *self.system_tool_ceiling.write().unwrap_or_else(std::sync::PoisonError::into_inner) =
            Arc::new(ceiling);
    }

    /// Installs or clears a host-owned tool boundary for one session.
    ///
    /// This is deliberately keyed by session rather than prompt JSON: a client
    /// cannot authorize tools by adding fields to a prompt request.
    pub fn set_session_tool_access_policy(
        &self,
        session_id: &str,
        policy: Option<ToolAccessPolicy>,
    ) {
        let mut policies =
            self.session_tool_access.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(policy) = policy {
            policies.insert(session_id.to_owned(), Arc::new(policy));
        } else {
            policies.remove(session_id);
        }
    }

    /// Installs the host-persisted interactive session egress allowlist.
    pub fn set_session_egress_allowlist(
        &self,
        session_id: &str,
        destinations: Vec<crate::tool::NetworkDestination>,
    ) {
        let mut policies = self
            .session_egress_allowlist
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        policies.insert(session_id.to_owned(), Arc::from(destinations));
    }

    /// Saves one persistent allow rule and makes it visible to existing scopes.
    ///
    /// This is the explicit-policy-editing counterpart to replying `always` to
    /// a permission request. The caller must obtain user consent before calling
    /// it and supply the exact action and resource to authorize.
    ///
    /// # Errors
    ///
    /// Returns an error if the durable permission store cannot write the rule.
    pub fn grant_saved_permission(&self, action: &str, resource: &str) -> Result<bool> {
        let mut saved = self.saved.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        if saved.iter().any(|rule| rule.action == action && rule.resource == resource) {
            return Ok(false);
        }

        self.permission_store.save_permission(&self.project_id, action, &[resource.to_owned()])?;

        let mut next = saved.to_vec();
        next.push(PermissionRule {
            action: action.to_owned(),
            resource: resource.to_owned(),
            effect: Effect::Allow,
        });
        *saved = Arc::from(next);
        Ok(true)
    }

    /// Revokes one exact persisted "always allow" rule and updates live views.
    ///
    /// Configured and administrator rules are unaffected. A matching configured
    /// allow can therefore continue to authorize the same action/resource.
    pub fn revoke_saved_permission(&self, action: &str, resource: &str) -> Result<bool> {
        let Some(saved) = self
            .permission_store
            .saved_permissions(&self.project_id)?
            .into_iter()
            .find(|saved| saved.action == action && saved.resource == resource)
        else {
            return Ok(false);
        };
        self.permission_store.delete_saved_permission(&saved.id)?;

        let remove_rule = |rule: &PermissionRule| {
            rule.action == action && rule.resource == resource && rule.effect == Effect::Allow
        };
        let mut saved_rules = self.saved.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        *saved_rules = Arc::from(
            saved_rules.iter().filter(|rule| !remove_rule(rule)).cloned().collect::<Vec<_>>(),
        );
        drop(saved_rules);

        let mut approved = self.approved.write().unwrap_or_else(std::sync::PoisonError::into_inner);
        *approved = Arc::from(
            approved.iter().filter(|rule| !remove_rule(rule)).cloned().collect::<Vec<_>>(),
        );
        Ok(true)
    }

    /// Builds a session-scoped view. Callers hold `Permissions` in an `Arc` so
    /// the scoped view can be cloned into spawned tasks.
    #[must_use]
    pub fn scoped(this: &Arc<Permissions>, policy: SessionPolicy) -> SessionPermissions {
        Self::scoped_with_mode(this, policy, this.mode)
    }

    /// Builds a session-scoped view with a durable mode selected by its host.
    #[must_use]
    pub fn scoped_with_mode(
        this: &Arc<Permissions>,
        policy: SessionPolicy,
        mode: Mode,
    ) -> SessionPermissions {
        SessionPermissions {
            inner: Arc::clone(this),
            policy,
            rules: this.rules.clone(),
            saved: Arc::clone(&this.saved),
            mode,
            tool_access: this.tool_access.clone(),
            egress_allowlist: None,
            system_tool_ceiling: Arc::clone(
                &this.system_tool_ceiling.read().unwrap_or_else(std::sync::PoisonError::into_inner),
            ),
        }
    }

    /// Builds a session view using a host-owned task policy when one is set.
    #[must_use]
    pub fn scoped_for_session_with_mode(
        this: &Arc<Permissions>,
        policy: SessionPolicy,
        mode: Mode,
        session_id: &str,
    ) -> SessionPermissions {
        // `policy` is resolved from the configuration generation selected for
        // this turn. Do not copy the manager's startup config rules here: that
        // would make a removed rule survive every reload for the lifetime of
        // the workspace runtime. Saved rules remain durable and apply after
        // configured rules, as they did before.
        let rules = vec![PermissionRule {
            action: "*".to_string(),
            resource: "*".to_string(),
            effect: Effect::Ask,
        }];
        let mut scoped = SessionPermissions {
            inner: Arc::clone(this),
            policy,
            rules,
            saved: Arc::clone(&this.saved),
            mode,
            tool_access: this.tool_access.clone(),
            egress_allowlist: None,
            system_tool_ceiling: Arc::clone(
                &this.system_tool_ceiling.read().unwrap_or_else(std::sync::PoisonError::into_inner),
            ),
        };
        let overrides =
            this.session_tool_access.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(tool_access) = overrides.get(session_id) {
            scoped.tool_access = Some(Arc::clone(tool_access));
        }
        let egress =
            this.session_egress_allowlist.read().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(destinations) = egress.get(session_id) {
            scoped.egress_allowlist = Some(Arc::clone(destinations));
        }
        scoped
    }

    pub fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
    }

    /// The mode this instance answers under.
    #[must_use]
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Answers a permission request that is waiting for an answer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if the request id is not
    /// one this instance is waiting on.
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
    async fn ask(&self, request: Request, mode: Mode) -> Result<Reply> {
        if mode == Mode::AutoAccept {
            return Ok(REPLY_ONCE.to_string());
        }
        if mode == Mode::DenyAll {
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

    /// Writes the "always" rule and makes it effective *now*.
    ///
    /// Awaited rather than spawned. Fire-and-forget meant two things were
    /// reported before they were true: the tool call returned as though the rule
    /// existed while the store write was still queued, and a write that failed
    /// was invisible to the caller entirely.
    ///
    /// The in-memory half matters as much as the durable one. `SessionPermissions`
    /// snapshots the ruleset when a session is scoped, so a rule saved now would
    /// otherwise only take effect on the next run, the user answers "always" and
    /// is asked the same question again a minute later. Being asked something you
    /// just answered is nagging, not consent.
    async fn persist_always(&self, request: &Request) -> std::result::Result<(), String> {
        if request.save.is_empty() {
            return Ok(());
        }
        let resources = request.save.clone();
        let durable = self
            .permission_store
            .save_permission(&self.project_id, &request.action, &resources)
            .err()
            .map(|err| err.to_string());

        // Copy-on-write: readers hold an `Arc` clone, so the writer only takes the
        // lock long enough to swap in a new list and never blocks a tool call.
        //
        // Applied whether or not the durable write landed. The user granted
        // this; failing to record it is a reason to *tell* them, not a reason
        // to forget the decision they just made and ask again next turn.
        let mut held = self.approved.write().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut next: Vec<PermissionRule> = held.iter().cloned().collect();
        for resource in resources {
            let rule =
                PermissionRule { action: request.action.clone(), resource, effect: Effect::Allow };
            // Already approved in this process, `save_permission` is keyed on
            // (project, action, resource) so a repeat would fail anyway.
            if !next.iter().any(|held| held.action == rule.action && held.resource == rule.resource)
            {
                next.push(rule);
            }
        }
        *held = Arc::from(next);

        match durable {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

/// Permissions resolved for one session.
#[derive(Clone)]
pub struct SessionPermissions {
    inner: Arc<Permissions>,
    policy: SessionPolicy,
    rules: Vec<PermissionRule>,
    saved: Arc<std::sync::RwLock<Arc<[PermissionRule]>>>,
    mode: Mode,
    tool_access: Option<Arc<ToolAccessPolicy>>,
    egress_allowlist: Option<Arc<[crate::tool::NetworkDestination]>>,
    system_tool_ceiling: Arc<SystemToolCeiling>,
}

impl SessionPermissions {
    /// Requests and records access to one exact external instruction file.
    ///
    /// This grant is session-scoped and persisted with the session. It always
    /// asks an attached UI, regardless of the turn's general permission mode.
    pub async fn approve_external_instruction(
        &self,
        path: &std::path::Path,
        session_id: &str,
        instruction_store: &dyn crate::log::InstructionStore,
    ) -> Result<()> {
        let canonical = path.canonicalize().map_err(|error| {
            Error::tool("instructions", format!("cannot resolve instruction file: {error}"))
        })?;
        if !canonical.is_file() {
            return Err(Error::tool("instructions", "external instruction is not a file"));
        }
        let resource = canonical.to_string_lossy().replace('\\', "/");
        let granted = instruction_store.session_instruction_grants(session_id)?;
        if granted.iter().any(|grant| grant == &resource) {
            return Ok(());
        }

        let request = Request {
            id: id::permission(),
            session_id: session_id.to_owned(),
            action: ACTION_EXTERNAL_INSTRUCTION.to_string(),
            resources: vec![resource.clone()],
            save: Vec::new(),
            message: Some(format!(
                "This session wants to read the instruction file {resource}, which is outside its workspace and configured asset roots. Approve this exact file for this session?"
            )),
            source: Some(serde_json::json!({"type": "instruction"})),
            metadata: None,
        };
        match self.inner.ask(request, Mode::Prompt).await?.as_str() {
            REPLY_ONCE | REPLY_ALWAYS => {
                instruction_store.grant_session_instruction_file(session_id, &resource)?;
                Ok(())
            }
            _ => Err(Error::PermissionDenied {
                action: ACTION_EXTERNAL_INSTRUCTION.to_string(),
                resources: vec![resource],
            }),
        }
    }

    /// Administrator ceiling captured for this turn.
    #[must_use]
    pub fn system_tool_ceiling(&self) -> Arc<SystemToolCeiling> {
        Arc::clone(&self.system_tool_ceiling)
    }

    /// Snapshot of the session's interactive egress allowlist.
    #[must_use]
    pub fn egress_allowlist(&self) -> Vec<crate::tool::NetworkDestination> {
        self.egress_allowlist.as_deref().unwrap_or_default().to_vec()
    }
    /// Snapshot the host-installed task allowlist for an admitted worker call.
    ///
    /// The executor keeps this on the daemon side and uses it to authorize
    /// broker opens; it must not send this policy to worker code.
    #[must_use]
    pub fn tool_access_policy(&self) -> Option<Arc<ToolAccessPolicy>> {
        self.tool_access.as_ref().map(Arc::clone)
    }

    /// Whether an unattended tool grant explicitly permits reading common secret files.
    #[must_use]
    pub fn allows_sensitive_reads(&self, tool_name: &str) -> bool {
        self.tool_access
            .as_ref()
            .and_then(|policy| policy.tools.iter().find(|grant| grant.name == tool_name))
            .is_some_and(|grant| grant.allow_sensitive_reads)
    }

    /// Checks a tool grant by the exact registered tool name.
    ///
    /// This gate is independent from permission mode: even `Bypass` cannot
    /// grant a tool or resource omitted by an unattended task policy.
    pub fn check_tool_access(&self, tool_name: &str, resources: &[String]) -> Result<()> {
        if !self.system_tool_ceiling.allows_tool(tool_name) {
            return Err(Error::PermissionDenied {
                action: format!("system-tool:{tool_name}"),
                resources: if resources.is_empty() {
                    vec!["*".to_string()]
                } else {
                    resources.to_vec()
                },
            });
        }
        let Some(policy) = &self.tool_access else { return Ok(()) };
        let requested =
            if resources.is_empty() { vec!["*".to_string()] } else { resources.to_vec() };
        let Some(grant) = policy.tools.iter().find(|grant| grant.name == tool_name) else {
            return Err(Error::PermissionDenied {
                action: format!("tool:{tool_name}"),
                resources: requested,
            });
        };
        let denied: Vec<_> = requested
            .into_iter()
            .filter(|resource| {
                !grant
                    .resources
                    .iter()
                    .any(|pattern| crate::util::wildcard_match(resource, pattern))
            })
            .collect();
        if denied.is_empty() {
            Ok(())
        } else {
            Err(Error::PermissionDenied { action: format!("tool:{tool_name}"), resources: denied })
        }
    }

    /// Checks a structured executable invocation against an unattended grant.
    ///
    /// Each argument pattern is matched against one argument; wildcard
    /// characters cannot consume separators into additional arguments. The
    /// argument count must be exact. Executable resolution and pinning remain
    /// the launcher's responsibility.
    pub fn check_command_access(
        &self,
        tool_name: &str,
        executable: &str,
        args: &[String],
    ) -> Result<()> {
        let Some(policy) = &self.tool_access else { return Ok(()) };
        let permitted =
            policy.tools.iter().find(|grant| grant.name == tool_name).is_some_and(|grant| {
                grant.commands.iter().any(|pattern| {
                    crate::util::wildcard::glob_match(executable, &pattern.executable)
                        && args.len() == pattern.args.len()
                        && args
                            .iter()
                            .zip(&pattern.args)
                            .all(|(arg, expected)| crate::util::wildcard::glob_match(arg, expected))
                })
            });
        if permitted {
            Ok(())
        } else {
            Err(Error::PermissionDenied {
                action: format!("command:{tool_name}"),
                resources: std::iter::once(executable.to_owned())
                    .chain(args.iter().cloned())
                    .collect(),
            })
        }
    }

    /// Whether this unattended tool grant requires a structured command match.
    #[must_use]
    pub fn requires_command_access(&self, tool_name: &str) -> bool {
        self.tool_access.as_ref().is_some_and(|policy| {
            policy
                .tools
                .iter()
                .find(|grant| grant.name == tool_name)
                .is_some_and(|grant| !grant.commands.is_empty())
        })
    }

    /// Checks every declared network destination against a task's egress grants.
    pub fn check_egress(&self, tool_name: &str, access: &crate::tool::NetworkAccess) -> Result<()> {
        self.check_egress_with_scope(tool_name, crate::tool::EgressPolicyScope::Call, access)
    }

    /// Checks egress using the scope declared by the tool implementation.
    pub fn check_egress_with_scope(
        &self,
        tool_name: &str,
        scope: crate::tool::EgressPolicyScope,
        access: &crate::tool::NetworkAccess,
    ) -> Result<()> {
        if let Some(ceiling) = &self.system_tool_ceiling.egress {
            let denied = match access {
                crate::tool::NetworkAccess::None => Vec::new(),
                crate::tool::NetworkAccess::Destinations(destinations) => destinations
                    .iter()
                    .filter(|destination| {
                        !self.system_tool_ceiling.allows_egress(
                            tool_name,
                            &destination.host,
                            destination.port,
                        )
                    })
                    .map(|destination| format!("{}:{}", destination.host, destination.port))
                    .collect(),
                crate::tool::NetworkAccess::Unrestricted
                    if ceiling.iter().any(|grant| grant.tool == tool_name) =>
                {
                    Vec::new()
                }
                crate::tool::NetworkAccess::Unrestricted => {
                    vec!["no system egress destination is configured".to_string()]
                }
            };
            if !denied.is_empty() {
                return Err(Error::PermissionDenied {
                    action: format!("system-network:{tool_name}"),
                    resources: denied,
                });
            }
        }
        if self.tool_access.is_none() && scope == crate::tool::EgressPolicyScope::BrokerAllowlist {
            return match access {
                crate::tool::NetworkAccess::None => Ok(()),
                crate::tool::NetworkAccess::Unrestricted
                    if self.egress_allowlist.as_ref().is_some_and(|list| !list.is_empty()) =>
                {
                    Ok(())
                }
                crate::tool::NetworkAccess::Destinations(destinations)
                    if destinations.iter().all(|destination| {
                        self.egress_allowlist
                            .as_ref()
                            .is_some_and(|list| list.contains(destination))
                    }) =>
                {
                    Ok(())
                }
                _ => Err(Error::PermissionDenied {
                    action: format!("network:{tool_name}"),
                    resources: vec!["destination is not in this session's egress list".to_string()],
                }),
            };
        }
        let Some(policy) = &self.tool_access else { return Ok(()) };
        let destinations = match access {
            crate::tool::NetworkAccess::None => return Ok(()),
            crate::tool::NetworkAccess::Destinations(destinations) => destinations,
            crate::tool::NetworkAccess::Unrestricted
                if scope == crate::tool::EgressPolicyScope::BrokerAllowlist
                    && policy.egress.iter().any(|grant| {
                        grant.tool == tool_name && grant.ports.iter().any(|port| *port != 0)
                    }) =>
            {
                // The daemon-side broker applies this exact task-scoped list
                // to every attempted connection from an otherwise unrestricted
                // tool. No destination is copied into worker-controlled input.
                return Ok(());
            }
            crate::tool::NetworkAccess::Unrestricted => {
                return Err(Error::PermissionDenied {
                    action: format!("network:{tool_name}"),
                    resources: vec!["unclassified network access".to_string()],
                });
            }
        };
        let denied: Vec<String> = destinations
            .iter()
            .filter(|destination| {
                !policy.egress.iter().any(|grant| {
                    grant.tool == tool_name
                        && grant.host.eq_ignore_ascii_case(&destination.host)
                        && grant.ports.contains(&destination.port)
                })
            })
            .map(|destination| format!("{}:{}", destination.host, destination.port))
            .collect();
        if denied.is_empty() {
            Ok(())
        } else {
            Err(Error::PermissionDenied {
                action: format!("network:{tool_name}"),
                resources: denied,
            })
        }
    }

    /// The effect of the ruleset for one action/resource pair.
    #[must_use]
    pub fn effect(&self, action: &str, resource: &str) -> Effect {
        let mut effect = Effect::Ask;
        let mut apply = |rule: &PermissionRule| {
            if crate::util::wildcard_match(action, &rule.action)
                && crate::util::wildcard_match(resource, &rule.resource)
            {
                effect =
                    self.inner.rule_effect_policy.as_ref().map_or(rule.effect, |policy| {
                        policy.effect_for_rule(action, resource, rule)
                    });
            }
        };
        for rule in &self.rules {
            apply(rule);
        }
        let saved = self.saved.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone();
        for rule in saved.iter() {
            apply(rule);
        }
        for rule in &self.policy.rules {
            apply(rule);
        }
        // Last, because an "always" the user gave during this session is the
        // most recent decision about this resource. The `Arc` clone leaves the
        // lock immediately, and it cannot fail: a read that degraded to an
        // empty list here would silently re-ask for permissions the user had
        // already granted.
        let approved =
            self.inner.approved.read().unwrap_or_else(|poisoned| poisoned.into_inner()).clone();
        for rule in approved.iter() {
            apply(rule);
        }
        effect
    }

    #[must_use]
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// Gate one action. Returns an error when denied, waits when asked.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::PermissionDenied`] if a rule denies
    /// the action.
    pub async fn check(&self, action: &str, resources: &[String], session_id: &str) -> Result<()> {
        self.check_with_message(action, resources, session_id, None).await
    }

    /// As [`Self::check`], carrying host-provided, non-secret request context
    /// into the permission event published to attached UIs.
    pub async fn check_with_metadata(
        &self,
        action: &str,
        resources: &[String],
        session_id: &str,
        metadata: Option<serde_json::Value>,
    ) -> Result<()> {
        self.check_with_message_and_metadata(action, resources, session_id, None, metadata).await
    }

    /// As [`Self::check`], with an explanation shown in the attached UI's prompt.
    pub async fn check_with_message(
        &self,
        action: &str,
        resources: &[String],
        session_id: &str,
        message: Option<String>,
    ) -> Result<()> {
        self.check_with_message_and_metadata(action, resources, session_id, message, None).await
    }

    /// As [`Self::check_with_message`], carrying host-provided, non-secret
    /// context into the request published to attached UIs.
    ///
    /// The permission engine does not interpret this value. Hosts can use it
    /// to describe the effective capability boundary for the operation being
    /// admitted (for example, the selected sandbox mode and network scope).
    /// It is deliberately attached to the request before the prompt is
    /// published so every UI sees the same admission snapshot.
    pub async fn check_with_message_and_metadata(
        &self,
        action: &str,
        resources: &[String],
        session_id: &str,
        message: Option<String>,
        metadata: Option<serde_json::Value>,
    ) -> Result<()> {
        if self.mode == Mode::Bypass {
            return Ok(());
        }
        let resources: Vec<String> =
            if resources.is_empty() { vec!["*".to_string()] } else { resources.to_vec() };
        let effects: Vec<Effect> =
            resources.iter().map(|resource| self.effect(action, resource)).collect();
        if effects.contains(&Effect::Deny) {
            return Err(Error::PermissionDenied {
                action: action.to_string(),
                resources: resources.clone(),
            });
        }
        if effects.iter().all(|effect| *effect == Effect::Allow) {
            return Ok(());
        }

        let save: Vec<String> =
            if self.mode == Mode::DenyAll { Vec::new() } else { resources.clone() };
        let request = Request {
            id: id::permission(),
            session_id: session_id.to_string(),
            action: action.to_string(),
            resources,
            save,
            message,
            source: Some(serde_json::json!({"type": "tool", "agent": self.policy.agent_id})),
            metadata,
        };
        // Held here rather than looked up after `ask` returns. `Permissions::reply`
        // *removes* the pending entry before it sends, and the send is what
        // unblocks the await, so by the time anything downstream ran, the map was
        // already empty and `persist_always` was unreachable. Choosing "always"
        // silently behaved exactly like "once".
        let decided = request.clone();
        match self.inner.ask(request, self.mode).await? {
            reply if reply == REPLY_ALWAYS => {
                if let Err(err) = self.inner.persist_always(&decided).await {
                    // The user was told this decision was permanent. A failed
                    // write must not return `Ok`: the in-memory half holds for
                    // this run, but the durable half has to be reported.
                    tracing::warn!("the permission was granted for this run but not saved: {err}");
                    return Err(Error::tool(
                        "permission",
                        format!(
                            "you chose to always allow this, but it could not be saved: {err}. \
                             It applies to this session only."
                        ),
                    ));
                }
                Ok(())
            }
            reply if reply == REPLY_ONCE => Ok(()),
            _ => Err(Error::PermissionDenied { action: action.to_string(), resources: vec![] }),
        }
    }

    /// True when a path escapes the workspace root and therefore needs the
    /// `external_directory` permission.
    ///
    /// The comparison is component-wise on normalized paths, which is what makes
    /// it a containment test: `str::starts_with` on strings reads
    /// `/home/u/work/app-secrets/.env` as inside `/home/u/work/app`.
    #[must_use]
    pub fn external_directory(&self, path: &std::path::Path) -> Option<String> {
        let raw = self.policy.workspace_root.as_str();
        // Tested before normalizing, because `normalize("")` is `"."` rather
        // than empty and would look like a real root. No root means no boundary
        // to cross, a bare registry has nothing to protect, and refusing every
        // path there would break it rather than guard it.
        if raw.is_empty() || raw == "/" {
            return None;
        }
        let lexical_root = crate::tool::normalize(std::path::Path::new(raw));
        let lexical_path = crate::tool::normalize(path);
        let (root, resolve_filesystem_paths) = match std::fs::canonicalize(&lexical_root) {
            Ok(root) => (root, true),
            Err(_) => (lexical_root, false),
        };
        let resolved = if resolve_filesystem_paths {
            match canonicalize_with_missing_tail(&lexical_path) {
                Ok(resolved) => resolved,
                Err(_) => {
                    // Resolution errors, including dangling symlinks and
                    // inaccessible parents, require explicit approval.
                    return Some(lexical_path.to_string_lossy().replace('\\', "/"));
                }
            }
        } else {
            // A workspace root that does not exist yet can only be compared
            // lexically. Such a root cannot contain a live symlink escape.
            lexical_path.clone()
        };
        if resolved.starts_with(&root) {
            None
        } else {
            Some(resolved.to_string_lossy().replace('\\', "/"))
        }
    }
}

/// Canonicalizes the nearest existing ancestor and preserves a not-yet-created
/// tail. This resolves symlinked parents for writes while still allowing a tool
/// to create a new file. Ambiguous paths fail closed at the permission boundary.
fn canonicalize_with_missing_tail(path: &std::path::Path) -> std::io::Result<std::path::PathBuf> {
    use std::io::ErrorKind;

    let mut cursor = path;
    let mut missing = Vec::new();
    loop {
        match std::fs::canonicalize(cursor) {
            Ok(mut resolved) => {
                for component in missing.iter().rev() {
                    resolved.push(component);
                }
                return Ok(resolved);
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                if std::fs::symlink_metadata(cursor)
                    .is_ok_and(|metadata| metadata.file_type().is_symlink())
                {
                    return Err(std::io::Error::new(
                        ErrorKind::NotFound,
                        "path contains a dangling symlink",
                    ));
                }
                let Some(name) = cursor.file_name() else {
                    return Err(error);
                };
                missing.push(name.to_os_string());
                cursor = cursor.parent().ok_or(error)?;
            }
            Err(error) => return Err(error),
        }
    }
}

/// Builds the effective policy for a session from config plus agent overrides.
#[must_use]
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
#[must_use]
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
    use crate::memory::Memory;

    /// An in-memory memory, so the permission tests need no database on disk.
    fn memory() -> Arc<Memory> {
        Arc::new(Memory::new())
    }

    #[test]
    fn scheduled_tool_access_is_exact_and_resource_scoped_even_in_bypass_mode() {
        let memory = memory();
        let permissions = Arc::new(Permissions::new_with_tool_access(
            &Config::default(),
            "project",
            "/workspace",
            Mode::Bypass,
            Bus::new(16),
            memory,
            Some(ToolAccessPolicy {
                tools: vec![
                    ToolResourceGrant {
                        name: "read".to_string(),
                        resources: vec!["src/**".to_string()],
                        commands: Vec::new(),
                        memory_bytes: 16 * 1024 * 1024,
                        process_count: 1,
                        allow_sensitive_reads: false,
                    },
                    ToolResourceGrant {
                        name: "question".to_string(),
                        resources: vec!["decision/**".to_string()],
                        commands: Vec::new(),
                        memory_bytes: 16 * 1024 * 1024,
                        process_count: 1,
                        allow_sensitive_reads: false,
                    },
                    ToolResourceGrant {
                        name: "interaction".to_string(),
                        resources: vec!["*".to_string()],
                        commands: Vec::new(),
                        memory_bytes: 16 * 1024 * 1024,
                        process_count: 1,
                        allow_sensitive_reads: false,
                    },
                    ToolResourceGrant {
                        name: "shell".to_string(),
                        resources: vec!["workspace/**".to_string()],
                        commands: vec![CommandGrant {
                            executable: "/usr/bin/git".to_string(),
                            args: vec!["status".to_string(), "--short".to_string()],
                        }],
                        memory_bytes: 64 * 1024 * 1024,
                        process_count: 8,
                        allow_sensitive_reads: false,
                    },
                ],
                egress: vec![EgressGrant {
                    tool: "webfetch".to_string(),
                    host: "docs.example.com".to_string(),
                    ports: vec![443],
                }],
                sandbox_modes: Default::default(),
                allow_hardlink_writes: false,
            }),
        ));
        let session = Permissions::scoped_with_mode(
            &permissions,
            SessionPolicy {
                agent_id: "task".to_string(),
                agent_mode: AgentMode::Primary,
                rules: Vec::new(),
                project_id: "project".to_string(),
                workspace_root: "/workspace".to_string(),
            },
            Mode::Bypass,
        );

        assert!(session.check_tool_access("read", &["src/main.rs".to_string()]).is_ok());
        assert!(session.requires_command_access("shell"));
        assert!(!session.requires_command_access("read"));
        assert!(session.check_tool_access("write", &["src/main.rs".to_string()]).is_err());
        assert!(session.check_tool_access("question", &[]).is_err());
        assert!(session.check_tool_access("interaction", &[]).is_ok());
        assert!(
            session
                .check_command_access("shell", "/usr/bin/git", &["status".into(), "--short".into()])
                .is_ok()
        );
        assert!(session.check_command_access("shell", "/usr/bin/git", &["status".into()]).is_err());
        assert!(
            session
                .check_command_access(
                    "shell",
                    "/usr/bin/git",
                    &["status".into(), "--short".into(), "--ignored".into()]
                )
                .is_err()
        );
        assert!(
            session
                .check_command_access("shell", "/usr/bin/sh", &["-c".into(), "git status".into()])
                .is_err()
        );
        assert!(session.check_tool_access("read", &["secrets.env".to_string()]).is_err());
        assert!(session.check_egress("read", &crate::tool::NetworkAccess::None).is_ok());
        assert!(
            session
                .check_egress(
                    "webfetch",
                    &crate::tool::NetworkAccess::Destinations(vec![
                        crate::tool::NetworkDestination {
                            host: "docs.example.com".to_string(),
                            port: 443,
                        }
                    ]),
                )
                .is_ok()
        );
        assert!(
            session
                .check_egress(
                    "browser",
                    &crate::tool::NetworkAccess::Destinations(vec![
                        crate::tool::NetworkDestination {
                            host: "docs.example.com".to_string(),
                            port: 443,
                        }
                    ]),
                )
                .is_err()
        );
        assert!(
            session
                .check_egress(
                    "webfetch",
                    &crate::tool::NetworkAccess::Destinations(vec![
                        crate::tool::NetworkDestination {
                            host: "docs.example.com".to_string(),
                            port: 80,
                        }
                    ]),
                )
                .is_err()
        );
        assert!(
            session.check_egress("webfetch", &crate::tool::NetworkAccess::Unrestricted).is_err()
        );
    }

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
    fn permission_rule_effects_do_not_include_tool_specific_policy_by_default() {
        let config = Config {
            permissions: crate::config::PermissionSpec(vec![PermissionRule {
                action: "shell".into(),
                resource: "*".into(),
                effect: Effect::Allow,
            }]),
            ..Config::default()
        };
        let permissions =
            Arc::new(Permissions::new(&config, "prj_t", "/w", Mode::Prompt, Bus::new(8), memory()));
        let session = Permissions::scoped(
            &permissions,
            SessionPolicy {
                agent_id: "host-agent".into(),
                agent_mode: AgentMode::Primary,
                rules: Vec::new(),
                project_id: "prj_t".into(),
                workspace_root: "/w".into(),
            },
        );

        assert_eq!(session.effect("shell", "git status && rm -rf ~"), Effect::Allow);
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

    #[test]
    fn parse_reply_accepts_aliases() {
        assert_eq!(parse_reply("y").as_deref(), Some("once"));
        assert_eq!(parse_reply("always").as_deref(), Some("always"));
        assert_eq!(parse_reply("n").as_deref(), Some("reject"));
        assert_eq!(parse_reply("allow").as_deref(), Some("once"));
        assert!(parse_reply("nope").is_none());
        assert!(parse_reply("maybe").is_none());
    }

    #[test]
    fn a_session_uses_its_persisted_mode_instead_of_the_host_default() {
        let config = Config::default();
        let permissions = Arc::new(Permissions::new(
            &config,
            "prj_t",
            "/w",
            Mode::DenyAll,
            Bus::new(8),
            memory(),
        ));
        let policy = SessionPolicy {
            agent_id: "build".into(),
            agent_mode: AgentMode::Primary,
            rules: Vec::new(),
            project_id: "prj_t".into(),
            workspace_root: "/w".into(),
        };
        let interactive = Permissions::scoped_with_mode(&permissions, policy.clone(), Mode::Prompt);
        let automatic = Permissions::scoped_with_mode(&permissions, policy, Mode::AutoAccept);

        assert_eq!(interactive.mode(), Mode::Prompt);
        assert_eq!(automatic.mode(), Mode::AutoAccept);
        assert_eq!(permissions.mode(), Mode::DenyAll);
    }

    #[test]
    fn a_session_uses_the_reloaded_configured_permission_rules() {
        let old_config = Config {
            permissions: crate::config::PermissionSpec(vec![PermissionRule {
                action: "edit".into(),
                resource: "src/**".into(),
                effect: Effect::Deny,
            }]),
            ..Config::default()
        };
        let permissions = Arc::new(Permissions::new(
            &old_config,
            "prj_t",
            "/w",
            Mode::Prompt,
            Bus::new(8),
            memory(),
        ));
        let new_config = Config {
            permissions: crate::config::PermissionSpec(vec![PermissionRule {
                action: "edit".into(),
                resource: "docs/**".into(),
                effect: Effect::Allow,
            }]),
            ..Config::default()
        };
        let agent = crate::agent::Agent::fallback();
        let scoped = Permissions::scoped_for_session_with_mode(
            &permissions,
            policy_for(&new_config, &agent, "prj_t", "/w"),
            Mode::Prompt,
            "ses_t",
        );

        assert_eq!(scoped.effect("edit", "src/main.rs"), Effect::Ask);
        assert_eq!(scoped.effect("edit", "docs/guide.md"), Effect::Allow);
    }

    #[test]
    fn revoking_a_saved_rule_updates_existing_scopes_and_persistent_state() {
        let memory = memory();
        let state = crate::memory::storage(&memory).permissions().clone();
        state
            .save_permission(
                "project",
                "mcp__notes__read",
                &["network:docs.example.com:443".to_owned()],
            )
            .unwrap();
        let permissions = Arc::new(Permissions::new(
            &Config::default(),
            "project",
            "/workspace",
            Mode::Prompt,
            Bus::new(16),
            state.clone(),
        ));
        let policy = SessionPolicy {
            agent_id: "build".into(),
            agent_mode: AgentMode::Primary,
            rules: Vec::new(),
            project_id: "project".into(),
            workspace_root: "/workspace".into(),
        };
        let active_scope = Permissions::scoped(&permissions, policy.clone());
        assert_eq!(
            active_scope.effect("mcp__notes__read", "network:docs.example.com:443"),
            Effect::Allow
        );

        assert!(
            permissions
                .revoke_saved_permission("mcp__notes__read", "network:docs.example.com:443")
                .unwrap()
        );
        assert_eq!(
            active_scope.effect("mcp__notes__read", "network:docs.example.com:443"),
            Effect::Ask
        );
        assert_eq!(
            Permissions::scoped(&permissions, policy)
                .effect("mcp__notes__read", "network:docs.example.com:443"),
            Effect::Ask
        );
        assert!(state.saved_permissions("project").unwrap().is_empty());
        assert!(
            !permissions
                .revoke_saved_permission("mcp__notes__read", "network:docs.example.com:443")
                .unwrap()
        );
    }

    #[test]
    fn granting_a_saved_rule_updates_existing_scopes_and_persistent_state() {
        let memory = memory();
        let state = crate::memory::storage(&memory).permissions().clone();
        let permissions = Arc::new(Permissions::new(
            &Config::default(),
            "project",
            "/workspace",
            Mode::Prompt,
            Bus::new(16),
            state.clone(),
        ));
        let policy = SessionPolicy {
            agent_id: "build".into(),
            agent_mode: AgentMode::Primary,
            rules: Vec::new(),
            project_id: "project".into(),
            workspace_root: "/workspace".into(),
        };
        let active_scope = Permissions::scoped(&permissions, policy.clone());
        assert_eq!(
            active_scope.effect("command_review-kit-notify", "/usr/bin/notify"),
            Effect::Ask
        );

        assert!(
            permissions
                .grant_saved_permission("command_review-kit-notify", "/usr/bin/notify")
                .unwrap()
        );
        assert!(
            !permissions
                .grant_saved_permission("command_review-kit-notify", "/usr/bin/notify")
                .unwrap()
        );
        assert_eq!(
            active_scope.effect("command_review-kit-notify", "/usr/bin/notify"),
            Effect::Allow
        );
        assert_eq!(
            Permissions::scoped(&permissions, policy)
                .effect("command_review-kit-notify", "/usr/bin/notify"),
            Effect::Allow
        );
        assert_eq!(state.saved_permissions("project").unwrap().len(), 1);
    }

    #[test]
    fn revoking_a_saved_rule_keeps_a_matching_configured_allow() {
        let memory = memory();
        let state = crate::memory::storage(&memory).permissions().clone();
        state.save_permission("project", "mcp__notes__read", &["*".to_owned()]).unwrap();
        let config = Config {
            permissions: crate::config::PermissionSpec(vec![PermissionRule {
                action: "mcp__notes__read".into(),
                resource: "*".into(),
                effect: Effect::Allow,
            }]),
            ..Config::default()
        };
        let permissions = Arc::new(Permissions::new(
            &config,
            "project",
            "/workspace",
            Mode::Prompt,
            Bus::new(16),
            state,
        ));
        let scoped = Permissions::scoped(
            &permissions,
            SessionPolicy {
                agent_id: "build".into(),
                agent_mode: AgentMode::Primary,
                rules: config.permissions.rules().to_vec(),
                project_id: "project".into(),
                workspace_root: "/workspace".into(),
            },
        );

        assert!(permissions.revoke_saved_permission("mcp__notes__read", "*").unwrap());
        assert_eq!(scoped.effect("mcp__notes__read", "*"), Effect::Allow);
    }

    #[test]
    fn host_owned_tool_policy_is_limited_to_its_session() {
        let config = Config::default();
        let permissions = Arc::new(Permissions::new(
            &config,
            "prj_t",
            "/w",
            Mode::AutoAccept,
            Bus::new(8),
            memory(),
        ));
        let session_policy = SessionPolicy {
            agent_id: "build".into(),
            agent_mode: AgentMode::Primary,
            rules: Vec::new(),
            project_id: "prj_t".into(),
            workspace_root: "/w".into(),
        };
        permissions.set_session_tool_access_policy(
            "ses_task",
            Some(ToolAccessPolicy {
                tools: vec![ToolResourceGrant {
                    name: "read".into(),
                    resources: vec!["src/**".into()],
                    commands: Vec::new(),
                    memory_bytes: 16 * 1024 * 1024,
                    process_count: 1,
                    allow_sensitive_reads: false,
                }],
                egress: vec![EgressGrant {
                    tool: "webfetch".into(),
                    host: "docs.example.com".into(),
                    ports: vec![443],
                }],
                sandbox_modes: Default::default(),
                allow_hardlink_writes: false,
            }),
        );

        let task = Permissions::scoped_for_session_with_mode(
            &permissions,
            session_policy.clone(),
            Mode::AutoAccept,
            "ses_task",
        );
        let user = Permissions::scoped_for_session_with_mode(
            &permissions,
            session_policy,
            Mode::AutoAccept,
            "ses_user",
        );
        assert!(task.check_tool_access("read", &["src/main.rs".into()]).is_ok());
        assert!(task.check_tool_access("read", &["secrets.txt".into()]).is_err());
        assert!(user.check_tool_access("read", &["src/main.rs".into()]).is_ok());
        assert!(user.check_tool_access("write", &["src/main.rs".into()]).is_ok());
    }

    #[test]
    fn system_tool_and_egress_ceilings_apply_even_without_a_task_policy() {
        let permissions = Arc::new(Permissions::new(
            &Config::default(),
            "prj_t",
            "/w",
            Mode::Bypass,
            Bus::new(8),
            memory(),
        ));
        permissions.set_system_tool_ceiling(SystemToolCeiling {
            allowed_tools: Some(vec!["read".into()]),
            egress: Some(vec![EgressGrant {
                tool: "webfetch".into(),
                host: "docs.example.com".into(),
                ports: vec![443],
            }]),
            ..Default::default()
        });
        let scoped = Permissions::scoped(
            &permissions,
            SessionPolicy {
                agent_id: "build".into(),
                agent_mode: AgentMode::Primary,
                rules: Vec::new(),
                project_id: "prj_t".into(),
                workspace_root: "/w".into(),
            },
        );

        assert!(scoped.check_tool_access("read", &["src/main.rs".into()]).is_ok());
        assert!(scoped.check_tool_access("shell", &["pwd".into()]).is_err());
        assert!(
            scoped
                .check_egress(
                    "webfetch",
                    &crate::tool::NetworkAccess::Destinations(vec![
                        crate::tool::NetworkDestination {
                            host: "docs.example.com".into(),
                            port: 443,
                        }
                    ]),
                )
                .is_ok()
        );
        assert!(
            scoped
                .check_egress(
                    "webfetch",
                    &crate::tool::NetworkAccess::Destinations(vec![
                        crate::tool::NetworkDestination {
                            host: "other.example.com".into(),
                            port: 443,
                        }
                    ]),
                )
                .is_err()
        );
    }

    #[test]
    fn reloaded_ceiling_applies_to_new_turn_scopes_in_an_open_session() {
        let permissions = Arc::new(Permissions::new(
            &Config::default(),
            "prj_t",
            "/w",
            Mode::Bypass,
            Bus::new(8),
            memory(),
        ));
        let session_policy = SessionPolicy {
            agent_id: "build".into(),
            agent_mode: AgentMode::Primary,
            rules: Vec::new(),
            project_id: "prj_t".into(),
            workspace_root: "/w".into(),
        };
        let original_ceiling = SystemToolCeiling {
            allowed_tools: Some(vec!["read".into(), "shell".into()]),
            egress: Some(vec![EgressGrant {
                tool: "webfetch".into(),
                host: "docs.example.com".into(),
                ports: vec![443],
            }]),
            max_memory_bytes: Some(512 * 1024 * 1024),
            max_process_count: Some(4),
            require_strong_sandbox: false,
            sandbox_mode_max: None,
            network_scope_allow: None,
        };
        permissions.set_system_tool_ceiling(original_ceiling.clone());
        let active_turn = Permissions::scoped(&permissions, session_policy.clone());
        assert!(active_turn.check_tool_access("shell", &["pwd".into()]).is_ok());

        let reloaded_ceiling = SystemToolCeiling {
            allowed_tools: Some(vec!["read".into()]),
            egress: Some(vec![EgressGrant {
                tool: "webfetch".into(),
                host: "api.example.com".into(),
                ports: vec![443],
            }]),
            max_memory_bytes: Some(128 * 1024 * 1024),
            max_process_count: Some(1),
            require_strong_sandbox: true,
            sandbox_mode_max: None,
            network_scope_allow: None,
        };
        permissions.set_system_tool_ceiling(reloaded_ceiling.clone());

        assert!(active_turn.check_tool_access("shell", &["pwd".into()]).is_ok());
        assert_eq!(active_turn.system_tool_ceiling().as_ref(), &original_ceiling);
        let next_turn = Permissions::scoped(&permissions, session_policy);
        assert!(next_turn.check_tool_access("read", &["src/main.rs".into()]).is_ok());
        assert!(next_turn.check_tool_access("shell", &["pwd".into()]).is_err());
        assert_eq!(next_turn.system_tool_ceiling().as_ref(), &reloaded_ceiling);
    }

    #[test]
    fn broker_allowlist_egress_is_session_scoped_and_task_policy_takes_precedence() {
        let config = Config::default();
        let permissions = Arc::new(Permissions::new(
            &config,
            "prj_t",
            "/w",
            Mode::AutoAccept,
            Bus::new(8),
            memory(),
        ));
        let destination =
            crate::tool::NetworkDestination { host: "example.test".into(), port: 443 };
        permissions.set_session_egress_allowlist("ses_user", vec![destination.clone()]);
        let session_policy = SessionPolicy {
            agent_id: "build".into(),
            agent_mode: AgentMode::Primary,
            rules: Vec::new(),
            project_id: "prj_t".into(),
            workspace_root: "/w".into(),
        };
        let user = Permissions::scoped_for_session_with_mode(
            &permissions,
            session_policy.clone(),
            Mode::AutoAccept,
            "ses_user",
        );
        assert!(
            user.check_egress_with_scope(
                "custom_network_tool",
                crate::tool::EgressPolicyScope::BrokerAllowlist,
                &crate::tool::NetworkAccess::Unrestricted,
            )
            .is_ok()
        );
        assert!(
            user.check_egress_with_scope(
                "custom_network_tool",
                crate::tool::EgressPolicyScope::BrokerAllowlist,
                &crate::tool::NetworkAccess::Destinations(vec![crate::tool::NetworkDestination {
                    host: "other.test".into(),
                    port: 443
                }])
            )
            .is_err()
        );
        assert!(user.egress_allowlist().contains(&destination));

        let task_policy = ToolAccessPolicy {
            tools: Vec::new(),
            egress: vec![EgressGrant {
                tool: "custom_network_tool".into(),
                host: "scheduled.test".into(),
                ports: vec![443],
            }],
            sandbox_modes: Default::default(),
            allow_hardlink_writes: false,
        };
        permissions.set_session_tool_access_policy("ses_user", Some(task_policy));
        let scheduled = Permissions::scoped_for_session_with_mode(
            &permissions,
            session_policy,
            Mode::AutoAccept,
            "ses_user",
        );
        assert!(
            scheduled
                .check_egress_with_scope(
                    "custom_network_tool",
                    crate::tool::EgressPolicyScope::BrokerAllowlist,
                    &crate::tool::NetworkAccess::Destinations(vec![
                        crate::tool::NetworkDestination { host: "example.test".into(), port: 443 }
                    ])
                )
                .is_err()
        );
        assert!(
            scheduled
                .check_egress_with_scope(
                    "custom_network_tool",
                    crate::tool::EgressPolicyScope::BrokerAllowlist,
                    &crate::tool::NetworkAccess::Unrestricted
                )
                .is_ok()
        );
        assert!(
            scheduled.check_egress("webfetch", &crate::tool::NetworkAccess::Unrestricted).is_err()
        );
    }

    fn boundary_for(root: &str) -> SessionPermissions {
        let permissions = std::sync::Arc::new(Permissions::new(
            &Config::default(),
            "prj_t",
            root,
            Mode::Prompt,
            Bus::new(8),
            memory(),
        ));
        Permissions::scoped(
            &permissions,
            SessionPolicy {
                agent_id: "build".into(),
                agent_mode: AgentMode::Primary,
                rules: Vec::new(),
                project_id: "prj_t".into(),
                workspace_root: root.into(),
            },
        )
    }

    /// `external_directory` had no callers at all, so the workspace boundary
    /// was never enforced. And when it is called, the comparison has to be
    /// component-wise: `starts_with` on strings put `/home/u/work/app-secrets`
    /// inside `/home/u/work/app` on the strength of a dash.
    #[test]
    fn the_workspace_boundary_is_a_containment_test() {
        let permissions = boundary_for("/home/u/work/app");
        let outside =
            |path: &str| permissions.external_directory(std::path::Path::new(path)).is_some();

        for inside in [
            "/home/u/work/app",
            "/home/u/work/app/src/main.rs",
            // Unnormalized input resolves to the same place.
            "/home/u/work/app/src/../src/main.rs",
        ] {
            assert!(!outside(inside), "`{inside}` is inside the workspace");
        }
        for outside_path in [
            "/home/u/work/app-secrets/.env",
            "/home/u/work/other/file",
            "/etc/passwd",
            "/home/u/work/app/../app-secrets/.env",
        ] {
            assert!(outside(outside_path), "`{outside_path}` is outside the workspace");
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlinks_to_outside_targets_require_external_directory_approval() {
        let parent = tempfile::tempdir().unwrap();
        let workspace = parent.path().join("workspace");
        let outside = parent.path().join("outside");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("secret.txt"), "secret").unwrap();
        std::os::unix::fs::symlink(outside.join("secret.txt"), workspace.join("secret-link"))
            .unwrap();
        std::os::unix::fs::symlink(&outside, workspace.join("outside-link")).unwrap();
        let permissions = boundary_for(&workspace.to_string_lossy());

        assert!(permissions.external_directory(&workspace.join("secret-link")).is_some());
        assert!(permissions.external_directory(&workspace.join("outside-link/new.txt")).is_some());
        assert!(permissions.external_directory(&workspace.join("new.txt")).is_none());
    }

    /// A session with no workspace root has no boundary to cross. Refusing
    /// everything would break bare registries and tests, not protect anything.
    #[test]
    fn an_absent_workspace_root_has_no_boundary() {
        let permissions = boundary_for("");
        assert!(permissions.external_directory(std::path::Path::new("/etc/passwd")).is_none());
    }

    /// Answers one prompt with `reply` while `check` runs, and returns whether
    /// the call was granted.
    async fn ask_and_reply(
        permissions: &std::sync::Arc<Permissions>,
        scoped: &SessionPermissions,
        action: &str,
        resource: &str,
        reply: &str,
    ) -> Result<()> {
        // Owned, because the spawned task outlives this frame.
        let (action, resource) = (action.to_string(), resource.to_string());
        let gate = std::sync::Arc::new(scoped.clone());
        let ask = tokio::spawn(async move { gate.check(&action, &[resource], "ses_1").await });
        // Wait for the question rather than racing it.
        let mut pending = Vec::new();
        for _ in 0..200 {
            pending = permissions.requests("ses_1").await;
            if !pending.is_empty() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert_eq!(pending.len(), 1, "the permission prompt never appeared");
        permissions.reply(&pending[0].id, reply.to_string()).await.expect("reply");
        ask.await.expect("join")
    }

    fn prompting(
        memory: Arc<Memory>,
    ) -> (std::sync::Arc<Permissions>, SessionPermissions, Arc<crate::log::Storage>) {
        let storage = crate::memory::storage(&memory);
        let permissions = std::sync::Arc::new(Permissions::new(
            &Config::default(),
            "prj_t",
            "/w",
            Mode::Prompt,
            Bus::new(64),
            storage.permissions().clone(),
        ));
        let scoped = Permissions::scoped(
            &permissions,
            SessionPolicy {
                agent_id: "build".into(),
                agent_mode: AgentMode::Primary,
                rules: Vec::new(),
                project_id: "prj_t".into(),
                workspace_root: "/w".into(),
            },
        );
        (permissions, scoped, storage)
    }

    #[tokio::test]
    async fn external_instruction_approval_is_exact_and_session_scoped() {
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let state = storage.permissions().clone();
        let permissions = Arc::new(Permissions::new(
            &Config::default(),
            "prj_t",
            "/workspace",
            Mode::Bypass,
            Bus::new(64),
            state,
        ));
        let scoped = Permissions::scoped(
            &permissions,
            SessionPolicy {
                agent_id: "build".into(),
                agent_mode: AgentMode::Primary,
                rules: Vec::new(),
                project_id: "prj_t".into(),
                workspace_root: "/workspace".into(),
            },
        );
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("guidance.md");
        std::fs::write(&path, "approved guidance").unwrap();

        let request_permissions = Arc::clone(&permissions);
        let request_path = path.clone();
        let scoped_again = scoped.clone();
        let instruction_store = Arc::clone(storage.instructions());
        let request = tokio::spawn(async move {
            scoped
                .approve_external_instruction(&request_path, "ses_1", instruction_store.as_ref())
                .await
        });
        let pending = wait_for_request(&request_permissions, "ses_1").await;
        assert_eq!(pending.action, ACTION_EXTERNAL_INSTRUCTION);
        let canonical = path.canonicalize().unwrap().to_string_lossy().replace('\\', "/");
        assert_eq!(pending.resources, vec![canonical]);
        assert!(pending.message.as_deref().unwrap().contains("exact file"));
        request_permissions.reply(&pending.id, REPLY_ALWAYS.to_string()).await.unwrap();
        request.await.unwrap().unwrap();

        let grants = storage.instructions().session_instruction_grants("ses_1").unwrap();
        assert_eq!(grants.len(), 1);
        assert!(
            request_permissions.permission_store.saved_permissions("prj_t").unwrap().is_empty()
        );
        scoped_again
            .approve_external_instruction(&path, "ses_1", storage.instructions().as_ref())
            .await
            .unwrap();
        assert!(permissions.requests("ses_1").await.is_empty());

        let (other_permissions, other_scoped, other_storage) = prompting(Arc::new(Memory::new()));
        let other_path = path.clone();
        let instruction_store = Arc::clone(other_storage.instructions());
        let second = tokio::spawn(async move {
            other_scoped
                .approve_external_instruction(&other_path, "ses_2", instruction_store.as_ref())
                .await
        });
        let second_prompt = wait_for_request(&other_permissions, "ses_2").await;
        other_permissions.reply(&second_prompt.id, REPLY_REJECT.to_string()).await.unwrap();
        assert!(second.await.unwrap().is_err());
    }

    async fn wait_for_request(permissions: &Permissions, session_id: &str) -> Request {
        for _ in 0..200 {
            if let Some(request) = permissions.requests(session_id).await.into_iter().next() {
                return request;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        panic!("permission prompt was not published");
    }

    /// "Always" has to actually persist. The request must be captured before the
    /// reply removes it from `pending`, or the rule is never written and "always"
    /// is a silent "once".
    #[tokio::test]
    async fn answering_always_writes_a_rule_that_outlives_the_session() {
        let memory = memory();
        let (permissions, scoped, _storage) = prompting(Arc::clone(&memory));

        ask_and_reply(&permissions, &scoped, "shell", "git status", REPLY_ALWAYS)
            .await
            .expect("`always` must grant the call");

        // The durable half: a rule that is still there on the next run.
        let saved = memory.saved_permissions("prj_t").expect("saved rules");
        assert!(
            saved.iter().any(|rule| rule.action == "shell" && rule.resource == "git status"),
            "`always` must persist a rule; saved: {saved:?}"
        );
        // And it loads as an allow, so the same call does not ask again.
        assert_eq!(scoped.effect("shell", "git status"), Effect::Allow);
    }

    #[tokio::test]
    async fn permission_request_preserves_host_boundary_metadata() {
        let (permissions, scoped, _storage) = prompting(Arc::new(Memory::new()));
        let gate = scoped.clone();
        let metadata = serde_json::json!({
            "schema": PERMISSION_REQUEST_METADATA_SCHEMA,
            "capability": "shell",
            "sandbox_mode": "secure",
            "network_scope": "brokered_destinations",
            "policy_generation": 7
        });
        let request = tokio::spawn(async move {
            gate.check_with_message_and_metadata(
                "shell",
                &["git status".to_owned()],
                "ses_1",
                None,
                Some(metadata),
            )
            .await
        });
        let pending = wait_for_request(&permissions, "ses_1").await;
        assert_eq!(pending.metadata.as_ref().unwrap()["capability"], "shell");
        assert_eq!(pending.metadata.as_ref().unwrap()["sandbox_mode"], "secure");
        assert_eq!(pending.metadata.as_ref().unwrap()["policy_generation"], 7);
        permissions.reply(&pending.id, REPLY_REJECT.to_owned()).await.unwrap();
        assert!(request.await.unwrap().is_err());
    }

    /// The contrast that makes the previous test mean something: "once" must not
    /// leave a rule behind.
    #[tokio::test]
    async fn answering_once_persists_nothing() {
        let memory = memory();
        let (permissions, scoped, _storage) = prompting(Arc::clone(&memory));

        ask_and_reply(&permissions, &scoped, "shell", "ls", REPLY_ONCE)
            .await
            .expect("`once` must grant the call");

        assert!(memory.saved_permissions("prj_t").expect("saved").is_empty());
        assert_eq!(scoped.effect("shell", "ls"), Effect::Ask, "it must ask again");
    }

    /// A rejection is not a grant, and it is not persisted either.
    #[tokio::test]
    async fn a_rejection_denies_and_persists_nothing() {
        let memory = memory();
        let (permissions, scoped, _storage) = prompting(Arc::clone(&memory));

        let outcome = ask_and_reply(&permissions, &scoped, "shell", "rm -rf /", REPLY_REJECT).await;
        assert!(outcome.is_err(), "reject must not grant the call");
        assert!(memory.saved_permissions("prj_t").expect("saved").is_empty());
    }
}
