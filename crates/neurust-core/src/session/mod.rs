//! Session lifecycle: creation, prompt admission, streaming steps, tool
//! execution, steering and interruption.

pub mod compact;
pub mod history;
pub mod ops;
pub mod runner;
pub mod stream;
pub mod subagent;

use crate::Config;
use crate::agent::Agent;
use crate::bus::{Bus, kind};
use crate::catalog::ModelRef;
use crate::error::{Error, Result};
use crate::log::{Delivery, EventPage, InboxItem, Storage};
use crate::model::{Session, TokenUsage};
use crate::permission::{Permissions, SessionPermissions};
use crate::tool::{InProcessToolExecutor, ToolExecutor, ToolRegistry};
use futures_util::FutureExt;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use tokio::sync::{Notify, mpsc, oneshot};

pub const DEFAULT_MAX_STEPS: u32 = 100;

/// How long `await_idle` waits before reporting a session stuck.
const IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PromptInput {
    /// Optional durable inbox id for idempotent admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub text: String,
    /// Response style requested for this turn by the embedding host.
    #[serde(default, skip_serializing_if = "PromptResponseStyle::is_text")]
    pub response_style: PromptResponseStyle,
    /// File attachments as `data:<mime>;base64,...` URIs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// Agent to switch to before running the prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    /// When to deliver this prompt. `steer` interrupts the running turn at the
    /// next step boundary; `queue` waits for the turn to end.
    #[serde(default)]
    pub delivery: Delivery,
    /// Durable permission mode captured when this prompt was admitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permission_mode: Option<crate::permission::Mode>,
    /// Policy generation captured with `permission_mode`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_generation: Option<u64>,
    /// Per-capability sandbox selections captured when the prompt is admitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox_modes:
        Option<std::collections::BTreeMap<String, crate::permission::SandboxSelection>>,
    /// Host prompt overlays captured when this prompt was admitted.
    /// Queued prompts therefore keep the prompt policy that admitted them.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_layers: Option<crate::prompt::PromptLayers>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PromptResponseStyle {
    #[default]
    Text,
    Spoken,
}

impl PromptResponseStyle {
    const fn is_text(style: &Self) -> bool {
        matches!(style, Self::Text)
    }

    #[must_use]
    pub const fn system_instruction(self) -> Option<&'static str> {
        match self {
            Self::Text => None,
            Self::Spoken => Some(
                "The user is interacting by voice. Respond in natural spoken language: use clear, concise sentences, avoid markdown tables and decorative formatting, and say code or paths in a way that is understandable when read aloud. Keep all reasoning, safety checks, and tool-use standards unchanged.",
            ),
        }
    }
}

impl PromptInput {
    pub fn new(text: impl Into<String>) -> Self {
        PromptInput { text: text.into(), ..Default::default() }
    }

    pub fn queued(text: impl Into<String>) -> Self {
        PromptInput { text: text.into(), delivery: Delivery::Queue, ..Default::default() }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Attachment {
    #[serde(rename = "type")]
    pub kind: AttachmentKind,
    pub mime: String,
    pub data: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AttachmentKind {
    Image,
    File,
}

#[derive(Clone, Debug, Default)]
pub struct CreateOptions {
    /// Optional caller-selected id for hosts that need idempotent session
    /// creation across recovery. The id must be unique in the backing store.
    pub id: Option<String>,
    pub title: Option<String>,
    pub agent: Option<String>,
    pub model: Option<String>,
    pub parent_id: Option<String>,
    /// The session this one is a fork of. Distinct from `parent_id`: a fork is
    /// a session the user works in, a parent is a subagent's owner.
    pub forked_from: Option<String>,
    /// Permission mode to persist for this session. `None` uses the manager's
    /// configured mode for backward-compatible hosts.
    pub permission_mode: Option<crate::permission::Mode>,
}

/// What a revert did.
///
/// Returned rather than assumed. A revert that reports "0 messages removed"
/// because the id was wrong looks exactly like one that did nothing, and the
/// caller cannot tell which without being told.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RevertReport {
    pub session: String,
    /// The message the transcript now ends at. `None` means it is empty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<String>,
    pub removed_messages: usize,
    pub removed_parts: usize,
    /// Prompts still waiting in the durable inbox. They were admitted against a
    /// transcript that no longer exists; they are kept rather than silently
    /// dropped, but the caller has to be able to say so.
    pub pending_prompts: usize,
    /// Whether this revert can still be taken back.
    ///
    /// Reported rather than left for the caller to work out: a permanent revert
    /// announced only by the absence of an undo button is a surprise, and a
    /// surprise that deletes a conversation.
    #[serde(default)]
    pub undoable: bool,
}

/// Whether a revert would still be undoable once it had run.
///
/// `true` means the point of no return has not been reached and the caller can
/// proceed without asking. It is a *prediction*, not a property of the past, so
/// it is computed before the revert rather than read off the report after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RevertGuard {
    /// The revert can be taken back.
    pub undoable: bool,
    /// How many times this session has been reverted before.
    pub previous_reverts: usize,
}

/// What an undo put back.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct UndoReport {
    pub session: String,
    pub restored_messages: usize,
    pub restored_parts: usize,
}

pub enum Command {
    /// Make sure a turn is running to deliver anything waiting in the inbox.
    Run,
    /// Resume a host-approved, undelivered recovery candidate using its
    /// original durable execution identity.
    Resume {
        execution_id: i64,
    },
    Interrupt,
    SwitchAgent(String),
    SwitchModel(String),
    ReloadConfiguration {
        config: Arc<Config>,
        providers: Arc<dyn crate::provider::ProviderBackend>,
    },
    SetMode(crate::permission::Mode, u64),
    /// Run one host-requested tool call through the session's normal policy
    /// and worker admission path.
    PreflightTool {
        name: String,
        input: serde_json::Value,
        reply: oneshot::Sender<Result<crate::model::Part>>,
    },
    Shutdown,
}

#[derive(Clone)]
pub struct SessionHandle {
    pub id: String,
    tx: mpsc::UnboundedSender<Command>,
    /// Shared with the running actor so an interrupt can be delivered *while a
    /// turn is executing*. Sending `Command::Interrupt` alone is not enough:
    /// the actor only drains its command queue between turns.
    interrupted: Arc<AtomicBool>,
    active_execution_id: Arc<AtomicI64>,
    execution_control: Arc<std::sync::Mutex<()>>,
}

pub type LiveSessions = Arc<std::sync::Mutex<HashMap<String, SessionHandle>>>;

/// Tells a waiter that a session has gone idle.
///
/// The previous implementation polled the database every 500 ms for up to 30 s
/// and then failed, which made a legitimate long turn indistinguishable from a
/// hung one. This is signalled by the turn itself, at the moment it ends.
#[derive(Debug, Default)]
pub struct IdleSignal {
    running: AtomicBool,
    notify: Notify,
}

impl IdleSignal {
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    fn set_running(&self, running: bool) {
        self.running.store(running, Ordering::Release);
        if !running {
            self.notify.notify_waiters();
        }
    }

    async fn wait_idle(&self) {
        loop {
            // Arm before checking: a transition between the check and the await
            // would otherwise be missed and the waiter would sleep forever.
            let notified = self.notify.notified();
            if !self.is_running() {
                return;
            }
            notified.await;
        }
    }
}

async fn await_idle_signal(
    session_id: &str,
    signal: Arc<IdleSignal>,
    timeout: std::time::Duration,
) -> Result<()> {
    tokio::time::timeout(timeout, signal.wait_idle())
        .await
        .map_err(|_| Error::msg(format!("session {session_id} did not become idle in time")))
}

pub struct SessionManager {
    pub config: Arc<Config>,
    configuration: Arc<std::sync::RwLock<Arc<SessionConfiguration>>>,
    /// Where the engine persists what it knows.
    ///
    /// Four ports, one handle. The engine names none of the implementation's
    /// types, so a host that persists sessions its own way can do it.
    pub storage: Arc<Storage>,
    pub bus: Bus,
    pub providers: Arc<dyn crate::provider::ProviderBackend>,
    pub tools: Arc<ToolRegistry>,
    /// Executes calls only after the session runner has admitted them.
    tool_executor: Arc<dyn ToolExecutor>,
    /// Supplies per-turn repository context without baking a host process
    /// launch policy into the session engine.
    repo_state_provider: Arc<dyn crate::vcs::RepoStateProvider>,
    workspace_context_provider: Option<Arc<dyn crate::workspace::WorkspaceContextProvider>>,
    instruction_workspace_fs: Option<Arc<dyn crate::tool::WorkspaceFs>>,
    tool_workspace_fs_provider: Option<Arc<dyn crate::tool::WorkspaceFsProvider>>,
    tool_output_store: Option<Arc<dyn crate::tool::ToolOutputStore>>,
    host_prompt_instructions: Arc<str>,
    prompt_layers: Arc<std::sync::RwLock<Arc<crate::prompt::PromptLayers>>>,
    session_prompt_layers: Arc<std::sync::RwLock<HashMap<String, crate::prompt::PromptLayers>>>,
    session_instruction_overrides:
        Arc<std::sync::RwLock<HashMap<String, Vec<crate::instructions::Instruction>>>>,
    pub permissions: Arc<Permissions>,
    /// Where the user can be asked something. Built from the bus rather than
    /// passed in, because it is the bus that carries questions to whichever
    /// front end is listening and nothing else configures it.
    pub interaction: Arc<crate::interaction::Interaction>,

    pub cwd: PathBuf,
    pub workspace_root: PathBuf,
    workspace_enabled: bool,
    /// Who the host is.
    pub identity: Arc<crate::identity::Identity>,
    live: LiveSessions,
    idle: Arc<std::sync::Mutex<HashMap<String, Arc<IdleSignal>>>>,
    /// Raised before shutdown commands are sent. The actor only drains commands
    /// between turns, so this, not a command, is what a turn in flight can
    /// observe.
    shutting_down: Arc<AtomicBool>,
}

#[derive(Clone)]
struct SessionConfiguration {
    config: Arc<Config>,
    providers: Arc<dyn crate::provider::ProviderBackend>,
}

/// What a notifier needs: the queue to admit into, and the bus to report on.
///
/// A narrower handle than [`SessionManager`] on purpose. A completion notice
/// runs on the shell's task, not inside a turn, and handing it the whole manager
/// would make it look like it could start one.
#[derive(Clone)]
pub struct SessionManagerRef {
    /// The durable prompt queue.
    pub inbox: Arc<dyn crate::log::Inbox>,
    pub bus: Bus,
    prompt_layers: Arc<std::sync::RwLock<Arc<crate::prompt::PromptLayers>>>,
    session_prompt_layers: Arc<std::sync::RwLock<HashMap<String, crate::prompt::PromptLayers>>>,
}

impl SessionManagerRef {
    /// Admits a prompt without starting a turn.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Json`] if the prompt could not be
    /// serialised, and [`crate::error::Error::Storage`] if the queue rejected
    /// the write.
    pub fn admit(
        &self,
        session_id: &str,
        input: &PromptInput,
        delivery: Delivery,
    ) -> Result<Option<String>> {
        let id = input.id.clone().unwrap_or_else(crate::id::inbox);
        let mut record = input.clone();
        record.id = Some(id.clone());
        if record.prompt_layers.is_none() {
            record.prompt_layers = Some(
                self.session_prompt_layers
                    .read()
                    .unwrap_or_else(|error| error.into_inner())
                    .get(session_id)
                    .cloned()
                    .unwrap_or_else(|| {
                        self.prompt_layers
                            .read()
                            .unwrap_or_else(|error| error.into_inner())
                            .as_ref()
                            .clone()
                    }),
            );
        }
        let payload = serde_json::to_string(&record)?;
        let inserted = self.inbox.admit_prompt(
            &id,
            session_id,
            &payload,
            None,
            delivery,
            crate::time::now_ms_i64(),
        )?;
        if inserted {
            self.bus.publish(
                kind::SESSION_INBOX_ENQUEUED,
                Some(session_id),
                json!({"inbox_id": id, "type": "prompt", "delivery": delivery.as_str()}),
            );
            Ok(Some(id))
        } else {
            Ok(None)
        }
    }
}
impl SessionManager {
    /// Builds a manager over a host's wiring.
    ///
    /// Everything the engine needs is passed in, and nothing is looked up: the
    /// configuration, the persistence ports, the bus, the providers, the tools, the
    /// permissions, the workspace and the identity.
    ///
    /// # Examples
    ///
    /// The whole of it, over the engine's own in-memory ports:
    ///
    /// ```ignore
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use neurust_core::bus::Bus;
    /// use neurust_core::catalog::Catalog;
    /// use neurust_core::config::Config;
    /// use neurust_core::identity::Identity;
    /// use neurust_core::memory::Memory;
    /// use neurust_core::permission::{Mode, Permissions};
    /// use neurust_providers::provider::registry::Registry;
    /// use neurust_core::session::{CreateOptions, SessionManager};
    /// use neurust_core::tool::ToolRegistry;
    /// use std::sync::Arc;
    ///
    /// let identity = Arc::new(Identity::anonymous());
    /// let memory = Arc::new(Memory::new());
    /// let storage = neurust_core::memory::storage(&memory);
    /// let config = Arc::new(Config::default());
    ///
    /// // One bus behind everything, so a durable fact is recorded before it
    /// // is broadcast.
    /// let bus = Bus::with_log(64, storage.log().clone());
    /// let permissions = Arc::new(Permissions::new(
    ///     &config,
    ///     "prj_1",
    ///     "/w",
    ///     Mode::DenyAll,
    ///     bus.clone(),
    ///     storage.permissions().clone(),
    /// ));
    ///
    /// let manager = SessionManager::new(
    ///     Arc::clone(&config),
    ///     Arc::clone(&storage),
    ///     bus,
    ///     Arc::new(Registry::build(&config, Catalog::bundled(), &identity)),
    ///     Arc::new(ToolRegistry::new(Vec::new())),
    ///     permissions,
    ///     std::path::PathBuf::from("/w"),
    ///     std::path::PathBuf::from("/w"),
    ///     identity,
    /// );
    ///
    /// let tokio = tokio::runtime::Runtime::new()?;
    /// let session = tokio.block_on(manager.create(CreateOptions::default()))?;
    /// assert!(!session.id.is_empty());
    /// # Ok(())
    /// # }
    /// ```
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: Arc<Config>,
        storage: Arc<Storage>,
        bus: Bus,
        providers: Arc<dyn crate::provider::ProviderBackend>,
        tools: Arc<ToolRegistry>,
        permissions: Arc<Permissions>,
        cwd: PathBuf,
        workspace_root: PathBuf,
        identity: Arc<crate::identity::Identity>,
    ) -> Self {
        let interaction = Arc::new(crate::interaction::Interaction::new(bus.clone()));
        SessionManager {
            configuration: Arc::new(std::sync::RwLock::new(Arc::new(SessionConfiguration {
                config: Arc::clone(&config),
                providers: Arc::clone(&providers),
            }))),
            config,
            storage,
            bus,
            providers,
            tools,
            tool_executor: Arc::new(InProcessToolExecutor),
            repo_state_provider: Arc::new(crate::vcs::UnavailableRepoStateProvider),
            workspace_context_provider: None,
            instruction_workspace_fs: None,
            tool_workspace_fs_provider: None,
            tool_output_store: None,
            host_prompt_instructions: Arc::from(""),
            prompt_layers: Arc::new(std::sync::RwLock::new(Arc::new(
                crate::prompt::PromptLayers::default(),
            ))),
            session_prompt_layers: Arc::new(std::sync::RwLock::new(HashMap::new())),
            session_instruction_overrides: Arc::new(std::sync::RwLock::new(HashMap::new())),
            permissions,
            interaction,
            cwd,
            workspace_root,
            workspace_enabled: true,
            identity,
            live: Arc::new(std::sync::Mutex::new(HashMap::new())),
            idle: Arc::new(std::sync::Mutex::new(HashMap::new())),
            shutting_down: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Creates a session manager without a workspace, repository, or automatic
    /// project discovery. Registered tools still receive no filesystem
    /// capability unless the host explicitly installs one.
    #[allow(clippy::too_many_arguments)]
    pub fn new_without_workspace(
        config: Arc<Config>,
        storage: Arc<Storage>,
        bus: Bus,
        providers: Arc<dyn crate::provider::ProviderBackend>,
        tools: Arc<ToolRegistry>,
        permissions: Arc<Permissions>,
        identity: Arc<crate::identity::Identity>,
    ) -> Self {
        Self::new(
            config,
            storage,
            bus,
            providers,
            tools,
            permissions,
            PathBuf::new(),
            PathBuf::new(),
            identity,
        )
        .without_workspace()
    }

    /// Disables project discovery on an existing manager. Use this for hosts
    /// whose sessions have no filesystem workspace.
    #[must_use]
    pub fn without_workspace(mut self) -> Self {
        self.workspace_enabled = false;
        self
    }

    /// Returns a host service snapshot for integrations that need to create a
    /// child session or subagent host.
    ///
    /// The returned handle shares this manager's stores, tools, permissions,
    /// shutdown signal. Its configuration snapshot is
    /// isolated from later reloads, matching the configuration lifetime of a
    /// session actor created at the same point.
    #[must_use]
    pub fn services_snapshot(&self) -> Arc<SessionServices> {
        let configuration =
            self.configuration.read().unwrap_or_else(|error| error.into_inner()).clone();
        Arc::new(SessionServices {
            configuration: Arc::new(std::sync::RwLock::new(configuration)),
            storage: Arc::clone(&self.storage),
            bus: self.bus.clone(),
            tools: Arc::clone(&self.tools),
            tool_executor: Arc::clone(&self.tool_executor),
            repo_state_provider: Arc::clone(&self.repo_state_provider),
            workspace_context_provider: self.workspace_context_provider.clone(),
            instruction_workspace_fs: self.instruction_workspace_fs.clone(),
            tool_workspace_fs_provider: self.tool_workspace_fs_provider.clone(),
            tool_output_store: self.tool_output_store.clone(),
            host_prompt_instructions: Arc::clone(&self.host_prompt_instructions),
            prompt_layers: Arc::clone(&self.prompt_layers),
            session_prompt_layers: Arc::clone(&self.session_prompt_layers),
            session_instruction_overrides: Arc::clone(&self.session_instruction_overrides),
            permissions: Arc::clone(&self.permissions),
            interaction: Arc::clone(&self.interaction),
            cwd: self.cwd.clone(),
            workspace_root: self.workspace_root.clone(),
            workspace_enabled: self.workspace_enabled,
            identity: Arc::clone(&self.identity),
            shutting_down: Arc::clone(&self.shutting_down),
        })
    }

    /// Replaces the compatibility in-process executor for this manager.
    ///
    /// The executor does not bypass session admission or durable result
    /// recording. Installing an executor does not itself guarantee sandboxing;
    /// the host must only select an implementation whose controls it verifies.
    #[must_use]
    pub fn with_tool_executor(mut self, executor: Arc<dyn ToolExecutor>) -> Self {
        self.tool_executor = executor;
        self
    }

    /// Replaces the compatibility Git subprocess with a host-owned repository
    /// context provider, such as one backed by the verified worker sandbox.
    #[must_use]
    pub fn with_repo_state_provider(
        mut self,
        provider: Arc<dyn crate::vcs::RepoStateProvider>,
    ) -> Self {
        self.repo_state_provider = provider;
        self
    }

    /// Installs the optional host-owned project discovery component.
    #[must_use]
    pub fn with_workspace_context_provider(
        mut self,
        provider: Arc<dyn crate::workspace::WorkspaceContextProvider>,
    ) -> Self {
        self.workspace_context_provider = Some(provider);
        self
    }

    /// Installs the descriptor-backed workspace capability used for
    /// project instruction discovery. Child sessions inherit the capability.
    #[must_use]
    pub fn with_instruction_workspace_fs(
        mut self,
        workspace_fs: Arc<dyn crate::tool::WorkspaceFs>,
    ) -> Self {
        self.instruction_workspace_fs = Some(workspace_fs);
        self
    }

    /// Installs a host-controlled filesystem capability for ordinary tool
    /// execution. This is intentionally separate from the capability used to
    /// discover project instructions: reading prompt context does not grant
    /// tools authority to modify workspace files.
    #[must_use]
    pub fn with_tool_workspace_fs_provider(
        mut self,
        provider: Arc<dyn crate::tool::WorkspaceFsProvider>,
    ) -> Self {
        self.tool_workspace_fs_provider = Some(provider);
        self
    }

    /// Installs host-owned storage for oversized tool output. With no store,
    /// oversized output is truncated and never persisted by the engine.
    #[must_use]
    pub fn with_tool_output_store(mut self, store: Arc<dyn crate::tool::ToolOutputStore>) -> Self {
        self.tool_output_store = Some(store);
        self
    }

    /// Adds product-specific instructions supplied by the embedding host to
    /// the stable system prompt for sessions created by this manager.
    #[must_use]
    pub fn with_host_prompt_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.host_prompt_instructions = Arc::from(instructions.into());
        self
    }

    /// Installs validated host-managed prompt overlays for new and future turns.
    #[must_use]
    pub fn with_prompt_layers(mut self, layers: crate::prompt::PromptLayers) -> Self {
        if layers.validate().is_ok() {
            self.prompt_layers = Arc::new(std::sync::RwLock::new(Arc::new(layers)));
        }
        self
    }

    /// Replaces host prompt overlays for new turns in all live sessions.
    ///
    /// A turn already assembling a provider request keeps the snapshot it
    /// started with. The next turn reads the replacement through the shared
    /// lock, which lets a daemon reload apply without rebuilding actors.
    pub fn reload_prompt_layers(&self, layers: crate::prompt::PromptLayers) -> bool {
        if layers.validate().is_err() {
            return false;
        }
        *self.prompt_layers.write().unwrap_or_else(|error| error.into_inner()) = Arc::new(layers);
        true
    }

    /// Replaces the prompt overlays for one durable session. The value is
    /// persisted with the session store and is captured on future admissions.
    pub async fn set_session_prompt_layers(
        &self,
        session_id: &str,
        layers: crate::prompt::PromptLayers,
    ) -> Result<()> {
        self.get(session_id).await?;
        layers.validate()?;
        self.session_prompt_layers
            .write()
            .unwrap_or_else(|error| error.into_inner())
            .insert(session_id.to_owned(), layers.clone());
        self.storage.state().kv_set(
            &format!("neurust.session_prompt_layers.v1:{session_id}"),
            &serde_json::to_value(layers)?,
        )?;
        Ok(())
    }

    /// Clears the prompt overlays for one durable session.
    pub async fn clear_session_prompt_layers(&self, session_id: &str) -> Result<()> {
        self.get(session_id).await?;
        self.session_prompt_layers
            .write()
            .unwrap_or_else(|error| error.into_inner())
            .remove(session_id);
        self.storage
            .state()
            .kv_remove(&format!("neurust.session_prompt_layers.v1:{session_id}"))?;
        Ok(())
    }

    /// Returns the prompt overlays that will be captured for a future prompt.
    #[must_use]
    pub fn session_prompt_layers(&self, session_id: &str) -> Arc<crate::prompt::PromptLayers> {
        if let Some(layers) = self
            .session_prompt_layers
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .get(session_id)
            .cloned()
        {
            return Arc::new(layers);
        }
        Arc::clone(&self.prompt_layers.read().unwrap_or_else(|error| error.into_inner()))
    }

    /// Installs a reloaded workspace configuration for newly created sessions
    /// and queues the same provider/config generation for live actors. Actors
    /// apply the replacement only after their current turn has ended.
    pub fn reload_configuration(
        &self,
        config: Arc<Config>,
        providers: Arc<dyn crate::provider::ProviderBackend>,
    ) {
        *self.configuration.write().unwrap_or_else(|error| error.into_inner()) =
            Arc::new(SessionConfiguration {
                config: Arc::clone(&config),
                providers: Arc::clone(&providers),
            });
        let handles = self
            .live
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .values()
            .cloned()
            .collect::<Vec<_>>();
        for handle in handles {
            let _ = handle.tx.send(Command::ReloadConfiguration {
                config: Arc::clone(&config),
                providers: Arc::clone(&providers),
            });
        }
    }

    /// Creates a session row and starts its actor.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store rejected the write.
    pub async fn create(&self, options: CreateOptions) -> Result<Session> {
        self.ensure_accepting_work()?;
        let configuration =
            self.configuration.read().unwrap_or_else(|error| error.into_inner()).clone();
        let config = &configuration.config;
        let agents = crate::agent::load(config);
        let project_id = self.storage.transcript().ensure_project(&self.cwd.to_string_lossy())?;
        let agent_id = options
            .agent
            .clone()
            .filter(|id| crate::agent::get(&agents, id).is_some())
            .unwrap_or_else(|| crate::agent::default_id(config, &agents));
        let configured_model = options
            .model
            .clone()
            .or_else(|| crate::agent::get(&agents, &agent_id).and_then(|agent| agent.model.clone()))
            .or_else(|| config.model.clone())
            .or_else(|| {
                configuration
                    .providers
                    .default_model(&config.provider_settings())
                    .map(|model| model.to_string_ref())
            });

        let now = crate::time::now_ms_i64();
        let session = Session {
            id: options.id.unwrap_or_else(crate::id::session),
            parent_id: options.parent_id,
            forked_from: options.forked_from,
            project_id,
            title: options.title,
            agent_id: Some(agent_id),
            model_ref: configured_model,
            permission_mode: options.permission_mode.unwrap_or_else(|| self.permissions.mode()),
            policy_generation: 0,
            pinned: false,
            created_at: now,
            updated_at: now,
            archived_at: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        self.storage.transcript().create_session(&session)?;
        self.start_actor(session.clone())?;
        self.bus.publish(kind::SESSION_CREATED, Some(&session.id), &session);
        Ok(session)
    }

    /// Reads one session by id.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::SessionNotFound`] if the session is not in the store, and [`crate::error::Error::Storage`] if the store could not be read.
    pub async fn get(&self, id: &str) -> Result<Session> {
        let session = self
            .storage
            .transcript()
            .session(id)?
            .ok_or_else(|| Error::SessionNotFound { session: id.to_string() })?;
        let key = format!("neurust.session_prompt_layers.v1:{id}");
        let missing = !self
            .session_prompt_layers
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .contains_key(id);
        if missing
            && let Some(value) = self.storage.state().kv_get(&key)?
            && let Ok(layers) = serde_json::from_value::<crate::prompt::PromptLayers>(value)
            && layers.validate().is_ok()
        {
            self.session_prompt_layers
                .write()
                .unwrap_or_else(|error| error.into_inner())
                .insert(id.to_owned(), layers);
        }
        Ok(session)
    }

    /// Installs or clears a host-owned tool policy for one durable session.
    ///
    /// Hosts must resolve the policy from trusted configuration. Do not expose
    /// this method through a client request that accepts arbitrary grants.
    pub async fn set_session_tool_access_policy(
        &self,
        session_id: &str,
        policy: Option<crate::permission::ToolAccessPolicy>,
    ) -> Result<()> {
        self.get(session_id).await?;
        self.permissions.set_session_tool_access_policy(session_id, policy);
        Ok(())
    }

    /// Installs host-snapshotted instruction files for one session. Neurust
    /// uses their content directly and never opens the supplied paths.
    pub async fn set_session_instruction_overrides(
        &self,
        session_id: &str,
        instructions: Vec<crate::instructions::Instruction>,
    ) -> Result<()> {
        self.get(session_id).await?;
        self.session_instruction_overrides
            .write()
            .unwrap_or_else(|error| error.into_inner())
            .insert(session_id.to_owned(), instructions);
        Ok(())
    }

    /// Installs the host-persisted interactive session egress allowlist.
    pub async fn set_session_egress_allowlist(
        &self,
        session_id: &str,
        destinations: Vec<crate::tool::NetworkDestination>,
    ) -> Result<()> {
        self.get(session_id).await?;
        self.permissions.set_session_egress_allowlist(session_id, destinations);
        Ok(())
    }

    /// Reads the durable per-capability sandbox selections for one session.
    pub async fn session_sandbox_modes(
        &self,
        session_id: &str,
    ) -> Result<std::collections::BTreeMap<String, crate::permission::SandboxSelection>> {
        self.get(session_id).await?;
        self.storage.session_policy().session_sandbox_modes(session_id)
    }

    /// Replaces the durable per-capability sandbox selections for future turns.
    pub async fn set_session_sandbox_modes(
        &self,
        session_id: &str,
        modes: std::collections::BTreeMap<String, crate::permission::SandboxSelection>,
    ) -> Result<u64> {
        self.get(session_id).await?;
        let generation =
            self.storage.session_policy().set_session_sandbox_modes(session_id, modes)?;
        self.bus.publish(
            kind::SESSION_UPDATED,
            Some(session_id),
            json!({"policy_generation": generation}),
        );
        Ok(generation)
    }

    /// The sessions of this project, most recently updated first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store could not be read.
    pub async fn list(&self, limit: usize) -> Result<Vec<Session>> {
        let project = self.storage.transcript().ensure_project(&self.cwd.to_string_lossy())?;
        self.storage.transcript().sessions(&project, limit)
    }

    /// Admits a prompt to the durable inbox and makes sure a turn is running.
    ///
    /// The inbox is the queue: admitting while a turn is in flight needs no
    /// in-memory bookkeeping, because the running turn picks the item up at its
    /// next step boundary, and a mid-turn prompt survives a crash.
    ///
    /// The prompt is admitted even when nothing persists it: a host with no log
    /// still gets its turn, and the bus says whether it is durable so a caller
    /// that needs survival can check.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the queue rejected the write.
    pub async fn prompt(&self, session_id: &str, input: PromptInput) -> Result<()> {
        let delivery = input.delivery;
        self.submit(session_id, &input, delivery).await
    }

    /// Admits a prompt that waits for the current turn to end.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the queue rejected the write.
    pub async fn queue(&self, session_id: &str, input: PromptInput) -> Result<()> {
        self.submit(session_id, &input, Delivery::Queue).await
    }

    /// Changes a session's mode and admits a prompt under that same policy snapshot.
    ///
    /// The inbox implementation must provide atomic mode-and-prompt admission.
    /// This is for hosts whose request selects the durable mode as part of
    /// submitting a prompt; it prevents concurrent requests from borrowing
    /// each other's permission mode.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error`] if the policy snapshot or prompt could
    /// not be admitted, or the session could not be resumed.
    pub async fn prompt_with_mode(
        &self,
        session_id: &str,
        input: PromptInput,
        mode: crate::permission::Mode,
    ) -> Result<()> {
        let delivery = input.delivery;
        self.submit_with_mode(session_id, &input, delivery, mode).await
    }

    /// Queues a prompt and changes the session mode in the same admission operation.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error`] if the policy snapshot or prompt could
    /// not be admitted, or the session could not be resumed.
    pub async fn queue_with_mode(
        &self,
        session_id: &str,
        input: PromptInput,
        mode: crate::permission::Mode,
    ) -> Result<()> {
        self.submit_with_mode(session_id, &input, Delivery::Queue, mode).await
    }

    async fn submit(
        &self,
        session_id: &str,
        input: &PromptInput,
        delivery: Delivery,
    ) -> Result<()> {
        self.admit(session_id, input, delivery)?;
        self.resume(session_id).await
    }

    async fn submit_with_mode(
        &self,
        session_id: &str,
        input: &PromptInput,
        delivery: Delivery,
        mode: crate::permission::Mode,
    ) -> Result<()> {
        if let Some(generation) = self.admit_with_mode(session_id, input, delivery, mode)? {
            let handle = self.actor(session_id).await?;
            handle
                .tx
                .send(Command::SetMode(mode, generation))
                .map_err(|_| Error::msg("session is no longer running"))?;
        }
        self.resume(session_id).await
    }

    fn admit_with_mode(
        &self,
        session_id: &str,
        input: &PromptInput,
        delivery: Delivery,
        mode: crate::permission::Mode,
    ) -> Result<Option<u64>> {
        let id = input.id.clone().unwrap_or_else(crate::id::inbox);
        let mut record = input.clone();
        record.id = Some(id.clone());
        if record.prompt_layers.is_none() {
            record.prompt_layers = Some(self.session_prompt_layers(session_id).as_ref().clone());
        }
        let payload = serde_json::to_string(&record)?;
        let generation = self.storage.inbox().admit_prompt_with_mode(
            &id,
            session_id,
            &payload,
            None,
            delivery,
            mode,
            crate::time::now_ms_i64(),
        )?;
        if generation.is_some() {
            self.bus.publish(
                kind::SESSION_INBOX_ENQUEUED,
                Some(session_id),
                json!({"inbox_id": id, "type": "prompt", "delivery": delivery.as_str()}),
            );
        }
        Ok(generation)
    }

    /// Admits a prompt without starting a turn. Useful for batch submission.
    ///
    /// Returns the durable inbox id, or `None` when this id was already
    /// admitted, re-submitting is a no-op, not a duplicate.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Json`] if the prompt could not be
    /// serialised, and [`crate::error::Error::Storage`] if the queue rejected
    /// the write.
    pub fn admit(
        &self,
        session_id: &str,
        input: &PromptInput,
        delivery: Delivery,
    ) -> Result<Option<String>> {
        let id = input.id.clone().unwrap_or_else(crate::id::inbox);
        let mut record = input.clone();
        record.id = Some(id.clone());
        if record.prompt_layers.is_none() {
            record.prompt_layers = Some(self.session_prompt_layers(session_id).as_ref().clone());
        }
        let payload = serde_json::to_string(&record)?;
        let inserted = self.storage.inbox().admit_prompt(
            &id,
            session_id,
            &payload,
            None,
            delivery,
            crate::time::now_ms_i64(),
        )?;
        if !inserted {
            return Ok(None);
        }
        self.bus.publish(
            kind::SESSION_INBOX_ENQUEUED,
            Some(session_id),
            json!({"inbox_id": id, "type": "prompt", "delivery": delivery.as_str()}),
        );
        Ok(Some(id))
    }

    /// Admits a compaction request. Like a prompt, it waits in the durable inbox
    /// when a turn is running rather than in a field the actor has to remember.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store rejected the write.
    pub fn admit_compaction(&self, session_id: &str) -> Result<Option<String>> {
        let id = crate::id::inbox();
        let inserted = self.storage.inbox().admit(
            &id,
            session_id,
            "compaction",
            "{}",
            None,
            Delivery::Steer,
            crate::time::now_ms_i64(),
        )?;
        if inserted {
            self.bus.publish(
                kind::SESSION_INBOX_ENQUEUED,
                Some(session_id),
                json!({"inbox_id": id, "type": "compaction", "delivery": "steer"}),
            );
        }
        Ok(inserted.then_some(id))
    }

    /// Cancels a prompt that has not been delivered yet.
    ///
    /// Returns `false` when the item was already delivered: a prompt the model
    /// has seen cannot be un-sent, and reporting otherwise would be a lie.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store rejected the write.
    pub fn cancel_inbox_item(&self, session_id: &str, inbox_id: &str) -> Result<bool> {
        let cancelled =
            self.storage.inbox().cancel(inbox_id, session_id, crate::time::now_ms_i64())?;
        if cancelled {
            self.bus.publish(
                kind::SESSION_INBOX_CANCELLED,
                Some(session_id),
                json!({"inbox_id": inbox_id}),
            );
        }
        Ok(cancelled)
    }

    /// Re-routes a pending prompt between `steer` and `queue`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the queue rejected the
    /// write.
    pub fn set_inbox_delivery(
        &self,
        session_id: &str,
        inbox_id: &str,
        delivery: Delivery,
    ) -> Result<bool> {
        let changed = self.storage.inbox().set_delivery(inbox_id, session_id, delivery)?;
        if changed {
            self.bus.publish(
                kind::SESSION_INBOX_DELIVERY_CHANGED,
                Some(session_id),
                json!({"inbox_id": inbox_id, "delivery": delivery.as_str()}),
            );
        }
        Ok(changed)
    }

    /// Prompts still waiting to be delivered, in the order they will be.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store could not be read.
    pub fn inbox(&self, session_id: &str) -> Result<Vec<InboxItem>> {
        self.storage.inbox().items(session_id)
    }

    /// Nudges the actor so anything waiting gets a turn.
    ///
    /// Public because admitting without starting is legitimate, batch
    /// submission, recovery, tests that need to line the session up first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] describing what was refused.
    pub async fn resume(&self, session_id: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
        handle.tx.send(Command::Run).map_err(|_| Error::msg("session is no longer running"))
    }

    /// Runs one host-requested tool call through the session's ordinary
    /// permission, sandbox, and worker path. The tool result is still recorded
    /// in the transcript and can raise normal interactive permission prompts.
    pub async fn preflight_tool(
        &self,
        session_id: &str,
        name: &str,
        input: serde_json::Value,
    ) -> Result<crate::model::Part> {
        let handle = self.actor(session_id).await?;
        let (reply, result) = oneshot::channel();
        handle
            .tx
            .send(Command::PreflightTool { name: name.to_owned(), input, reply })
            .map_err(|_| Error::msg("session is no longer running"))?;
        result.await.map_err(|_| Error::msg("session ended before tool preflight completed"))?
    }

    /// Stops the session's running turn.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] describing what was refused.
    pub async fn interrupt(&self, session_id: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
        // Raise the flag first: the actor may be mid-turn and will not reach its
        // command queue until the turn ends.
        handle.interrupted.store(true, Ordering::SeqCst);
        handle
            .tx
            .send(Command::Interrupt)
            .map_err(|_| Error::msg("session is no longer running"))?;

        // Cancellation intent is not completion. Descendants inherit the
        // parent's in-process interrupt flag and persist their own terminal
        // interruption only after they stop. The intent event remains useful
        // if shutdown lands before that acknowledgement.
        let mut descendants = self.storage.transcript().children_of(session_id)?;
        while let Some(child) = descendants.pop() {
            // A recovered actor has no inherited process-local ancestor flags.
            // Signal every currently hosted descendant directly as well as
            // recording the durable request below.
            let child_handle =
                self.live.lock().unwrap_or_else(|error| error.into_inner()).get(&child.id).cloned();
            if let Some(handle) = child_handle {
                handle.interrupted.store(true, Ordering::SeqCst);
                handle.tx.send(Command::Interrupt).ok();
            }
            if let Some(claim) = self
                .storage
                .log()
                .execution_claims()?
                .into_iter()
                .find(|claim| claim.session_id == child.id)
            {
                self.bus.publish_checked(
                    kind::SESSION_EXECUTION_CANCEL_REQUESTED,
                    &child.id,
                    serde_json::json!({"execution_id": claim.execution_id, "cause": "parent_cancel"}),
                )?;
            }
            descendants.extend(self.storage.transcript().children_of(&child.id)?);
        }
        Ok(())
    }

    /// Interrupts only when `execution_id` is still the active execution in
    /// this actor. The short control lock makes the identity check and stop
    /// request atomic with the runner changing execution IDs between turns.
    pub async fn interrupt_execution(&self, session_id: &str, execution_id: i64) -> Result<bool> {
        let handle = self.actor(session_id).await?;
        let _control = handle.execution_control.lock().unwrap_or_else(|error| error.into_inner());
        if handle.active_execution_id.load(Ordering::SeqCst) != execution_id {
            return Ok(false);
        }
        handle.interrupted.store(true, Ordering::SeqCst);
        handle
            .tx
            .send(Command::Interrupt)
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(true)
    }

    /// Compacts the session's transcript, summarising the part that no longer fits.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store rejected the write.
    pub async fn compact(&self, session_id: &str) -> Result<()> {
        if !self.bus.is_durable() {
            return Err(Error::msg(
                "the session bus has no store: the compaction would not be persisted",
            ));
        }
        self.admit_compaction(session_id)?;
        self.resume(session_id).await
    }

    /// Changes the agent the session runs under.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] describing what was refused.
    pub async fn switch_agent(&self, session_id: &str, agent_id: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
        handle
            .tx
            .send(Command::SwitchAgent(agent_id.to_string()))
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    /// Changes the model the session runs under.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] describing what was refused.
    pub async fn switch_model(&self, session_id: &str, model: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
        handle
            .tx
            .send(Command::SwitchModel(model.to_string()))
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    /// Changes the durable permission mode used by future turns.
    ///
    /// The mode is persisted before the actor command is queued. A turn already
    /// running keeps the mode snapshot in its `SessionActor` until that turn ends.
    pub async fn set_mode(&self, session_id: &str, mode: crate::permission::Mode) -> Result<u64> {
        let current = self.get(session_id).await?;
        if current.permission_mode == mode {
            return Ok(current.policy_generation);
        }
        let generation = self.storage.transcript().set_session_mode(session_id, mode)?;
        let handle = self.actor(session_id).await?;
        handle
            .tx
            .send(Command::SetMode(mode, generation))
            .map_err(|_| Error::msg("session is no longer running"))?;
        self.bus.publish(
            kind::SESSION_UPDATED,
            Some(session_id),
            json!({"permission_mode": mode, "policy_generation": generation}),
        );
        Ok(generation)
    }

    /// Reads the durable event log for a session.
    ///
    /// `after` is a sequence cursor, not a timestamp. The returned `cursor` is the
    /// position to resume from; passing it back yields only what is new, which is
    /// how a follower bridges the gap between a replay and the live stream.
    ///
    /// Synchronous on purpose: this is a store read, and making it `async` forces
    /// every caller into a runtime context it may not have.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store could not be read.
    pub fn replay(&self, session_id: &str, after: i64) -> Result<EventPage> {
        self.storage.log().read_after(session_id, after, 1000)
    }

    /// The highest sequence written for a session; `0` when it has no history.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store could not be read.
    pub fn replay_cursor(&self, session_id: &str) -> Result<i64> {
        self.storage.log().cursor(session_id)
    }

    /// Captures the replay position and persistence-failure generation before
    /// prompt admission, so a delayed waiter cannot confuse an earlier failed
    /// start with a later submission.
    pub fn execution_wait_cursor(&self, session_id: &str) -> Result<ExecutionWaitCursor> {
        Ok(ExecutionWaitCursor {
            replay_after: self.storage.log().cursor(session_id)?,
            failure_sequence: self.bus.persistence_failure_sequence(),
        })
    }

    /// Waits for a durable terminal event, using live broadcasts only as wakeup
    /// notifications. Replay is drained page by page, including one final drain
    /// after the broadcast channel closes. A timeout belongs to this caller and
    /// does not interrupt the session.
    pub async fn wait_for_execution(
        &self,
        session_id: &str,
        after: ExecutionWaitCursor,
        timeout: Option<std::time::Duration>,
    ) -> Result<Option<ExecutionOutcome>> {
        let mut events = self.bus.subscribe();
        let deadline = timeout.map(|duration| tokio::time::Instant::now() + duration);
        let mut cursor = after.replay_after;
        let mut execution_id = None;
        let mut receiver_closed = false;

        loop {
            loop {
                let page = self.storage.log().read_after(session_id, cursor, 4096)?;
                if !page.events.is_empty()
                    && (page.cursor <= cursor
                        || page.events.iter().any(|event| event.seq > page.cursor))
                {
                    return Err(Error::msg(
                        "event log pagination did not make valid forward progress",
                    ));
                }
                cursor = page.cursor;
                for event in &page.events {
                    if event.kind == kind::SESSION_EXECUTION_STARTED && execution_id.is_none() {
                        execution_id = Some(event.seq);
                        continue;
                    }
                    if execution_id.is_none() {
                        continue;
                    }
                    let data: serde_json::Value = serde_json::from_str(&event.payload)?;
                    if data.get("execution_id").and_then(serde_json::Value::as_i64) != execution_id
                    {
                        continue;
                    }
                    let outcome = match event.kind.as_str() {
                        kind::SESSION_EXECUTION_SUCCEEDED => Some(ExecutionOutcome::Succeeded),
                        kind::SESSION_EXECUTION_FAILED => {
                            let data: serde_json::Value = serde_json::from_str(&event.payload)?;
                            let error = data
                                .get("error")
                                .and_then(serde_json::Value::as_str)
                                .unwrap_or("session execution failed");
                            if data.get("outcome").and_then(serde_json::Value::as_str)
                                == Some("unknown")
                            {
                                Some(ExecutionOutcome::OutcomeUnknown(error.to_owned()))
                            } else {
                                Some(ExecutionOutcome::Failed(error.to_owned()))
                            }
                        }
                        kind::SESSION_EXECUTION_INTERRUPTED => Some(ExecutionOutcome::Interrupted),
                        _ => None,
                    };
                    if outcome.is_some() {
                        return Ok(outcome);
                    }
                }
                if page.events.is_empty() {
                    break;
                }
            }

            if let Some(failure) = execution_id.and_then(|execution_id| {
                self.bus.execution_persistence_failure(session_id, execution_id)
            }) {
                return Ok(Some(ExecutionOutcome::OutcomeUnknown(format!(
                    "could not persist `{}`: {}",
                    failure.event_kind, failure.error
                ))));
            }
            if execution_id.is_none()
                && let Some(failure) =
                    self.bus.execution_admission_failure(session_id, after.failure_sequence)
            {
                return Err(Error::msg(format!(
                    "could not persist `{}` before execution began: {}",
                    failure.event_kind, failure.error
                )));
            }

            if receiver_closed {
                return Err(Error::msg(
                    "execution outcome is unknown after the event stream closed",
                ));
            }
            let received = if let Some(deadline) = deadline {
                match tokio::time::timeout_at(deadline, events.recv()).await {
                    Ok(received) => received,
                    Err(_) => return Ok(None),
                }
            } else {
                events.recv().await
            };
            match received {
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    receiver_closed = true;
                }
            }
        }
    }

    /// Waits for the execution that actually delivered one durable inbox item.
    /// This remains correct when an already-running execution consumes the
    /// prompt, several prompts share one execution, or a later execution starts
    /// before the caller resumes after admission.
    pub async fn wait_for_submission(
        &self,
        session_id: &str,
        submission_id: &str,
        admission_failure_sequence: u64,
        timeout: Option<std::time::Duration>,
    ) -> Result<Option<ExecutionOutcome>> {
        let mut events = self.bus.subscribe();
        let deadline = timeout.map(|duration| tokio::time::Instant::now() + duration);
        loop {
            let item = self.storage.inbox().item(submission_id, session_id)?;
            if item.as_ref().is_some_and(|item| item.cancelled_at.is_some()) {
                return Err(Error::msg(format!(
                    "submission `{submission_id}` was cancelled before delivery"
                )));
            }
            if let Some(execution_id) = item.as_ref().and_then(|item| item.execution_id)
                && let Some(outcome) = self.execution_outcome(session_id, execution_id)?
            {
                // Delivery is provisional until the execution reaches a
                // terminal state. A pre-consumption failure can release the
                // item and a later execution can acquire it. Re-read the
                // durable inbox row before accepting this execution's result.
                let still_owned =
                    self.storage.inbox().item(submission_id, session_id)?.is_some_and(|item| {
                        item.cancelled_at.is_none() && item.execution_id == Some(execution_id)
                    });
                if still_owned {
                    return Ok(Some(outcome));
                }
            }
            if let Some(failure) =
                self.bus.execution_admission_failure(session_id, admission_failure_sequence)
            {
                return Err(Error::msg(format!(
                    "could not persist `{}` before execution began for submission `{submission_id}`: {}",
                    failure.event_kind, failure.error
                )));
            }
            let received = if let Some(deadline) = deadline {
                match tokio::time::timeout_at(deadline, events.recv()).await {
                    Ok(received) => received,
                    Err(_) => return Ok(None),
                }
            } else {
                events.recv().await
            };
            match received {
                Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                    return Err(Error::msg(
                        "submission outcome is unknown after event stream closed",
                    ));
                }
            }
        }
    }

    /// Resolves the exact execution that durably delivered a submission.
    pub fn submission_execution_id(
        &self,
        session_id: &str,
        submission_id: &str,
    ) -> Result<Option<i64>> {
        Ok(self
            .storage
            .inbox()
            .item(submission_id, session_id)?
            .filter(|item| item.cancelled_at.is_none())
            .and_then(|item| item.execution_id))
    }

    /// Resolves the durable terminal state of one execution ID. A live-process
    /// persistence failure is reported as `OutcomeUnknown`; absence of a
    /// terminal event remains unresolved rather than being inferred from time.
    pub fn execution_outcome(
        &self,
        session_id: &str,
        execution_id: i64,
    ) -> Result<Option<ExecutionOutcome>> {
        if let Some(failure) = self.bus.execution_persistence_failure(session_id, execution_id) {
            return Ok(Some(ExecutionOutcome::OutcomeUnknown(format!(
                "could not persist `{}`: {}",
                failure.event_kind, failure.error
            ))));
        }
        let Some(event) = self.storage.log().execution_terminal_event(session_id, execution_id)?
        else {
            return Ok(None);
        };
        let data: serde_json::Value = serde_json::from_str(&event.payload)?;
        let outcome = match event.kind.as_str() {
            kind::SESSION_EXECUTION_SUCCEEDED => ExecutionOutcome::Succeeded,
            kind::SESSION_EXECUTION_INTERRUPTED => ExecutionOutcome::Interrupted,
            kind::SESSION_EXECUTION_FAILED => {
                let error = data
                    .get("error")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("session execution failed")
                    .to_owned();
                if data.get("outcome").and_then(serde_json::Value::as_str) == Some("unknown") {
                    ExecutionOutcome::OutcomeUnknown(error)
                } else {
                    ExecutionOutcome::Failed(error)
                }
            }
            _ => return Ok(None),
        };
        Ok(Some(outcome))
    }

    /// Rebuilds a session's read model from its durable log.
    ///
    /// This is the recovery path. It clears the projection and replays every event
    /// through the same projector a live subscriber would have seen, so the result
    /// is byte-for-byte what the read model was before, which is the property
    /// that makes the log authoritative.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store rejected the write.
    pub fn rebuild_from_log(&self, session_id: &str) -> Result<usize> {
        self.storage.log().rebuild(session_id)
    }

    /// Stops every session.
    ///
    /// In-flight turns are interrupted, not waited out: a person who quit does
    /// not expect the process to hang until the model finishes, and an
    /// interrupted execution leaves the claim the next startup recovers from.
    ///
    /// The shutdown flag goes up before the commands are sent, because the actor
    /// only drains its command queue between turns; a streaming turn cannot see
    /// a command, but it can see the flag.
    pub async fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        let handles: Vec<SessionHandle> =
            self.live.lock().unwrap_or_else(|err| err.into_inner()).values().cloned().collect();
        for handle in handles {
            // Raise the interrupt before sending: the actor is mid-turn and will
            // not reach its queue until the turn ends.
            handle.interrupted.store(true, Ordering::SeqCst);
            handle.tx.send(Command::Shutdown).ok();
        }
        self.live.lock().unwrap_or_else(|err| err.into_inner()).clear();
        if let Err(error) = self.tool_executor.shutdown().await {
            tracing::warn!(%error, "tool executor resource shutdown failed");
        }
    }

    /// Release resources owned by a session before the host deletes it.
    pub async fn close_session_resources(&self, session_id: &str) -> Result<()> {
        self.tool_executor.close_session(session_id).await
    }

    /// True when a turn is executing for this session right now.
    ///
    /// Deliberately not "a claim exists or an actor is attached": an actor waits
    /// for commands indefinitely, so treating its presence as activity made every
    /// open session look permanently busy.
    #[must_use]
    pub fn is_running(&self, session_id: &str) -> bool {
        self.idle_signal(session_id).is_some_and(|signal| signal.is_running())
    }

    fn idle_signal(&self, session_id: &str) -> Option<Arc<IdleSignal>> {
        self.idle.lock().unwrap_or_else(|err| err.into_inner()).get(session_id).cloned()
    }

    /// Resolves once the session has no turn in flight.
    ///
    /// Signalled by the turn itself rather than polled. The timeout is a backstop
    /// for a genuinely stuck turn, not the mechanism.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if the session did not
    /// go idle before the backstop timeout.
    pub async fn await_idle(&self, session_id: &str) -> Result<()> {
        self.await_idle_timeout(session_id, IDLE_TIMEOUT).await
    }

    /// Resolves once the session has no turn in flight, subject to a caller
    /// supplied timeout suitable for scheduled-run limits.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if the session did not become
    /// idle before `timeout` elapsed.
    pub async fn await_idle_timeout(
        &self,
        session_id: &str,
        timeout: std::time::Duration,
    ) -> Result<()> {
        let Some(signal) = self.idle_signal(session_id) else {
            return Ok(());
        };
        await_idle_signal(session_id, signal, timeout).await
    }

    /// Lists unresolved execution claims for the host to resume or abandon.
    /// This method never starts actors or changes durable execution state.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store rejected the write.
    pub async fn recover(&self) -> Result<Vec<Recovery>> {
        self.recover_for_project(None).await
    }

    /// Lists unresolved execution candidates belonging to one project.
    ///
    /// Shared per-user stores must recover a workspace's sessions without
    /// reopening execution claims owned by another workspace.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Storage`] if the store rejected the write.
    pub async fn recover_project(&self, project_id: &str) -> Result<Vec<Recovery>> {
        self.recover_for_project(Some(project_id)).await
    }

    async fn recover_for_project(&self, project_id: Option<&str>) -> Result<Vec<Recovery>> {
        let mut out = Vec::new();
        for claim in self.storage.log().execution_claims()? {
            // A deleted session takes its claim with it; nothing to reopen.
            let Ok(session) = self.get(&claim.session_id).await else { continue };
            if project_id.is_some_and(|project_id| session.project_id != project_id) {
                continue;
            }
            if self.is_running(&session.id) {
                continue;
            }
            let (may_have_run_work, pending_input_id) = self.recovery_execution(&claim)?;
            let reason = if may_have_run_work {
                "input was delivered; the execution may have produced side effects and must be abandoned as unknown"
            } else {
                "input was not delivered; the host may explicitly resume or abandon this execution"
            };
            out.push(Recovery {
                session: session.id,
                execution_id: claim.execution_id,
                attempt: claim.attempt,
                may_have_run_work,
                pending_inputs: self.storage.inbox().pending_count(&claim.session_id)?,
                pending_input_id,
                reason: reason.to_owned(),
            });
        }
        Ok(out)
    }

    /// Explicitly transfers an undelivered recovery candidate back to the
    /// session actor. Delivered work is never replayable.
    pub async fn resume_recovery(&self, recovery: &Recovery) -> Result<()> {
        if recovery.may_have_run_work {
            return Err(Error::msg("cannot resume an execution whose input may already have run"));
        }
        if self.is_running(&recovery.session) {
            return Err(Error::msg("recovery candidate is already executing"));
        }
        let pending_input_id = recovery
            .pending_input_id
            .as_deref()
            .ok_or_else(|| Error::msg("recovery candidate has no pending input to resume"))?;
        let execution_id = self.bus.resume_execution_claim(
            &recovery.session,
            recovery.execution_id,
            pending_input_id,
        )?;
        self.start_recovered_execution(recovery, execution_id).await
    }

    /// Starts an execution whose durable recovery claim was transferred by the
    /// host in a transaction that also checked host-owned authorization state.
    ///
    /// The host uses this when execution recovery must be fenced by another
    /// durable lease (for example, a scheduled occurrence). A failed actor
    /// start leaves the new execution claim durable for the next recovery pass.
    pub async fn start_recovered_execution(
        &self,
        recovery: &Recovery,
        execution_id: i64,
    ) -> Result<()> {
        if recovery.may_have_run_work {
            return Err(Error::msg("cannot resume an execution whose input may already have run"));
        }
        if execution_id <= recovery.execution_id {
            return Err(Error::msg("recovered execution ID must advance beyond its prior claim"));
        }
        if self.is_running(&recovery.session) {
            return Err(Error::msg("recovery candidate is already executing"));
        }
        let session = self.get(&recovery.session).await?;
        let handle = self.start_actor(session)?;
        handle
            .tx
            .send(Command::Resume { execution_id })
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    /// Explicitly closes a recovery candidate, preserving uncertainty when
    /// input had already been delivered.
    pub fn abandon_recovery(&self, recovery: &Recovery) -> Result<()> {
        self.bus.abandon_execution_claim(
            &recovery.session,
            recovery.execution_id,
            json!({
                "execution_id": recovery.execution_id,
                "outcome": "failed",
                "error": "execution was abandoned by the host before input delivery",
                "cause": "host_abandoned",
            }),
            json!({
                "execution_id": recovery.execution_id,
                "outcome": "unknown",
                "error": "execution was abandoned after input delivery; external effects may have occurred",
                "cause": "host_abandoned",
            }),
        )?;
        Ok(())
    }

    fn recovery_execution(
        &self,
        claim: &crate::log::ExecutionClaim,
    ) -> Result<(bool, Option<String>)> {
        let items = self.storage.inbox().items(&claim.session_id)?;
        let delivered = items.iter().any(|item| {
            item.execution_id == Some(claim.execution_id)
                || (item.execution_id.is_none()
                    && item
                        .delivered_at
                        .is_some_and(|delivered_at| delivered_at >= claim.started_at))
        });
        let pending_input_id =
            items.iter().find(|item| item.is_pending()).map(|item| item.id.clone());
        Ok((delivered, pending_input_id))
    }

    #[must_use]
    pub fn agents(&self) -> Vec<Agent> {
        let configuration =
            self.configuration.read().unwrap_or_else(|error| error.into_inner()).clone();
        crate::agent::load(&configuration.config)
    }

    async fn actor(&self, session_id: &str) -> Result<SessionHandle> {
        self.ensure_accepting_work()?;
        if let Some(handle) =
            self.live.lock().unwrap_or_else(|err| err.into_inner()).get(session_id).cloned()
        {
            return Ok(handle);
        }
        let session = self.get(session_id).await?;
        self.start_actor(session)
    }

    fn ensure_accepting_work(&self) -> Result<()> {
        if self.shutting_down.load(Ordering::SeqCst) {
            return Err(Error::msg("session manager is shutting down"));
        }
        Ok(())
    }

    /// Rebuilds durable delegation depth from the persisted parent chain. The
    /// process-local interrupt flags are deliberately not part of this walk.
    fn delegation_depth(&self, session: &Session) -> Result<u32> {
        let mut depth = 0_u32;
        let mut parent_id = session.parent_id.clone();
        let mut visited = std::collections::HashSet::from([session.id.clone()]);
        while let Some(id) = parent_id {
            if !visited.insert(id.clone()) {
                return Err(Error::msg("session delegation ancestry contains a cycle"));
            }
            let parent = self
                .storage
                .transcript()
                .session(&id)?
                .ok_or_else(|| Error::msg("session delegation parent is unavailable"))?;
            if parent.project_id != session.project_id {
                return Err(Error::msg("session delegation ancestry crosses projects"));
            }
            depth = depth
                .checked_add(1)
                .ok_or_else(|| Error::msg("session delegation depth overflowed"))?;
            parent_id = parent.parent_id;
        }
        Ok(depth)
    }

    fn start_actor(&self, session: Session) -> Result<SessionHandle> {
        let delegation_depth = self.delegation_depth(&session)?;
        let (tx, rx) = mpsc::unbounded_channel();
        let interrupted = Arc::new(AtomicBool::new(false));
        let active_execution_id = Arc::new(AtomicI64::new(0));
        let execution_control = Arc::new(std::sync::Mutex::new(()));

        let idle = self
            .idle
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .entry(session.id.clone())
            .or_insert_with(|| Arc::new(IdleSignal::default()))
            .clone();
        let configuration =
            self.configuration.read().unwrap_or_else(|error| error.into_inner()).clone();
        let handle = SessionHandle {
            id: session.id.clone(),
            tx,
            interrupted: Arc::clone(&interrupted),
            active_execution_id: Arc::clone(&active_execution_id),
            execution_control: Arc::clone(&execution_control),
        };
        // A std mutex is fine here: the lock is held only for a hash insert.
        {
            let mut live = self.live.lock().unwrap_or_else(|err| err.into_inner());
            self.ensure_accepting_work()?;
            if let Some(existing) = live.get(&session.id) {
                return Ok(existing.clone());
            }
            live.insert(session.id.clone(), handle.clone());
        }

        let services = Arc::new(SessionServices {
            configuration: Arc::new(std::sync::RwLock::new(configuration)),
            storage: Arc::clone(&self.storage),
            bus: self.bus.clone(),
            tools: Arc::clone(&self.tools),
            tool_executor: Arc::clone(&self.tool_executor),
            repo_state_provider: Arc::clone(&self.repo_state_provider),
            workspace_context_provider: self.workspace_context_provider.clone(),
            instruction_workspace_fs: self.instruction_workspace_fs.clone(),
            tool_workspace_fs_provider: self.tool_workspace_fs_provider.clone(),
            tool_output_store: self.tool_output_store.clone(),
            host_prompt_instructions: Arc::clone(&self.host_prompt_instructions),
            prompt_layers: Arc::clone(&self.prompt_layers),
            session_prompt_layers: Arc::clone(&self.session_prompt_layers),
            session_instruction_overrides: Arc::clone(&self.session_instruction_overrides),
            permissions: Arc::clone(&self.permissions),
            interaction: Arc::clone(&self.interaction),
            cwd: self.cwd.clone(),
            workspace_root: self.workspace_root.clone(),
            workspace_enabled: self.workspace_enabled,
            identity: Arc::clone(&self.identity),
            shutting_down: Arc::clone(&self.shutting_down),
        });
        let skills = services.discover_skills();
        let runtime = SessionRuntime { services, idle, skills };
        let session_id = session.id.clone();
        tokio::spawn(async move {
            let mut actor = runtime.actor_with_context(session, Vec::new(), delegation_depth);
            actor.active_execution_id = Arc::clone(&active_execution_id);
            actor.execution_control = Arc::clone(&execution_control);
            let active_execution_id = Arc::clone(&actor.active_execution_id);
            let result =
                std::panic::AssertUnwindSafe(actor.run(rx, interrupted)).catch_unwind().await;
            if result.is_err() {
                runtime.idle.set_running(false);
                let execution_id = active_execution_id.load(Ordering::SeqCst);
                record_actor_panic(&runtime.services, &session_id, execution_id);
                tracing::error!(%session_id, "session actor panicked and stopped");
            }
        });
        Ok(handle)
    }
}

fn record_actor_panic(services: &SessionServices, session_id: &str, execution_id: i64) {
    if execution_id <= 0 {
        return;
    }
    let error = "session actor exited unexpectedly; external side effects may have occurred";
    match services.storage.log().execution_claims() {
        Ok(claims)
            if claims.iter().any(|claim| {
                claim.session_id == session_id && claim.execution_id == execution_id
            }) =>
        {
            if let Err(persist_error) = services.bus.publish_checked(
                kind::SESSION_EXECUTION_FAILED,
                session_id,
                serde_json::json!({
                    "execution_id": execution_id,
                    "outcome": "unknown",
                    "error": error,
                    "cause": "actor_exit",
                }),
            ) {
                tracing::error!(%persist_error, %session_id, execution_id, "could not persist unexpected actor exit");
            }
        }
        Ok(_) => {}
        Err(error) => {
            tracing::error!(%error, %session_id, execution_id, "could not verify actor execution ownership; preserving claim");
        }
    }
}

/// One durable execution candidate that the host must explicitly resume or abandon.
#[derive(Clone, Debug, Serialize)]
pub struct Recovery {
    pub session: String,
    /// Durable start-event sequence identifying this execution.
    pub execution_id: i64,
    /// How many executions the session had entered when it was found.
    pub attempt: i32,
    /// Whether the original inbox item was delivered before the process ended.
    /// Delivered work is never eligible for automatic or explicit replay.
    pub may_have_run_work: bool,
    /// Number of durable inbox items still eligible for delivery.
    pub pending_inputs: usize,
    /// One pending input selected for atomic recovery handoff.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pending_input_id: Option<String>,
    /// Plain-language account, shown to the host that must decide what to do.
    pub reason: String,
}

/// Result of one runner invocation. Scheduling information is deliberately
/// separate from the durable execution outcome.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TurnResult {
    pub execution_id: Option<i64>,
    pub outcome: ExecutionOutcome,
    pub deferred_work: bool,
}

/// Terminal state recorded for one execution, as observed through the durable
/// event log rather than inferred from a live broadcast.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionOutcome {
    Succeeded,
    Failed(String),
    Interrupted,
    /// A lifecycle event could not be persisted. Execution may have already
    /// produced external side effects, so retrying it automatically is unsafe.
    OutcomeUnknown(String),
}

/// Replay position paired with a process-local fence for execution-start
/// persistence failures that have no durable event sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionWaitCursor {
    replay_after: i64,
    failure_sequence: u64,
}

impl ExecutionWaitCursor {
    #[must_use]
    pub fn replay_after(self) -> i64 {
        self.replay_after
    }

    #[must_use]
    pub fn failure_sequence(self) -> u64 {
        self.failure_sequence
    }
}

/// Everything a turn needs that a child session inherits unchanged.
///
/// Split out of [`SessionRuntime`] for one reason: a subagent has to be able to
/// run a turn, and it is invoked from inside a tool call that borrows the
/// parent's runtime. Handing the tool an `Arc` to the shared parts, rather than
/// a `Weak` back to a manager, or a reference into the actor, means there is no
/// cycle to leak and no `upgrade()` that can fail at 3am with a tool error
/// nobody can act on.
///
/// The per-session state stays on [`SessionRuntime`]: its own idle signal, its
/// own shutdown flag, its own discovered skills.
#[derive(Clone)]
pub struct SessionServices {
    configuration: Arc<std::sync::RwLock<Arc<SessionConfiguration>>>,
    /// Where the engine persists what it knows.
    pub storage: Arc<Storage>,
    pub bus: Bus,
    pub tools: Arc<ToolRegistry>,
    pub tool_executor: Arc<dyn ToolExecutor>,
    /// Host-selected source for the repository summary attached to each turn.
    pub repo_state_provider: Arc<dyn crate::vcs::RepoStateProvider>,
    /// Optional host-owned project context discovery.
    workspace_context_provider: Option<Arc<dyn crate::workspace::WorkspaceContextProvider>>,
    /// Descriptor-backed workspace capability for bounded project instruction
    /// discovery. Shared with child sessions.
    instruction_workspace_fs: Option<Arc<dyn crate::tool::WorkspaceFs>>,
    /// Filesystem authority used by tool calls, independently of the
    /// instruction-discovery capability above.
    tool_workspace_fs_provider: Option<Arc<dyn crate::tool::WorkspaceFsProvider>>,
    /// Optional host-owned persistence for oversized tool output.
    pub tool_output_store: Option<Arc<dyn crate::tool::ToolOutputStore>>,
    /// Product-specific policy supplied by the embedding host.
    host_prompt_instructions: Arc<str>,
    /// Host-managed system and tool prompt overlays.
    prompt_layers: Arc<std::sync::RwLock<Arc<crate::prompt::PromptLayers>>>,
    session_prompt_layers: Arc<std::sync::RwLock<HashMap<String, crate::prompt::PromptLayers>>>,
    /// Host-snapshotted instruction files scoped to one durable session.
    session_instruction_overrides:
        Arc<std::sync::RwLock<HashMap<String, Vec<crate::instructions::Instruction>>>>,
    pub permissions: Arc<Permissions>,
    /// Where the user can be asked something.
    ///
    /// Separate from `permissions` because a question has no safe default: if
    /// nobody answers a permission we deny, and if nobody answers a question
    /// there is no denial to fall back to. Keeping them apart is what lets each
    /// degrade in the way that is true rather than in the way that is safe for
    /// permissions.
    pub interaction: Arc<crate::interaction::Interaction>,

    pub cwd: PathBuf,
    pub workspace_root: PathBuf,
    workspace_enabled: bool,
    /// Who the host is.
    ///
    /// Carried rather than read from a global so that two hosts in one process
    /// have two identities: two user agents, two sets of paths, two temporary
    /// directories.
    pub identity: Arc<crate::identity::Identity>,
    /// Raised before shutdown commands are sent. Inherited by every child, so a
    /// shutdown stops the whole tree rather than orphaning a running subagent.
    pub shutting_down: Arc<AtomicBool>,
}

impl SessionServices {
    pub(crate) fn discover_skills(&self) -> Vec<crate::skill::Skill> {
        if !self.workspace_enabled {
            return Vec::new();
        }
        let Some(provider) = self.workspace_context_provider.as_ref() else {
            return Vec::new();
        };
        let config_roots = self.config_snapshot().dirs.clone();
        provider.discover_skills(
            &self.cwd,
            &self.workspace_root,
            &self.identity,
            &config_roots,
            self.instruction_workspace_fs.as_deref(),
        )
    }

    #[must_use]
    pub fn config_snapshot(&self) -> Arc<Config> {
        Arc::clone(&self.configuration.read().unwrap_or_else(|error| error.into_inner()).config)
    }

    #[must_use]
    pub fn providers_snapshot(&self) -> Arc<dyn crate::provider::ProviderBackend> {
        Arc::clone(&self.configuration.read().unwrap_or_else(|error| error.into_inner()).providers)
    }

    /// Discovers project instructions through the host's bounded workspace
    /// capability when one is installed.
    #[must_use]
    pub fn project_instructions(&self) -> Vec<crate::instructions::Instruction> {
        if !self.workspace_enabled {
            return Vec::new();
        }
        self.workspace_context_provider.as_ref().map_or_else(Vec::new, |provider| {
            provider.discover_project_instructions(
                &self.cwd,
                &self.workspace_root,
                &self.identity,
                self.instruction_workspace_fs.as_deref(),
            )
        })
    }

    /// Loads configured instruction values through the optional host adapter.
    #[must_use]
    pub fn configured_instructions(&self) -> Vec<crate::instructions::Instruction> {
        let Some(provider) = self.workspace_context_provider.as_ref() else {
            return Vec::new();
        };
        let config = self.config_snapshot();
        let mut roots = config.dirs.clone();
        if self.workspace_enabled {
            roots.push(self.workspace_root.clone());
        }
        provider.discover_configured_instructions(
            &config,
            &roots,
            self.workspace_enabled.then_some(self.workspace_root.as_path()),
            self.instruction_workspace_fs.as_deref(),
        )
    }

    /// Finds exact external instruction files so the session can obtain
    /// approval before the host adapter reads their contents.
    #[must_use]
    pub fn external_instruction_paths(&self) -> Vec<PathBuf> {
        let Some(provider) = self.workspace_context_provider.as_ref() else {
            return Vec::new();
        };
        let config = self.config_snapshot();
        let mut roots = config.dirs.clone();
        if self.workspace_enabled {
            roots.push(self.workspace_root.clone());
        }
        provider.external_instruction_paths(&config, &roots)
    }

    /// Reads one exact external path after the permission layer approves it.
    #[must_use]
    pub fn read_external_instruction(
        &self,
        path: &std::path::Path,
    ) -> Option<crate::instructions::Instruction> {
        self.workspace_context_provider
            .as_ref()
            .and_then(|provider| provider.read_external_instruction(path))
    }

    /// Expands imports through the optional host adapter. Without it, the
    /// engine keeps the supplied instruction values as-is.
    #[must_use]
    pub fn expand_instruction_imports(
        &self,
        instructions: Vec<crate::instructions::Instruction>,
    ) -> Vec<crate::instructions::Instruction> {
        let Some(provider) = self.workspace_context_provider.as_ref() else {
            return instructions;
        };
        let config = self.config_snapshot();
        let mut roots = config.dirs.clone();
        if self.workspace_enabled {
            roots.push(self.workspace_root.clone());
        }
        provider.expand_instruction_imports(
            instructions,
            &roots,
            self.workspace_enabled.then_some(self.workspace_root.as_path()),
            self.instruction_workspace_fs.as_deref(),
        )
    }

    /// Returns the active host prompt overlays for this session.
    #[must_use]
    pub fn prompt_layers(&self) -> Arc<crate::prompt::PromptLayers> {
        Arc::clone(&self.prompt_layers.read().unwrap_or_else(|error| error.into_inner()))
    }

    /// Returns the prompt overlays captured for a session, falling back to the
    /// current host layers when no session override exists.
    #[must_use]
    pub fn prompt_layers_for(&self, session_id: &str) -> Arc<crate::prompt::PromptLayers> {
        if let Some(layers) = self
            .session_prompt_layers
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .get(session_id)
            .cloned()
        {
            return Arc::new(layers);
        }
        self.prompt_layers()
    }

    /// Returns host-snapshotted instructions scoped to one durable session.
    #[must_use]
    pub fn session_instruction_overrides(
        &self,
        session_id: &str,
    ) -> Vec<crate::instructions::Instruction> {
        self.session_instruction_overrides
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .get(session_id)
            .cloned()
            .unwrap_or_default()
    }
}

/// Per-session runtime, shared immutably by the actor task.
pub struct SessionRuntime {
    /// `Deref` so `runtime.cwd` reads the same as it always did. A session
    /// runtime *is* its services, plus the state that belongs to this session
    /// alone; spelling out `runtime.services.cwd` everywhere would say that more
    /// loudly than it is true.
    services: Arc<SessionServices>,
    /// Raised and lowered by the turn, so waiters learn the turn ended without
    /// polling for it.
    pub idle: Arc<IdleSignal>,
    /// Skills available to this session, discovered once at construction.
    skills: Vec<crate::skill::Skill>,
}

impl std::ops::Deref for SessionRuntime {
    type Target = SessionServices;

    fn deref(&self) -> &SessionServices {
        &self.services
    }
}

impl SessionRuntime {
    /// Returns the configuration snapshot installed for this actor.
    #[must_use]
    pub fn config(&self) -> Arc<Config> {
        self.services.config_snapshot()
    }

    /// Returns the provider registry snapshot installed for this actor.
    #[must_use]
    pub fn providers(&self) -> Arc<dyn crate::provider::ProviderBackend> {
        self.services.providers_snapshot()
    }

    fn reload_configuration(
        &self,
        config: Arc<Config>,
        providers: Arc<dyn crate::provider::ProviderBackend>,
    ) {
        *self.services.configuration.write().unwrap_or_else(|error| error.into_inner()) =
            Arc::new(SessionConfiguration { config, providers });
    }

    /// The shared half, for handing to something that needs to run a turn.
    #[must_use]
    pub fn services(&self) -> Arc<SessionServices> {
        Arc::clone(&self.services)
    }

    /// Skills that apply, filtered by nothing: an agent's tool map is applied at
    /// prompt time, so a skill gated on a tool the agent disabled still loads
    /// and is just not advertised.
    #[must_use]
    pub fn skills(&self) -> Vec<crate::skill::Skill> {
        self.skills.clone()
    }

    #[must_use]
    pub fn actor(&self, session: Session) -> SessionActor<'_> {
        self.actor_with_context(session, Vec::new(), 0)
    }

    /// An actor for a child session, which inherits its ancestors' interrupt
    /// flags so `/interrupt` reaches the whole tree.
    ///
    /// Without that, interrupting a parent turn would leave a subagent running
    /// to completion, and the user, who pressed stop, would be told it stopped.
    #[must_use]
    pub fn actor_with_ancestors(
        &self,
        session: Session,
        ancestors: Vec<Arc<AtomicBool>>,
    ) -> SessionActor<'_> {
        let depth = u32::try_from(ancestors.len()).unwrap_or(u32::MAX);
        self.actor_with_context(session, ancestors, depth)
    }

    /// Constructs an actor with durable delegation depth and process-local
    /// interruption ancestry supplied independently.
    #[must_use]
    pub fn actor_with_context(
        &self,
        session: Session,
        ancestors: Vec<Arc<AtomicBool>>,
        depth: u32,
    ) -> SessionActor<'_> {
        let config = self.config();
        let providers = self.providers();
        let agents = crate::agent::load(&config);
        let agent_id = session
            .agent_id
            .clone()
            .filter(|id| crate::agent::get(&agents, id).is_some())
            .unwrap_or_else(|| crate::agent::default_id(&config, &agents));
        let model = session
            .model_ref
            .clone()
            .and_then(|text| ModelRef::parse(&text))
            .or_else(|| {
                crate::agent::get(&agents, &agent_id)
                    .and_then(|agent| agent.model.clone())
                    .and_then(|text| ModelRef::parse(&text))
            })
            .or_else(|| config.model.as_deref().and_then(ModelRef::parse))
            .or_else(|| providers.default_model(&config.provider_settings()))
            .unwrap_or_else(|| ModelRef {
                provider: "anthropic".to_string(),
                model: "claude-sonnet-4-6".to_string(),
                variant: None,
            });

        let sandbox_modes =
            self.storage.session_policy().session_sandbox_modes(&session.id).unwrap_or_default();
        let capability_restrictions = if depth >= subagent::MAX_SUBAGENT_DEPTH {
            HashMap::from([(crate::tool::ToolCapability::Delegation, false)])
        } else {
            HashMap::new()
        };
        SessionActor {
            runtime: self,
            session,
            agent_id,
            model,
            step: 0,
            execution_id: None,
            active_execution_id: Arc::new(AtomicI64::new(0)),
            execution_control: Arc::new(std::sync::Mutex::new(())),
            interrupted: Arc::new(AtomicBool::new(false)),
            // Depth is durable logical context. Ancestor flags are process-local
            // cancellation wiring and are reconstructed separately after restart.
            depth,
            ancestors,
            capability_restrictions,
            running: false,
            repo: crate::vcs::RepoState::default(),
            sandbox_modes,
            response_style: PromptResponseStyle::Text,
            turn_prompt_layers: None,
        }
    }
}

pub struct SessionActor<'a> {
    pub runtime: &'a SessionRuntime,
    pub session: Session,
    pub agent_id: String,
    pub model: ModelRef,
    /// Logical steps taken **in the current turn**. Reset when a turn starts:
    /// this is the agent's step budget for one request, not a lifetime total.
    pub step: u32,
    /// Durable execution currently owning inbox delivery for this actor.
    pub execution_id: Option<i64>,
    /// Exact durable execution owned by this actor, retained independently of
    /// the actor future's normal return path for panic supervision.
    pub active_execution_id: Arc<std::sync::atomic::AtomicI64>,
    /// Serializes execution identity transitions with host-targeted
    /// interruption requests.
    pub execution_control: Arc<std::sync::Mutex<()>>,
    /// This session's own interrupt flag.
    pub interrupted: Arc<AtomicBool>,
    /// Ancestors' interrupt flags, inherited by a subagent. Read-only here: a
    /// child clearing its parent's stop request would resurrect the turn the
    /// user just cancelled.
    pub ancestors: Vec<Arc<AtomicBool>>,
    /// Semantic capability switches applied on top of the agent's own, for
    /// this actor only. Registered tools are filtered by declared capability,
    /// never by their model-facing name.
    pub capability_restrictions: HashMap<crate::tool::ToolCapability, bool>,
    /// How many sessions this one is nested inside. `0` is top level.
    pub depth: u32,
    pub running: bool,
    /// The working tree as it was when this turn started.
    ///
    /// Read once per turn rather than once per step. Not a cache in the usual
    /// sense, `git status` is a subprocess, but it is *not* memoised on the
    /// filesystem: editing a tracked file moves neither `HEAD` nor `index`, so an
    /// mtime-keyed cache would report a clean tree for the whole turn, which is
    /// exactly when the agent is dirtying it. Per-turn is the honest interval:
    /// it is fresh at the moment the turn begins, and stable for the rest of it.
    pub repo: crate::vcs::RepoState,
    /// The sandbox policy captured by the first prompt of the current turn.
    pub sandbox_modes: std::collections::BTreeMap<String, crate::permission::SandboxSelection>,
    /// The response style captured by the first prompt of the current turn.
    pub response_style: PromptResponseStyle,
    /// Prompt overlays captured by the first prompt of the current turn.
    pub turn_prompt_layers: Option<Arc<crate::prompt::PromptLayers>>,
}

impl SessionActor<'_> {
    /// True when this session, or anything it is nested inside, was interrupted.
    #[must_use]
    pub fn stop_requested(&self) -> bool {
        self.interrupted.load(Ordering::SeqCst)
            || self.ancestors.iter().any(|flag| flag.load(Ordering::SeqCst))
    }

    /// True when something is waiting in the durable inbox.
    #[must_use]
    pub fn has_pending_work(&self) -> bool {
        self.runtime
            .storage
            .inbox()
            .pending_count(&self.session.id)
            .map(|count| count > 0)
            .unwrap_or(false)
    }

    /// Delivers the next item to the model and records the delivery.
    ///
    /// `steers_only` skips queued items, which is what keeps an item that asked
    /// to wait until the turn would otherwise end.
    fn deliver_next(
        &mut self,
        steers_only: bool,
        expected_policy: Option<(crate::permission::Mode, u64)>,
        expected_response_style: Option<PromptResponseStyle>,
    ) -> Result<Option<InboxItem>> {
        let Some(item) = self.runtime.storage.inbox().next(&self.session.id, steers_only)? else {
            return Ok(None);
        };
        if item.kind == "prompt" {
            let actual =
                prompt_policy(&item, self.session.permission_mode, self.session.policy_generation)?;
            if expected_policy.is_some_and(|expected| actual != expected) {
                return Ok(None);
            }
            if let Some(expected) = expected_response_style {
                let actual = prompt_response_style(&item)?;
                if actual != expected {
                    return Ok(None);
                }
            }
        }
        // Claiming the row is what makes the delivery real; if it was taken in
        // between the read and the write, another writer got there first and
        // running the prompt now would run it twice.
        let execution_id = self
            .execution_id
            .ok_or_else(|| Error::msg("session has no active durable execution claim"))?;
        if !self.runtime.storage.inbox().deliver_for_execution(
            &item.id,
            &self.session.id,
            execution_id,
            crate::time::now_ms_i64(),
        )? {
            return Ok(None);
        }
        self.runtime.bus.publish(
            kind::SESSION_INBOX_DELIVERED,
            Some(&self.session.id),
            json!({
                "inbox_id": item.id,
                "execution_id": execution_id,
                "kind": item.kind,
                "delivery": item.delivery.as_str(),
            }),
        );
        Ok(Some(item))
    }

    /// Hands back items that were claimed but never applied.
    ///
    /// A claim is written before the item is applied, because that is what makes
    /// delivery real, but it means a failure between the two leaves an item
    /// marked delivered that the model never saw. Nothing would ever return it:
    /// `next_inbox` filters on `delivered_at IS NULL` and the pending count does
    /// not include it, so the user's prompt is gone with no trace.
    ///
    /// Best-effort per item. A release that fails must not mask the failure that
    /// caused it, so it is logged rather than propagated.
    fn release_unapplied(&mut self, items: &[InboxItem]) {
        let Some(execution_id) = self.execution_id else { return };
        for item in items {
            match self.runtime.storage.inbox().release_for_execution(
                &item.id,
                &self.session.id,
                execution_id,
            ) {
                Ok(true) => {
                    tracing::debug!(
                        target: "engine::session",
                        "released inbox item {} that was claimed but not applied",
                        item.id
                    );
                }
                Ok(false) => {}
                Err(err) => {
                    tracing::warn!(
                        target: "engine::session",
                        "could not release inbox item {}: {err}; it will not be delivered again",
                        item.id
                    );
                }
            }
        }
    }

    pub async fn run(
        mut self,
        mut rx: mpsc::UnboundedReceiver<Command>,
        interrupted: Arc<AtomicBool>,
    ) {
        'commands: while let Some(command) = rx.recv().await {
            match command {
                // `run_prompt` is awaited here, so the actor never reaches the
                // next command while a turn is in flight. An item admitted
                // meanwhile is simply waiting in the inbox for that turn.
                command @ (Command::Run | Command::Resume { .. }) => {
                    if !self.has_pending_work() {
                        continue;
                    }
                    let mut claimed_execution = match command {
                        Command::Resume { execution_id } => Some(execution_id),
                        Command::Run => None,
                        _ => unreachable!("command matched above"),
                    };
                    let mut turn = self;
                    let mut shutdown = false;
                    loop {
                        let token = Arc::clone(&interrupted);
                        let result = if let Some(execution_id) = claimed_execution.take() {
                            SessionRuntime::run_claimed_prompt(&mut turn, token, execution_id).await
                        } else {
                            SessionRuntime::run_prompt(&mut turn, token).await
                        };
                        if !result.deferred_work {
                            break;
                        }
                        // `deferred` means another inbox item is ready. Apply
                        // queued control commands before starting it so a
                        // reload affects every turn that has not begun yet.
                        while let Ok(command) = rx.try_recv() {
                            match command {
                                Command::Run | Command::Resume { .. } => {}
                                Command::Interrupt => {
                                    turn.interrupted.store(true, Ordering::SeqCst);
                                }
                                Command::SwitchAgent(agent_id) => {
                                    turn.switch_agent(&agent_id).await;
                                }
                                Command::SwitchModel(model) => {
                                    turn.switch_model(&model).await;
                                }
                                Command::ReloadConfiguration { config, providers } => {
                                    turn.runtime.reload_configuration(config, providers);
                                }
                                Command::SetMode(mode, generation) => {
                                    if generation > turn.session.policy_generation {
                                        turn.session.permission_mode = mode;
                                        turn.session.policy_generation = generation;
                                    }
                                }
                                Command::PreflightTool { name, input, reply } => {
                                    let result = turn.preflight_tool(&name, input).await;
                                    let _ = reply.send(result);
                                }
                                Command::Shutdown => {
                                    shutdown = true;
                                    break;
                                }
                            }
                        }
                        if shutdown {
                            break;
                        }
                    }
                    self = turn;
                    if shutdown {
                        break 'commands;
                    }
                }
                Command::Interrupt => {
                    self.interrupted.store(true, Ordering::SeqCst);
                }
                Command::SwitchAgent(agent_id) => self.switch_agent(&agent_id).await,
                Command::SwitchModel(model) => self.switch_model(&model).await,
                Command::ReloadConfiguration { config, providers } => {
                    self.runtime.reload_configuration(config, providers);
                }
                Command::SetMode(mode, generation) => {
                    if generation > self.session.policy_generation {
                        self.session.permission_mode = mode;
                        self.session.policy_generation = generation;
                    }
                }
                Command::PreflightTool { name, input, reply } => {
                    let result = self.preflight_tool(&name, input).await;
                    let _ = reply.send(result);
                }
                Command::Shutdown => break,
            }
        }
        // Whatever happens, nothing is running under this actor any more.
        self.runtime.idle.set_running(false);
    }
}

pub(super) fn prompt_policy(
    item: &InboxItem,
    fallback_mode: crate::permission::Mode,
    fallback_generation: u64,
) -> Result<(crate::permission::Mode, u64)> {
    let input: PromptInput = serde_json::from_str(&item.payload).map_err(|err| {
        Error::msg(format!("inbox item {} has an unreadable payload: {err}", item.id))
    })?;
    Ok((
        input.permission_mode.unwrap_or(fallback_mode),
        input.policy_generation.unwrap_or(fallback_generation),
    ))
}

pub(super) fn prompt_response_style(item: &InboxItem) -> Result<PromptResponseStyle> {
    let input: PromptInput = serde_json::from_str(&item.payload).map_err(|err| {
        Error::msg(format!("inbox item {} has an unreadable payload: {err}", item.id))
    })?;
    Ok(input.response_style)
}

pub(super) fn prompt_sandbox_modes(
    item: &InboxItem,
) -> Result<std::collections::BTreeMap<String, crate::permission::SandboxSelection>> {
    let input: PromptInput = serde_json::from_str(&item.payload).map_err(|err| {
        Error::msg(format!("inbox item {} has an unreadable payload: {err}", item.id))
    })?;
    Ok(input.sandbox_modes.unwrap_or_default())
}

pub(crate) fn session_permissions(
    permissions: &Arc<Permissions>,
    config: &Config,
    agent: &Agent,
    project_id: &str,
    workspace_root: &str,
    mode: crate::permission::Mode,
    session_id: &str,
) -> SessionPermissions {
    Permissions::scoped_for_session_with_mode(
        permissions,
        crate::permission::policy_for(config, agent, project_id, workspace_root),
        mode,
        session_id,
    )
}

use serde_json::json;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Memory;
    use futures_util::future::BoxFuture;

    #[tokio::test]
    async fn targeted_interrupt_rejects_a_replaced_execution_id() {
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            Arc::new(config),
            Arc::clone(&storage),
            bus,
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let handle = manager
            .live
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&session.id)
            .cloned()
            .expect("session actor started");
        handle.active_execution_id.store(7, Ordering::SeqCst);
        assert!(manager.interrupt_execution(&session.id, 7).await.unwrap());
        assert!(handle.interrupted.load(Ordering::SeqCst));

        handle.active_execution_id.store(8, Ordering::SeqCst);
        handle.interrupted.store(false, Ordering::SeqCst);
        assert!(!manager.interrupt_execution(&session.id, 7).await.unwrap());
        assert!(!handle.interrupted.load(Ordering::SeqCst));
        manager.shutdown().await;
    }

    #[test]
    fn prompt_response_style_defaults_for_legacy_payloads_and_round_trips() {
        let legacy: PromptInput = serde_json::from_str(r#"{"text":"hello"}"#).unwrap();
        assert_eq!(legacy.response_style, PromptResponseStyle::Text);

        let spoken = PromptInput {
            response_style: PromptResponseStyle::Spoken,
            ..PromptInput::new("hello")
        };
        let encoded = serde_json::to_string(&spoken).unwrap();
        let decoded: PromptInput = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.response_style, PromptResponseStyle::Spoken);
    }

    struct TestProviderBackend {
        catalog: crate::catalog::Catalog,
    }

    impl crate::provider::ProviderBackend for TestProviderBackend {
        fn catalog(&self) -> &crate::catalog::Catalog {
            &self.catalog
        }

        fn default_model(
            &self,
            _settings: &neurust_protocol::ProviderSettings,
        ) -> Option<ModelRef> {
            None
        }

        fn stream<'a>(
            &'a self,
            _model: &'a ModelRef,
            _request: &'a crate::provider::ChatRequest,
        ) -> BoxFuture<'a, neurust_protocol::provider::Result<crate::provider::ProviderStream>>
        {
            Box::pin(async {
                Err(neurust_protocol::ProviderError::new(
                    "test",
                    "provider disabled in engine test",
                ))
            })
        }
    }

    fn test_provider_backend() -> Arc<dyn crate::provider::ProviderBackend> {
        Arc::new(TestProviderBackend { catalog: crate::catalog::Catalog::bundled().clone() })
    }

    struct CountingWorkspaceContext(Arc<std::sync::atomic::AtomicUsize>);

    impl crate::workspace::WorkspaceContextProvider for CountingWorkspaceContext {
        fn discover_skills(
            &self,
            _cwd: &std::path::Path,
            _workspace_root: &std::path::Path,
            _identity: &crate::identity::Identity,
            _asset_roots: &[std::path::PathBuf],
            _workspace_fs: Option<&dyn crate::tool::WorkspaceFs>,
        ) -> Vec<crate::skill::Skill> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Vec::new()
        }

        fn discover_project_instructions(
            &self,
            _cwd: &std::path::Path,
            _workspace_root: &std::path::Path,
            _identity: &crate::identity::Identity,
            _workspace_fs: Option<&dyn crate::tool::WorkspaceFs>,
        ) -> Vec<crate::instructions::Instruction> {
            Vec::new()
        }
    }

    #[tokio::test]
    async fn workspaceless_parent_and_child_services_do_not_discover_project_skills() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let config = Arc::new(Config::default());
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(8, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            config,
            storage,
            bus,
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        )
        .with_workspace_context_provider(Arc::new(CountingWorkspaceContext(Arc::clone(&calls))));
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let _parent_actor = manager.actor(&session.id).await.unwrap();
        let child_services = manager.services_snapshot();
        assert!(child_services.discover_skills().is_empty());
        assert!(child_services.discover_skills().is_empty());
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn idle_wait_honors_the_callers_timeout() {
        let signal = Arc::new(IdleSignal::default());
        signal.set_running(true);
        let error = await_idle_signal("ses_scheduled", signal.clone(), std::time::Duration::ZERO)
            .await
            .expect_err("a running session exceeds a zero timeout");
        assert!(error.to_string().contains("did not become idle in time"));

        signal.set_running(false);
        await_idle_signal("ses_scheduled", signal, std::time::Duration::from_secs(1))
            .await
            .expect("an idle session resolves immediately");
    }

    /// A bus with no log still runs the turn.
    ///
    /// "Durability can exit" means a host with no persistence gets a turn: the
    /// prompt is in the queue the turn reads, the model streams, and nothing
    /// survives the process. The host decides whether that is acceptable.
    ///
    /// What the engine still owes the host is the *truth*: the bus knows
    /// whether it is durable, and a caller that needs the prompt to survive
    /// checks.
    #[tokio::test]
    async fn a_bus_with_no_log_still_runs_the_turn() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let manager = SessionManager::new(
            Arc::new(config.clone()),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                &dir.path().to_string_lossy(),
                crate::permission::Mode::DenyAll,
                bus.clone(),
                crate::memory::storage(&memory).permissions().clone(),
            )),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
            std::sync::Arc::new(crate::identity::Identity::anonymous()),
        );

        let session = manager
            .create(CreateOptions { id: Some("ses_recovered_run".into()), ..Default::default() })
            .await
            .unwrap();
        assert_eq!(session.id, "ses_recovered_run");
        // The turn cannot finish, since there is no model, but the prompt is
        // admitted to the queue.
        let _ = manager.prompt(&session.id, PromptInput::new("hi")).await;
        let queued = storage.inbox().items(&session.id).unwrap();
        assert_eq!(queued.len(), 1, "the prompt was admitted to the queue");
        let admitted: PromptInput = serde_json::from_str(&queued[0].payload).unwrap();
        assert_eq!(admitted.permission_mode, Some(crate::permission::Mode::DenyAll));
        assert_eq!(admitted.policy_generation, Some(0));
        assert!(!bus.is_durable(), "the bus still says it is not durable");
    }

    #[tokio::test]
    async fn execution_wait_reports_terminal_persistence_failure_as_unknown() {
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            Arc::new(config),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );

        assert!(
            bus.publish_checked(
                crate::bus::kind::SESSION_EXECUTION_STARTED,
                "ses_persistence_failure",
                serde_json::json!({}),
            )
            .is_err()
        );
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn failed_execution_admission_is_terminal_for_waiters_and_leaves_input_undelivered() {
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        // The session store can admit the prompt, but this bus cannot persist
        // an execution start. The actor must stop before delivering input.
        let bus = Bus::new(16);
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            Arc::new(config),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();
        assert!(
            bus.publish_checked(
                kind::SESSION_EXECUTION_STARTED,
                &session.id,
                serde_json::json!({})
            )
            .is_err()
        );
        let cursor = manager.execution_wait_cursor(&session.id).unwrap();
        assert_eq!(
            manager
                .wait_for_execution(&session.id, cursor, Some(std::time::Duration::from_millis(5)),)
                .await
                .unwrap(),
            None,
            "an earlier start failure is outside this wait ticket",
        );
        let inbox_id = manager
            .admit(&session.id, &PromptInput::new("must not execute"), Delivery::Steer)
            .unwrap()
            .unwrap();
        manager.resume(&session.id).await.unwrap();
        manager.await_idle_timeout(&session.id, std::time::Duration::from_secs(1)).await.unwrap();

        assert!(!manager.is_running(&session.id));
        assert!(storage.log().execution_claims().unwrap().is_empty());
        assert!(storage.transcript().messages_with_parts(&session.id, 10).unwrap().is_empty());
        let inbox = storage.inbox().item(&inbox_id, &session.id).unwrap().unwrap();
        assert!(inbox.is_pending(), "the failed admission must not deliver the prompt");

        for _ in 0..2 {
            let error = manager
                .wait_for_execution(&session.id, cursor, Some(std::time::Duration::from_millis(50)))
                .await
                .expect_err("a failed start is an admission error, not a pending run");
            assert!(error.to_string().contains("before execution began"));
        }
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn parent_cancellation_is_intent_until_the_child_acknowledges_interruption() {
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(16, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            Arc::new(config),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let parent = manager.create(CreateOptions::default()).await.unwrap();
        let child = manager
            .create(CreateOptions { parent_id: Some(parent.id.clone()), ..Default::default() })
            .await
            .unwrap();
        let child_handle = manager.actor(&child.id).await.unwrap();
        bus.publish_checked(kind::SESSION_EXECUTION_STARTED, &child.id, serde_json::json!({}))
            .unwrap();

        manager.interrupt(&parent.id).await.unwrap();

        let child_events = storage.log().read_after(&child.id, 0, 100).unwrap().events;
        assert!(
            child_events.iter().any(|event| event.kind == kind::SESSION_EXECUTION_CANCEL_REQUESTED)
        );
        assert!(
            !child_events.iter().any(|event| event.kind == kind::SESSION_EXECUTION_INTERRUPTED)
        );
        assert!(child_handle.interrupted.load(Ordering::SeqCst));
        assert_eq!(storage.log().execution_claims().unwrap().len(), 1);
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn recovered_max_depth_subagent_keeps_its_durable_delegation_restriction() {
        let config = Arc::new(Config::default());
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(16, Arc::clone(storage.log()));
        let make_manager = || {
            let permissions = Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                "",
                crate::permission::Mode::DenyAll,
                bus.clone(),
                storage.permissions().clone(),
            ));
            SessionManager::new_without_workspace(
                Arc::clone(&config),
                Arc::clone(&storage),
                bus.clone(),
                test_provider_backend(),
                Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
                permissions,
                Arc::new(crate::identity::Identity::anonymous()),
            )
        };
        let first = make_manager();
        let root = first.create(CreateOptions::default()).await.unwrap();
        let child = first
            .create(CreateOptions { parent_id: Some(root.id), ..Default::default() })
            .await
            .unwrap();
        let grandchild = first
            .create(CreateOptions { parent_id: Some(child.id), ..Default::default() })
            .await
            .unwrap();
        let inbox_id = first
            .admit(&grandchild.id, &PromptInput::new("recover without widening"), Delivery::Steer)
            .unwrap()
            .unwrap();
        let old_execution = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &grandchild.id, serde_json::json!({}))
            .unwrap();
        first.shutdown().await;

        let recovered_manager = make_manager();
        let candidates = recovered_manager.recover().await.unwrap();
        let candidate = candidates
            .iter()
            .find(|candidate| candidate.session == grandchild.id)
            .expect("the undelivered child is recoverable");
        assert!(!candidate.may_have_run_work);
        assert_eq!(candidate.pending_input_id.as_deref(), Some(inbox_id.as_str()));

        let session = recovered_manager.get(&grandchild.id).await.unwrap();
        let depth = recovered_manager.delegation_depth(&session).unwrap();
        assert_eq!(depth, 2);
        let services = recovered_manager.services_snapshot();
        let runtime = SessionRuntime {
            skills: services.discover_skills(),
            services,
            idle: Arc::new(IdleSignal::default()),
        };
        let actor = runtime.actor_with_context(session, Vec::new(), depth);
        assert_eq!(
            actor.capability_restrictions.get(&crate::tool::ToolCapability::Delegation),
            Some(&false),
        );

        recovered_manager.resume_recovery(candidate).await.unwrap();
        let claim = storage
            .log()
            .execution_claims()
            .unwrap()
            .into_iter()
            .find(|claim| claim.session_id == grandchild.id)
            .expect("recovered execution remains claimed until it finishes");
        assert!(claim.execution_id > old_execution);
        assert!(
            storage
                .inbox()
                .item(&inbox_id, &grandchild.id)
                .unwrap()
                .unwrap()
                .execution_id
                .is_none_or(|delivered_by| delivered_by == claim.execution_id)
        );
        recovered_manager.shutdown().await;
    }

    #[tokio::test]
    async fn recovery_marks_delivered_in_flight_work_unknown_instead_of_replaying_it() {
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(16, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            Arc::new(config),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let inbox_id = manager
            .admit(&session.id, &PromptInput::new("possibly side-effecting work"), Delivery::Steer)
            .unwrap()
            .unwrap();
        let execution_id = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        assert!(
            storage
                .inbox()
                .deliver_for_execution(
                    &inbox_id,
                    &session.id,
                    execution_id,
                    crate::time::now_ms_i64(),
                )
                .unwrap()
        );
        assert_eq!(storage.log().execution_claims().unwrap().len(), 1);
        let claim = storage.log().execution_claims().unwrap().remove(0);
        let (delivered, _) = manager.recovery_execution(&claim).unwrap();
        assert!(delivered);
        // Simulate a crash between the inbox delivery write and its event-log
        // publication. Recovery must use the durable delivery timestamp too.

        let recovery = manager.recover().await.unwrap();
        assert_eq!(recovery.len(), 1);
        assert!(recovery[0].may_have_run_work);
        assert!(recovery[0].reason.contains("may have produced side effects"));
        assert_eq!(storage.log().execution_claims().unwrap().len(), 1);
        assert!(manager.resume_recovery(&recovery[0]).await.is_err());
        manager.abandon_recovery(&recovery[0]).unwrap();
        assert!(storage.log().execution_claims().unwrap().is_empty());
        let events = storage.log().read_after(&session.id, 0, 100).unwrap();
        let terminal = events
            .events
            .iter()
            .rev()
            .find(|event| event.kind == kind::SESSION_EXECUTION_FAILED)
            .expect("recovery writes an explicit unknown terminal event");
        let payload: serde_json::Value = serde_json::from_str(&terminal.payload).unwrap();
        assert_eq!(payload["outcome"], "unknown");
        assert_eq!(payload["cause"], "host_abandoned");
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn replay_recovers_terminal_outcome_after_live_broadcast_lag() {
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(1, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = Arc::new(SessionManager::new_without_workspace(
            Arc::new(config),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        ));
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let cursor = manager.execution_wait_cursor(&session.id).unwrap();
        let execution_id = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        let waiting = {
            let manager = Arc::clone(&manager);
            let session_id = session.id.clone();
            tokio::spawn(async move {
                manager
                    .wait_for_execution(
                        &session_id,
                        cursor,
                        Some(std::time::Duration::from_secs(1)),
                    )
                    .await
            })
        };
        tokio::task::yield_now().await;
        for _ in 0..8 {
            bus.publish(
                crate::bus::kind::TEXT_DELTA,
                Some(&session.id),
                serde_json::json!({"delta": "progress"}),
            );
        }
        bus.publish_checked(
            crate::bus::kind::SESSION_EXECUTION_SUCCEEDED,
            &session.id,
            serde_json::json!({"execution_id": execution_id, "outcome": "succeeded"}),
        )
        .unwrap();

        let outcome = waiting.await.unwrap().unwrap();
        assert_eq!(outcome, Some(ExecutionOutcome::Succeeded));
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn a_later_execution_cannot_satisfy_an_earlier_waiter() {
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(8, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            Arc::new(config),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let cursor = manager.execution_wait_cursor(&session.id).unwrap();
        let first = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        let second = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        storage
            .log()
            .append(
                &session.id,
                kind::SESSION_EXECUTION_SUCCEEDED,
                &serde_json::json!({"execution_id": second}).to_string(),
            )
            .unwrap();

        let outcome = manager
            .wait_for_execution(&session.id, cursor, Some(std::time::Duration::from_millis(5)))
            .await
            .unwrap();
        assert_eq!(first + 1, second);
        assert_eq!(outcome, None);
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn submission_receipts_follow_the_execution_that_delivered_each_item() {
        let config = Arc::new(Config::default());
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(8, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            Arc::clone(&config),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();
        storage
            .inbox()
            .admit(
                "submission_a",
                &session.id,
                "prompt",
                r#"{"text":"submission_a"}"#,
                None,
                Delivery::Queue,
                1,
            )
            .unwrap();

        let admission_failure_sequence = bus.persistence_failure_sequence();
        let first = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        storage
            .inbox()
            .admit(
                "submission_b",
                &session.id,
                "prompt",
                r#"{"text":"submission_b"}"#,
                None,
                Delivery::Queue,
                2,
            )
            .unwrap();
        for id in ["submission_a", "submission_b"] {
            assert!(storage.inbox().deliver_for_execution(id, &session.id, first, 2).unwrap());
            bus.publish(
                kind::SESSION_INBOX_DELIVERED,
                Some(&session.id),
                serde_json::json!({"inbox_id": id, "execution_id": first}),
            );
        }
        bus.publish_checked(
            kind::SESSION_EXECUTION_SUCCEEDED,
            &session.id,
            serde_json::json!({"execution_id": first, "outcome": "succeeded"}),
        )
        .unwrap();

        storage
            .inbox()
            .admit(
                "submission_c",
                &session.id,
                "prompt",
                r#"{"text":"submission_c"}"#,
                None,
                Delivery::Queue,
                3,
            )
            .unwrap();
        let second = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        assert!(
            storage.inbox().deliver_for_execution("submission_c", &session.id, second, 3).unwrap()
        );
        bus.publish(
            kind::SESSION_INBOX_DELIVERED,
            Some(&session.id),
            serde_json::json!({"inbox_id": "submission_c", "execution_id": second}),
        );
        bus.publish_checked(
            kind::SESSION_EXECUTION_FAILED,
            &session.id,
            serde_json::json!({"execution_id": second, "error": "second failed"}),
        )
        .unwrap();

        assert!(
            manager
                .admit(
                    &session.id,
                    &PromptInput {
                        id: Some("submission_a".to_owned()),
                        text: "duplicate after completion".to_owned(),
                        ..PromptInput::default()
                    },
                    Delivery::Queue,
                )
                .unwrap()
                .is_none(),
            "a finished submission ID remains a durable no-op"
        );

        assert_eq!(
            manager.submission_execution_id(&session.id, "submission_a").unwrap(),
            Some(first)
        );
        assert_eq!(
            manager.submission_execution_id(&session.id, "submission_b").unwrap(),
            Some(first)
        );
        assert_eq!(
            manager.submission_execution_id(&session.id, "submission_c").unwrap(),
            Some(second)
        );
        for id in ["submission_a", "submission_b"] {
            assert_eq!(
                manager
                    .wait_for_submission(
                        &session.id,
                        id,
                        admission_failure_sequence,
                        Some(std::time::Duration::from_millis(5))
                    )
                    .await
                    .unwrap(),
                Some(ExecutionOutcome::Succeeded)
            );
        }
        assert_eq!(
            manager
                .wait_for_submission(
                    &session.id,
                    "submission_c",
                    admission_failure_sequence,
                    Some(std::time::Duration::from_millis(5))
                )
                .await
                .unwrap(),
            Some(ExecutionOutcome::Failed("second failed".into()))
        );
        manager.shutdown().await;

        let recovered_permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let recovered_manager = SessionManager::new_without_workspace(
            Arc::clone(&config),
            Arc::clone(&storage),
            bus,
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            recovered_permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );
        assert_eq!(
            recovered_manager
                .wait_for_submission(
                    &session.id,
                    "submission_a",
                    admission_failure_sequence,
                    Some(std::time::Duration::from_millis(5)),
                )
                .await
                .unwrap(),
            Some(ExecutionOutcome::Succeeded),
            "the exact outcome remains available after manager restart"
        );
        recovered_manager.shutdown().await;
    }

    #[tokio::test]
    async fn submission_wait_follows_a_released_item_to_its_redelivery() {
        let config = Arc::new(Config::default());
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(16, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = Arc::new(SessionManager::new_without_workspace(
            config,
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        ));
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let submission_id = "submission_redelivered";
        storage
            .inbox()
            .admit(
                submission_id,
                &session.id,
                "prompt",
                r#"{"text":"only consume after redelivery"}"#,
                None,
                Delivery::Queue,
                1,
            )
            .unwrap();
        let admission_failure_sequence = bus.persistence_failure_sequence();

        let first = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        assert!(
            storage.inbox().deliver_for_execution(submission_id, &session.id, first, 2).unwrap()
        );
        bus.publish(
            kind::SESSION_INBOX_DELIVERED,
            Some(&session.id),
            serde_json::json!({"inbox_id": submission_id, "execution_id": first}),
        );
        let waiting_manager = Arc::clone(&manager);
        let waiting_session = session.id.clone();
        let mut waiter = tokio::spawn(async move {
            waiting_manager
                .wait_for_submission(
                    &waiting_session,
                    submission_id,
                    admission_failure_sequence,
                    None,
                )
                .await
        });
        tokio::task::yield_now().await;

        assert!(storage.inbox().release_for_execution(submission_id, &session.id, first).unwrap());
        bus.publish_checked(
            kind::SESSION_EXECUTION_FAILED,
            &session.id,
            serde_json::json!({
                "execution_id": first,
                "outcome": "failed",
                "error": "failed before prompt consumption",
            }),
        )
        .unwrap();

        let unrelated = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        bus.publish_checked(
            kind::SESSION_EXECUTION_SUCCEEDED,
            &session.id,
            serde_json::json!({"execution_id": unrelated, "outcome": "succeeded"}),
        )
        .unwrap();
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(20), &mut waiter).await.is_err(),
            "neither the released execution nor an unrelated execution may satisfy the submission"
        );

        let replacement = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        assert!(
            storage
                .inbox()
                .deliver_for_execution(submission_id, &session.id, replacement, 3)
                .unwrap()
        );
        assert!(
            !storage
                .inbox()
                .deliver_for_execution(submission_id, &session.id, replacement, 4)
                .unwrap()
        );
        bus.publish(
            kind::SESSION_INBOX_DELIVERED,
            Some(&session.id),
            serde_json::json!({"inbox_id": submission_id, "execution_id": replacement}),
        );
        bus.publish_checked(
            kind::SESSION_EXECUTION_SUCCEEDED,
            &session.id,
            serde_json::json!({"execution_id": replacement, "outcome": "succeeded"}),
        )
        .unwrap();

        assert_eq!(
            tokio::time::timeout(std::time::Duration::from_secs(1), &mut waiter)
                .await
                .unwrap()
                .unwrap()
                .unwrap(),
            Some(ExecutionOutcome::Succeeded)
        );
        assert_eq!(
            manager.submission_execution_id(&session.id, submission_id).unwrap(),
            Some(replacement)
        );
        let delivery_events = storage
            .log()
            .read_after(&session.id, 0, 100)
            .unwrap()
            .events
            .into_iter()
            .filter(|event| event.kind == kind::SESSION_INBOX_DELIVERED)
            .filter(|event| {
                serde_json::from_str::<serde_json::Value>(&event.payload)
                    .ok()
                    .and_then(|payload| {
                        payload
                            .get("inbox_id")
                            .and_then(serde_json::Value::as_str)
                            .map(str::to_owned)
                    })
                    .as_deref()
                    == Some(submission_id)
            })
            .count();
        assert_eq!(delivery_events, 2, "the one submission is delivered once per owning execution");
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn stale_actor_panic_cannot_finish_a_replacement_execution() {
        let config = Arc::new(Config::default());
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(16, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "prj",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            config,
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let pending = manager
            .admit(&session.id, &PromptInput::new("recoverable prompt"), Delivery::Queue)
            .unwrap()
            .unwrap();
        let first = bus
            .publish_checked(kind::SESSION_EXECUTION_STARTED, &session.id, serde_json::json!({}))
            .unwrap();
        let replacement = bus.resume_execution_claim(&session.id, first, &pending).unwrap();

        record_actor_panic(&manager.services_snapshot(), &session.id, first);
        let events = storage.log().read_after(&session.id, 0, 100).unwrap().events;
        assert!(!events.iter().any(|event| {
            if event.kind != kind::SESSION_EXECUTION_FAILED {
                return false;
            }
            serde_json::from_str::<serde_json::Value>(&event.payload)
                .ok()
                .and_then(|payload| payload.get("execution_id").and_then(|id| id.as_i64()))
                == Some(first)
        }));
        assert_eq!(storage.log().execution_claims().unwrap()[0].execution_id, replacement);
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn admitted_prompts_capture_session_prompt_layers() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let manager = SessionManager::new(
            Arc::new(config.clone()),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                &dir.path().to_string_lossy(),
                crate::permission::Mode::DenyAll,
                bus,
                storage.permissions().clone(),
            )),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();
        manager
            .set_session_prompt_layers(
                &session.id,
                crate::prompt::PromptLayers {
                    system_overlay: "session rule".into(),
                    tool_overlays: Default::default(),
                },
            )
            .await
            .unwrap();
        manager.queue(&session.id, PromptInput::queued("queued")).await.unwrap();
        let items = storage.inbox().items(&session.id).unwrap();
        let admitted: PromptInput = serde_json::from_str(&items[0].payload).unwrap();
        assert_eq!(admitted.prompt_layers.as_ref().unwrap().system_overlay, "session rule");
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn workspaceless_sessions_do_not_discover_project_files() {
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::with_log(16, Arc::clone(storage.log()));
        let permissions = Arc::new(crate::permission::Permissions::new(
            &config,
            "workspaceless",
            "",
            crate::permission::Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let manager = SessionManager::new_without_workspace(
            Arc::new(config),
            Arc::clone(&storage),
            bus,
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(crate::identity::Identity::anonymous()),
        );

        let session = manager.create(CreateOptions::default()).await.expect("create session");
        assert!(!session.id.is_empty());
        assert!(manager.services_snapshot().project_instructions().is_empty());
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn host_preflight_tool_uses_the_session_actor_and_returns_tool_errors() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let manager = SessionManager::new(
            Arc::new(config.clone()),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                &dir.path().to_string_lossy(),
                crate::permission::Mode::DenyAll,
                bus,
                storage.permissions().clone(),
            )),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
            Arc::new(crate::identity::Identity::anonymous()),
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();

        let error = manager
            .preflight_tool(&session.id, "missing", serde_json::json!({}))
            .await
            .expect_err("unknown tool returns its recorded error");
        assert!(error.to_string().contains("unknown tool"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn manager_admission_keeps_its_policy_snapshot_during_mode_changes() {
        use crate::permission::Mode;
        use std::sync::{Arc, Barrier};

        const SUBMITTERS: usize = 3;
        const PROMPTS_PER_SUBMITTER: usize = 20;
        const MODE_CHANGES: usize = 40;

        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let identity = Arc::new(crate::identity::Identity::anonymous());
        let manager = Arc::new(SessionManager::new(
            Arc::new(config.clone()),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                &dir.path().to_string_lossy(),
                Mode::DenyAll,
                bus,
                storage.permissions().clone(),
            )),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
            identity,
        ));
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let barrier = Arc::new(Barrier::new(SUBMITTERS + 1));
        let runtime = tokio::runtime::Handle::current();

        std::thread::scope(|scope| {
            for submitter in 0..SUBMITTERS {
                let manager = Arc::clone(&manager);
                let barrier = Arc::clone(&barrier);
                let session_id = session.id.clone();
                scope.spawn(move || {
                    barrier.wait();
                    for prompt in 0..PROMPTS_PER_SUBMITTER {
                        let id = format!("manager_{submitter}_{prompt}");
                        let input = PromptInput {
                            id: Some(id),
                            text: "hello".into(),
                            ..Default::default()
                        };
                        assert!(
                            manager.admit(&session_id, &input, Delivery::Queue).unwrap().is_some()
                        );
                    }
                });
            }

            let manager = Arc::clone(&manager);
            let barrier = Arc::clone(&barrier);
            let session_id = session.id.clone();
            scope.spawn(move || {
                barrier.wait();
                for change in 0..MODE_CHANGES {
                    let mode = if change % 2 == 0 { Mode::Prompt } else { Mode::AutoAccept };
                    runtime.block_on(manager.set_mode(&session_id, mode)).unwrap();
                }
            });
        });

        let items = storage.inbox().items(&session.id).unwrap();
        assert_eq!(items.len(), SUBMITTERS * PROMPTS_PER_SUBMITTER);
        for item in items {
            let prompt: PromptInput = serde_json::from_str(&item.payload).unwrap();
            let mode = prompt.permission_mode.expect("admitted permission mode");
            let generation = prompt.policy_generation.expect("admitted policy generation");
            let expected_mode = match generation {
                0 => Mode::DenyAll,
                generation if generation % 2 == 1 => Mode::Prompt,
                _ => Mode::AutoAccept,
            };
            assert_eq!(mode, expected_mode, "mode and generation must come from one snapshot");
            assert!(generation <= MODE_CHANGES as u64);
        }

        let final_session = manager.get(&session.id).await.unwrap();
        assert_eq!(final_session.permission_mode, Mode::AutoAccept);
        assert_eq!(final_session.policy_generation, MODE_CHANGES as u64);
        manager.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_mode_selected_prompts_keep_their_requested_mode() {
        use crate::permission::Mode;
        use std::sync::{Arc, Barrier};

        const PROMPTS_PER_MODE: usize = 15;
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let identity = Arc::new(crate::identity::Identity::anonymous());
        let manager = Arc::new(SessionManager::new(
            Arc::new(config.clone()),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                &dir.path().to_string_lossy(),
                Mode::DenyAll,
                bus,
                storage.permissions().clone(),
            )),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
            identity,
        ));
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let barrier = Arc::new(Barrier::new(3));
        let runtime = tokio::runtime::Handle::current();

        std::thread::scope(|scope| {
            for mode in [Mode::Prompt, Mode::AutoAccept, Mode::Bypass] {
                let manager = Arc::clone(&manager);
                let barrier = Arc::clone(&barrier);
                let session_id = session.id.clone();
                let runtime = runtime.clone();
                scope.spawn(move || {
                    barrier.wait();
                    for prompt in 0..PROMPTS_PER_MODE {
                        let id = format!("{}_{prompt}", mode.as_str());
                        let input = PromptInput {
                            id: Some(id),
                            text: "hello".into(),
                            ..Default::default()
                        };
                        runtime
                            .block_on(manager.queue_with_mode(&session_id, input, mode))
                            .unwrap();
                    }
                });
            }
        });

        let items = storage.inbox().items(&session.id).unwrap();
        assert_eq!(items.len(), PROMPTS_PER_MODE * 3);
        let mut newest_snapshot = None;
        for item in items {
            let prompt: PromptInput = serde_json::from_str(&item.payload).unwrap();
            let expected_mode = match prompt.id.as_deref().unwrap().split('_').next().unwrap() {
                "prompt" => Mode::Prompt,
                "auto" => Mode::AutoAccept,
                "bypass" => Mode::Bypass,
                other => panic!("unexpected test prompt id prefix {other}"),
            };
            let mode = prompt.permission_mode.expect("admitted permission mode");
            let generation = prompt.policy_generation.expect("admitted policy generation");
            assert_eq!(mode, expected_mode, "a concurrent request used another request's mode");
            if newest_snapshot.is_none_or(|(newest, _)| generation > newest) {
                newest_snapshot = Some((generation, mode));
            }
        }

        let final_session = manager.get(&session.id).await.unwrap();
        assert_eq!(
            newest_snapshot,
            Some((final_session.policy_generation, final_session.permission_mode))
        );
        manager.shutdown().await;
    }

    #[tokio::test]
    async fn host_instruction_overrides_are_scoped_to_the_session() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let identity = Arc::new(crate::identity::Identity::anonymous());
        let manager = SessionManager::new(
            Arc::new(config.clone()),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                &dir.path().to_string_lossy(),
                crate::permission::Mode::DenyAll,
                bus,
                storage.permissions().clone(),
            )),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
            identity,
        );
        let session = manager.create(CreateOptions::default()).await.unwrap();
        let instruction = crate::instructions::Instruction {
            path: PathBuf::from("/approved/policy.md"),
            content: "Use the approved policy.".to_owned(),
            name: "policy.md".to_owned(),
        };

        manager
            .set_session_instruction_overrides(&session.id, vec![instruction.clone()])
            .await
            .unwrap();

        let services = manager.services_snapshot();
        let installed = services.session_instruction_overrides(&session.id);
        assert_eq!(installed.len(), 1);
        assert_eq!(installed[0].path, instruction.path);
        assert_eq!(installed[0].content, instruction.content);
        assert!(services.session_instruction_overrides("ses_other").is_empty());
    }

    #[tokio::test]
    async fn reloaded_configuration_is_used_by_new_sessions() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let memory = Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        let bus = Bus::new(16);
        let identity = Arc::new(crate::identity::Identity::anonymous());
        let manager = SessionManager::new(
            Arc::new(config.clone()),
            Arc::clone(&storage),
            bus.clone(),
            test_provider_backend(),
            Arc::new(crate::tool::ToolRegistry::new(Vec::new())),
            Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                &dir.path().to_string_lossy(),
                crate::permission::Mode::DenyAll,
                bus.clone(),
                storage.permissions().clone(),
            )),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
            identity.clone(),
        );
        let before = manager.create(CreateOptions::default()).await.unwrap();

        let reloaded = Config { model: Some("example/reloaded-model".into()), ..Config::default() };
        let providers = test_provider_backend();
        manager.reload_configuration(Arc::new(reloaded), providers);
        let after = manager.create(CreateOptions::default()).await.unwrap();

        assert_ne!(before.id, after.id);
        assert_eq!(after.model_ref.as_deref(), Some("example/reloaded-model"));
        manager.shutdown().await;
        assert!(manager.create(CreateOptions::default()).await.is_err());
    }

    #[test]
    fn prompts_keep_their_admission_policy_snapshot() {
        let item = |mode, generation| InboxItem {
            id: "inb_test".into(),
            kind: "prompt".into(),
            payload: serde_json::to_string(&PromptInput {
                text: "hello".into(),
                permission_mode: mode,
                policy_generation: generation,
                ..Default::default()
            })
            .unwrap(),
            delivery: Delivery::Steer,
            enqueued_at: 0,
            delivered_at: None,
            execution_id: None,
            cancelled_at: None,
        };
        assert_eq!(
            prompt_policy(
                &item(Some(crate::permission::Mode::Prompt), Some(2)),
                crate::permission::Mode::DenyAll,
                0
            )
            .unwrap(),
            (crate::permission::Mode::Prompt, 2)
        );
        assert_ne!(
            prompt_policy(
                &item(Some(crate::permission::Mode::Prompt), Some(2)),
                crate::permission::Mode::DenyAll,
                0
            )
            .unwrap(),
            prompt_policy(
                &item(Some(crate::permission::Mode::AutoAccept), Some(3)),
                crate::permission::Mode::DenyAll,
                0
            )
            .unwrap()
        );
        assert_eq!(
            prompt_policy(&item(None, None), crate::permission::Mode::DenyAll, 7).unwrap(),
            (crate::permission::Mode::DenyAll, 7)
        );
    }
}
