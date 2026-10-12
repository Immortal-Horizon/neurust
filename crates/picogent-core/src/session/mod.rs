//! Session lifecycle: creation, prompt admission, streaming steps, tool
//! execution, steering and interruption.

pub mod compact;
pub mod history;
pub mod runner;
pub mod stream;

use crate::agent::Agent;
use crate::bus::{kind, Bus};
use crate::catalog::ModelRef;
use crate::error::{Error, Result};
use crate::permission::{Permissions, SessionPermissions};
use crate::tool::ToolRegistry;
use crate::Config;
use picogent_store::{EventPage, Session, Store, TokenUsage};
use serde::Serialize;
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;


pub const DEFAULT_MAX_STEPS: u32 = 100;

#[derive(Clone, Debug, Default, Serialize)]
pub struct PromptInput {
    /// Optional durable inbox id for idempotent admission.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub text: String,
    /// File attachments as `data:<mime>;base64,...` URIs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
    /// Agent to switch to before running the prompt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Attachment {
    #[serde(rename = "type")]
    pub kind: AttachmentKind,
    pub mime: String,
    pub data: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AttachmentKind {
    Image,
    File,
}

#[derive(Clone, Debug, Default)]
pub struct CreateOptions {
    pub title: Option<String>,
    pub agent: Option<String>,
    pub model: Option<String>,
    pub parent_id: Option<String>,
}

pub enum Command {
    Prompt(PromptInput),
    Interrupt,
    Compact,
    SwitchAgent(String),
    SwitchModel(String),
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
}

pub type LiveSessions = Arc<std::sync::Mutex<HashMap<String, SessionHandle>>>;

pub struct SessionManager {
    pub config: Arc<Config>,
    pub store: Arc<Store>,
    pub bus: Bus,
    pub providers: Arc<crate::provider::registry::Registry>,
    pub tools: Arc<ToolRegistry>,
    pub permissions: Arc<Permissions>,
    pub cwd: PathBuf,
    pub workspace_root: PathBuf,
    live: LiveSessions,
}

impl SessionManager {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: Arc<Config>,
        store: Arc<Store>,
        bus: Bus,
        providers: Arc<crate::provider::registry::Registry>,
        tools: Arc<ToolRegistry>,
        permissions: Arc<Permissions>,
        cwd: PathBuf,
        workspace_root: PathBuf,
    ) -> Self {
        SessionManager {
            config,
            store,
            bus,
            providers,
            tools,
            permissions,
            cwd,
            workspace_root,
            live: Arc::new(std::sync::Mutex::new(HashMap::new())),
        }
    }

    /// Creates a session row and starts its actor.
    pub async fn create(&self, options: CreateOptions) -> Result<Session> {
        let agents = self.agents();
        let project_id = self.store.ensure_project(&self.cwd.to_string_lossy())?;
        let agent_id = options
            .agent
            .clone()
            .filter(|id| crate::agent::get(&agents, id).is_some())
            .unwrap_or_else(|| crate::agent::default_id(&self.config, &agents));
        let configured_model = options
            .model
            .clone()
            .or_else(|| crate::agent::get(&agents, &agent_id).and_then(|agent| agent.model.clone()))
            .or_else(|| self.config.model.clone())
            .or_else(|| {
                crate::provider::registry::default_model(&self.config, self.providers.catalog())
                    .map(|model| model.to_string_ref())
            });

        let now = picogent_store::store::now_ms();
        let session = Session {
            id: crate::id::session(),
            parent_id: options.parent_id,
            project_id,
            title: options.title,
            agent_id: Some(agent_id),
            model_ref: configured_model,
            created_at: now,
            updated_at: now,
            archived_at: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        self.store.create_session(&session)?;
        self.start_actor(session.clone());
        self.bus.publish(kind::SESSION_CREATED, Some(&session.id), &session);
        Ok(session)
    }

    pub async fn get(&self, id: &str) -> Result<Session> {
        self.store
            .session(id)?
            .ok_or_else(|| Error::SessionNotFound { session: id.to_string() })
    }

    pub async fn list(&self, limit: usize) -> Result<Vec<Session>> {
        let project = self.store.ensure_project(&self.cwd.to_string_lossy())?;
        Ok(self.store.sessions(&project, limit)?)
    }

    /// Enqueues a prompt; it is admitted immediately when the session is idle
    /// and otherwise delivered at the next step boundary.
    ///
    /// Persistence happens by projection, so the bus must be durable. Without
    /// a store a turn would run, stream, and leave nothing behind — which is
    /// the silent data loss this refuses to allow.
    pub async fn prompt(&self, session_id: &str, input: PromptInput) -> Result<()> {
        if !self.bus.is_durable() {
            return Err(Error::msg(
                "the session bus has no store: the turn would not be persisted",
            ));
        }
        let handle = self.actor(session_id).await?;
        handle
            .tx
            .send(Command::Prompt(input))
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    pub async fn interrupt(&self, session_id: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
        // Raise the flag first: the actor may be mid-turn and will not reach its
        // command queue until the turn ends.
        handle.interrupted.store(true, Ordering::SeqCst);
        handle
            .tx
            .send(Command::Interrupt)
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    pub async fn compact(&self, session_id: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
        handle
            .tx
            .send(Command::Compact)
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    pub async fn switch_agent(&self, session_id: &str, agent_id: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
        handle
            .tx
            .send(Command::SwitchAgent(agent_id.to_string()))
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    pub async fn switch_model(&self, session_id: &str, model: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
        handle
            .tx
            .send(Command::SwitchModel(model.to_string()))
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    /// Reads the durable event log for a session.
///
/// `after` is a sequence cursor, not a timestamp. The returned `cursor` is the
/// position to resume from; passing it back yields only what is new, which is
/// how a follower bridges the gap between a replay and the live stream.
///
/// Synchronous on purpose: this is a store read, and making it `async` forces
/// every caller into a runtime context it may not have.
pub fn replay(&self, session_id: &str, after: i64) -> Result<EventPage> {
    self.store
        .events_after(session_id, after, 1000)
        .map_err(Error::from)
}

/// The highest sequence written for a session; `0` when it has no history.
pub fn replay_cursor(&self, session_id: &str) -> Result<i64> {
    self.store.event_cursor(session_id).map_err(Error::from)
}

/// Rebuilds a session's read model from its durable log.
///
/// This is the recovery path. It clears the projection and replays every event
/// through the same projector a live subscriber would have seen, so the result
/// is byte-for-byte what the read model was before — which is the property
/// that makes the log authoritative.
pub fn rebuild_from_log(&self, session_id: &str) -> Result<usize> {
    self.store.rebuild_projection(session_id).map_err(Error::from)
}

    pub async fn shutdown(&self) {
        let handles: Vec<SessionHandle> = self.live.lock().unwrap().values().cloned().collect();
        for handle in handles {
            handle.tx.send(Command::Shutdown).ok();
        }
        self.live.lock().unwrap().clear();
    }

    /// Check if a session has an active execution claim or running actor.
    pub async fn is_active(&self, session_id: &str) -> bool {
        let claim_exists = self.store.get_execution_claim_attempt(session_id).ok().flatten().is_some();
        let handle_active = {
            let live = self.live.lock().unwrap();
            live.contains_key(session_id)
        };
        claim_exists || handle_active
    }

    /// Wait (polling) until the session is idle (no claim, no active handle).
    /// This is a basic analog to the reference `awaitIdle()`.
    pub async fn await_idle(&self, session_id: &str) -> Result<()> {
        for _ in 0..60 {
            if !self.is_active(session_id).await {
                return Ok(());
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
        Err(Error::msg(format!("session {} did not become idle", session_id)))
    }

    pub async fn recover(&self) -> Result<Vec<Session>> {
        let claims = self.store.list_execution_claims()?;
        let mut recovered = Vec::new();
        for session_id in claims {
            // Only recover if the session exists and has no active handle.
            let session = match self.get(&session_id).await {
                Ok(s) => s,
                Err(_) => continue,
            };
            let active = {
                let live = self.live.lock().unwrap();
                live.contains_key(&session_id)
            };
            if active {
                continue; // Already running; skip recovery.
            }
            let sid = session.id.clone();
            // Recover by starting a new actor for the interrupted session.
            // The execution claim remains so the next terminal event can release it.
            self.start_actor(session.clone());
            recovered.push(session);
            self.bus.publish(
                kind::SESSION_EXECUTION_RECOVERED,
                Some(&sid),
                json!({"recovered": true, "claim_attempt": self.store.get_execution_claim_attempt(&sid).ok().flatten()}),
            );
            tracing::info!("recovered interrupted session: {}", session_id);
        }
        Ok(recovered)
    }

    pub fn agents(&self) -> Vec<Agent> {
        crate::agent::load(&self.config)
    }

    async fn actor(&self, session_id: &str) -> Result<SessionHandle> {
        if let Some(handle) = self.live.lock().unwrap().get(session_id).cloned() {
            return Ok(handle);
        }
        let session = self.get(session_id).await?;
        Ok(self.start_actor(session))
    }

    fn start_actor(&self, session: Session) -> SessionHandle {
        let (tx, rx) = mpsc::unbounded_channel();
        let interrupted = Arc::new(AtomicBool::new(false));
        let handle = SessionHandle {
            id: session.id.clone(),
            tx,
            interrupted: Arc::clone(&interrupted),
        };
        // A std mutex is fine here: the lock is held only for a hash insert.
        self.live.lock().unwrap().insert(session.id.clone(), handle.clone());

        let plugins = Arc::new({
            let mut registry = crate::plugin::PluginRegistry::new();
            // Load plugins from workspace root (`.opencode/plugins/`).
            registry.load_plugins(&self.workspace_root).ok();
            // Register the basic native compaction plugin (Phase 1 reference analog).
            registry.register(Box::new(crate::plugin::NativeCompactionPlugin)).ok();
            registry
        });
        let runtime = SessionRuntime {
            config: Arc::clone(&self.config),
            store: Arc::clone(&self.store),
            bus: self.bus.clone(),
            providers: Arc::clone(&self.providers),
            tools: Arc::clone(&self.tools),
            permissions: Arc::clone(&self.permissions),
            plugins: Arc::clone(&plugins),
            cwd: self.cwd.clone(),
            workspace_root: self.workspace_root.clone(),
        };
        tokio::spawn(async move {
            let actor = runtime.actor(session);
            actor.run(rx, interrupted).await;
        });
        handle
    }
}

/// Per-session runtime, shared immutably by the actor task.
pub struct SessionRuntime {
    pub config: Arc<Config>,
    pub store: Arc<Store>,
    pub bus: Bus,
    pub providers: Arc<crate::provider::registry::Registry>,
    pub tools: Arc<ToolRegistry>,
    pub permissions: Arc<Permissions>,
    pub plugins: Arc<crate::plugin::PluginRegistry>,
    pub cwd: PathBuf,
    pub workspace_root: PathBuf,
}

impl SessionRuntime {
    pub fn actor(&self, session: Session) -> SessionActor<'_> {
        let agents = crate::agent::load(&self.config);
        let agent_id = session
            .agent_id
            .clone()
            .filter(|id| crate::agent::get(&agents, id).is_some())
            .unwrap_or_else(|| crate::agent::default_id(&self.config, &agents));
        let model = session
            .model_ref
            .clone()
            .and_then(|text| ModelRef::parse(&text))
            .or_else(|| {
                crate::agent::get(&agents, &agent_id)
                    .and_then(|agent| agent.model.clone())
                    .and_then(|text| ModelRef::parse(&text))
            })
            .or_else(|| self.config.model.as_deref().and_then(ModelRef::parse))
            .or_else(|| crate::provider::registry::default_model(&self.config, self.providers.catalog()))
            .unwrap_or_else(|| ModelRef {
                provider: "anthropic".to_string(),
                model: "claude-sonnet-4-6".to_string(),
                variant: None,
            });

        SessionActor {
            runtime: self,
            session,
            agent_id,
            model,
            step: 0,
            queue: VecDeque::new(),
            interrupted: Arc::new(AtomicBool::new(false)),
            running: false,
            shutdown_requested: false,
        }
    }
}

pub struct SessionActor<'a> {
    pub runtime: &'a SessionRuntime,
    pub session: Session,
    pub agent_id: String,
    pub model: ModelRef,
    pub step: u32,
    pub queue: VecDeque<PromptInput>,
    pub interrupted: Arc<AtomicBool>,
    pub running: bool,
    pub shutdown_requested: bool,
}

impl SessionActor<'_> {
    /// Admits a prompt to the durable inbox. Returns true if the session
    /// should proceed (new or undelivered retry), false if already delivered.
    pub async fn admit_inbox(&mut self, input: &mut PromptInput) -> Result<bool> {
        let item_id = input.id.as_ref().cloned().unwrap_or_else(|| crate::id::inbox());
        // Check idempotency / existing item
        let existing = self.runtime.store.get_inbox_item(&item_id, &self.session.id)?;
        if let Some((_, _, _, delivered_at, cancelled_at)) = existing {
            if delivered_at.is_some() || cancelled_at.is_some() {
                return Ok(false); // already delivered or cancelled; skip entirely
            }
            // Existing undelivered retry — propagate id back so delivery matches
            input.id = Some(item_id);
            return Ok(true);
        }
        // Insert new durable inbox item
        let payload = serde_json::to_string(&json!({
            "text": input.text,
            "attachments": input.attachments,
            "agent": input.agent
        }))?;
        self.runtime.store.insert_inbox(
            &item_id,
            &self.session.id,
            "prompt",
            &payload,
            None,
            picogent_store::store::now_ms(),
        )?;
        input.id = Some(item_id.clone());
        // Emit durable admission event.
        self.runtime.bus.publish(
            kind::SESSION_INBOX_ENQUEUED,
            Some(&self.session.id),
            json!({"inbox_id": item_id, "type": "prompt", "delivery": "steer"}),
        );
        Ok(true)
    }

    /// Admits durable synthetic input, the analog of reference synthetic admission.
    pub async fn admit_synthetic(&mut self, text: &str, description: Option<&str>, delivery: &str) -> Result<bool> {
        let item_id = crate::id::inbox();
        let payload = serde_json::to_string(&json!({
            "text": text,
            "description": description,
            "delivery": delivery,
        }))?;
        self.runtime.store.insert_inbox(
            &item_id,
            &self.session.id,
            "synthetic",
            &payload,
            None,
            picogent_store::store::now_ms(),
        )?;
        self.runtime.bus.publish(
            kind::SESSION_INBOX_ENQUEUED,
            Some(&self.session.id),
            json!({"inbox_id": item_id, "type": "synthetic", "delivery": delivery}),
        );
        Ok(true)
    }

    /// Basic promotion service: promotes pending steers before queued inputs.
    /// This is a minimal analog to the reference `SessionInbox.promote()`.
    pub async fn promote(&mut self, scope: &str) -> Result<usize> {
        let session_id = self.session.id.clone();
        // Read pending steers (delivery = 'steer')
        let pending = self.runtime.store.pending_inbox(&session_id)?;
        // Note: pending_inbox only returns undelivered items; for basic promotion,
        // we treat the first pending item as promotable based on scope.
        // A full promotion service requires delivery-mode-aware queries.
        if pending.is_empty() {
            return Ok(0);
        }
        let promoted = if scope == "steer" {
            // For basic steer promotion, deliver the first pending item.
            let (first_id, _, _) = &pending[0];
            self.runtime.store.deliver_inbox(first_id, &session_id, picogent_store::store::now_ms()).ok();
            self.runtime.bus.publish(
                kind::SESSION_INBOX_DELIVERED,
                Some(&session_id),
                json!({"inbox_id": first_id, "scope": "steer"}),
            );
            1
        } else {
            // For input scope, also deliver the first pending item.
            let (first_id, _, _) = &pending[0];
            self.runtime.store.deliver_inbox(first_id, &session_id, picogent_store::store::now_ms()).ok();
            self.runtime.bus.publish(
                kind::SESSION_INBOX_DELIVERED,
                Some(&session_id),
                json!({"inbox_id": first_id, "scope": "input"}),
            );
            1
        };
        Ok(promoted)
    }

    pub async fn run(mut self, mut rx: mpsc::UnboundedReceiver<Command>, interrupted: Arc<AtomicBool>) {
        while let Some(command) = rx.recv().await {
            match command {
                Command::Prompt(mut input) => {
                    match self.admit_inbox(&mut input).await {
                        Ok(true) => {},
                        Ok(false) => { continue; },
                        Err(err) => {
                            tracing::error!("admit_inbox failed: {err}");
                            continue;
                        }
                    }
                    if self.running {
                        // Steering: delivered at the next step boundary.
                        self.queue.push_back(input);
                        // Ensure queued item is linked to durable inbox for later delivery tracking.
                        // (The inbox row was already inserted by admit_inbox above.)
                        self.runtime.bus.publish(
                            kind::SESSION_QUEUED,
                            Some(&self.session.id),
                            json!({"queued": self.queue.len()}),
                        );
                        continue;
                    }
                    // `run_prompt` awaits to completion, so the command queue is
                    // blocked for the whole turn. The shared flag is how an
                    // interrupt reaches an in-flight step.
                    let mut turn = self;
                    let token = Arc::clone(&interrupted);
                    SessionRuntime::run_prompt(&mut turn, input, token).await;
                    self = turn;
                    continue;
                }
                Command::Interrupt => {
                    self.interrupted.store(true, Ordering::SeqCst);
                }
                Command::Compact => {
                    if self.running {
                        // Queue compaction control item; also admit durable compaction.
                        self.queue.push_back(PromptInput::default());
                        // Durable admission for compaction control.
                        let compaction_id = crate::id::inbox();
                        let payload = serde_json::to_string(&json!({"delivery": "steer"})).unwrap_or_else(|_| "{}".to_string());
                        self.runtime.store.insert_inbox(
                            &compaction_id,
                            &self.session.id,
                            "compaction",
                            &payload,
                            None,
                            picogent_store::store::now_ms(),
                        ).ok();
                        self.runtime.bus.publish(
                            kind::SESSION_INBOX_ENQUEUED,
                            Some(&self.session.id),
                            json!({"inbox_id": compaction_id, "type": "compaction", "delivery": "steer"}),
                        );
                        continue;
                    }
                    if let Err(err) = self.compact().await {
                        tracing::error!("compaction failed: {err}");
                    }
                }
                Command::SwitchAgent(agent_id) => self.switch_agent(&agent_id).await,
                Command::SwitchModel(model) => self.switch_model(&model).await,
                Command::Shutdown => {
                    self.shutdown_requested = true;
                    break;
                }
            }
        }
    }
}

pub(crate) fn session_permissions(
    permissions: &Arc<Permissions>,
    config: &Config,
    agent: &Agent,
    project_id: &str,
    workspace_root: &str,
) -> SessionPermissions {
    Permissions::scoped(
        permissions,
        crate::permission::policy_for(config, agent, project_id, workspace_root),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bus with no store would run the turn and persist nothing. The manager
    /// must refuse rather than lose a conversation quietly.
    #[tokio::test]
    async fn a_non_durable_bus_refuses_to_run_a_turn() {
        let dir = tempfile::tempdir().unwrap();
        let config = Config::default();
        let store = Arc::new(picogent_store::Store::memory().unwrap());
        let bus = Bus::new(16);
        let manager = SessionManager::new(
            Arc::new(config.clone()),
            Arc::clone(&store),
            bus.clone(),
            Arc::new(crate::provider::registry::Registry::build(
                &config,
                crate::catalog::Catalog::bundled(),
            )),
            Arc::new(crate::tool::ToolRegistry::builtin()),
            Arc::new(crate::permission::Permissions::new(
                &config,
                "prj",
                &dir.path().to_string_lossy(),
                crate::permission::Mode::DenyAll,
                bus,
                Arc::clone(&store),
            )),
            dir.path().to_path_buf(),
            dir.path().to_path_buf(),
        );

        let session = manager.create(CreateOptions::default()).await.unwrap();
        let error = manager
            .prompt(
                &session.id,
                PromptInput { id: None, text: "hi".into(), attachments: vec![], agent: None },
            )
            .await
            .expect_err("a non-durable bus must refuse");
        assert!(
            error.to_string().contains("not be persisted"),
            "unhelpful error: {error}"
        );
    }
}

use serde_json::json;
