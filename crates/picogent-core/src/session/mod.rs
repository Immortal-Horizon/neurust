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
use picogent_store::{Session, Store, TokenUsage};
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
    pub async fn prompt(&self, session_id: &str, input: PromptInput) -> Result<()> {
        let handle = self.actor(session_id).await?;
        handle
            .tx
            .send(Command::Prompt(input))
            .map_err(|_| Error::msg("session is no longer running"))?;
        Ok(())
    }

    pub async fn interrupt(&self, session_id: &str) -> Result<()> {
        let handle = self.actor(session_id).await?;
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

    pub async fn replay(&self, session_id: &str, after: Option<i64>) -> Result<Vec<serde_json::Value>> {
        let items = self.store.replay_inbox(session_id, after)?;
        let events = items.into_iter().map(|(id, item_type, payload, delivered, cancelled, enqueued)| {
            serde_json::json!({
                "id": id,
                "session_id": session_id,
                "type": item_type,
                "payload": payload,
                "enqueued_at": enqueued,
                "delivered_at": delivered,
                "cancelled_at": cancelled,
                "kind": format!("session.inbox.{}", if delivered.is_some() { "delivered" } else if cancelled.is_some() { "cancelled" } else { "enqueued" }),
            })
        }).collect();
        Ok(events)
    }

    pub async fn shutdown(&self) {
        let handles: Vec<SessionHandle> = self.live.lock().unwrap().values().cloned().collect();
        for handle in handles {
            handle.tx.send(Command::Shutdown).ok();
        }
        self.live.lock().unwrap().clear();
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
        let handle = SessionHandle { id: session.id.clone(), tx };
        // A std mutex is fine here: the lock is held only for a hash insert.
        self.live.lock().unwrap().insert(session.id.clone(), handle.clone());

        let plugins = Arc::new(crate::plugin::PluginRegistry::new());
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
            actor.run(rx).await;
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
        input.id = Some(item_id);
        Ok(true)
    }

    pub async fn run(mut self, mut rx: mpsc::UnboundedReceiver<Command>) {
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
                    SessionRuntime::run_prompt(&mut self, input).await;
                }
                Command::Interrupt => {
                    self.interrupted.store(true, Ordering::SeqCst);
                }
                Command::Compact => {
                    if self.running {
                        self.queue.push_back(PromptInput::default());
                        continue;
                    }
                    if let Err(err) = self.compact().await {
                        tracing::error!("compaction failed: {err}");
                    }
                }
                Command::SwitchAgent(agent_id) => self.switch_agent(&agent_id).await,
                Command::SwitchModel(model) => self.switch_model(&model).await,
                Command::Shutdown => break,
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

use serde_json::json;
