//! Small, safe-by-default wiring for a Neurust session runtime.

use neurust_core::bus::Bus;
use neurust_core::config::Config;
use neurust_core::identity::Identity;
use neurust_core::log::Storage;
use neurust_core::memory::{self, Memory};
use neurust_core::model::{PartKind, Role};
use neurust_core::permission::{Mode, Permissions};
use neurust_core::provider::ProviderBackend;
use neurust_core::session::SessionManager;
use neurust_core::tool::ToolRegistry;
use neurust_core::tool::{ToolRegistration, WorkspaceFs, WorkspaceFsProvider};
use neurust_core::workspace::WorkspaceContextProvider;
use neurust_core::{Error, ModelRef, Result};
use std::path::PathBuf;
use std::sync::Arc;

/// Builds a session runtime with an in-memory store and no workspace by default.
///
/// Hosts opt into workspace discovery and filesystem access explicitly. A
/// durable store can replace the in-memory default before `build`.
pub struct RuntimeBuilder {
    config: Arc<Config>,
    providers: Arc<dyn ProviderBackend>,
    identity: Arc<Identity>,
    tools: Vec<Arc<ToolRegistration>>,
    storage: Option<Arc<Storage>>,
    workspace: Option<(PathBuf, PathBuf)>,
    project_id: String,
    permission_mode: Mode,
    instruction_workspace_fs: Option<Arc<dyn WorkspaceFs>>,
    tool_workspace_fs: Option<Arc<dyn WorkspaceFsProvider>>,
    repo_state_provider: Option<Arc<dyn neurust_core::vcs::RepoStateProvider>>,
    workspace_context_provider: Option<Arc<dyn WorkspaceContextProvider>>,
}

/// The assembled runtime and the durable ports it was built over.
pub struct AgentRuntime {
    /// Session lifecycle and execution API.
    pub sessions: SessionManager,
    /// Storage ports shared with the session manager.
    pub storage: Arc<Storage>,
    /// Event bus backed by the same durable event log.
    pub bus: Bus,
}

/// Builds a tool-using agent from one provider backend and model.
///
/// This is a convenience layer over [`RuntimeBuilder`]. It uses the same
/// session engine and turn loop, and keeps the safe `DenyAll` tool policy unless
/// the host explicitly selects another mode.
pub struct AgentBuilder {
    runtime: RuntimeBuilder,
    model: ModelRef,
    agent_id: Option<String>,
}

/// A small agent client that runs prompts in fresh sessions.
pub struct AgentClient {
    runtime: AgentRuntime,
    model: ModelRef,
    agent_id: Option<String>,
}

impl AgentBuilder {
    #[must_use]
    pub fn new(providers: Arc<dyn ProviderBackend>, model: ModelRef) -> Self {
        Self { runtime: RuntimeBuilder::new(providers), model, agent_id: None }
    }

    #[must_use]
    pub fn tool(mut self, tool: Arc<ToolRegistration>) -> Self {
        self.runtime.tools.push(tool);
        self
    }

    #[must_use]
    pub fn with_tools(mut self, tools: Vec<Arc<ToolRegistration>>) -> Self {
        self.runtime.tools = tools;
        self
    }

    #[must_use]
    pub fn with_agent_id(mut self, agent_id: impl Into<String>) -> Self {
        self.agent_id = Some(agent_id.into());
        self
    }

    #[must_use]
    pub fn with_config(mut self, config: Arc<Config>) -> Self {
        self.runtime = self.runtime.with_config(config);
        self
    }

    #[must_use]
    pub fn with_identity(mut self, identity: Arc<Identity>) -> Self {
        self.runtime = self.runtime.with_identity(identity);
        self
    }

    #[must_use]
    pub fn with_storage(mut self, storage: Arc<Storage>) -> Self {
        self.runtime = self.runtime.with_storage(storage);
        self
    }

    #[must_use]
    pub fn with_permission_mode(mut self, mode: Mode) -> Self {
        self.runtime = self.runtime.with_permission_mode(mode);
        self
    }

    #[must_use]
    pub fn with_workspace(mut self, cwd: PathBuf, root: PathBuf) -> Self {
        self.runtime = self.runtime.with_workspace(cwd, root);
        self
    }

    #[must_use]
    pub fn build(self) -> AgentClient {
        AgentClient { runtime: self.runtime.build(), model: self.model, agent_id: self.agent_id }
    }
}

impl AgentClient {
    /// Runs one prompt in a fresh session and returns its final assistant text.
    ///
    /// # Errors
    ///
    /// Returns an engine or storage error if session creation, prompt admission,
    /// execution, or transcript retrieval fails. A completed turn without a
    /// textual assistant response is also reported as an error.
    pub async fn run(&self, prompt: impl Into<String>) -> Result<String> {
        let mut events = self.runtime.bus.subscribe();
        let session = self
            .runtime
            .sessions
            .create(neurust_core::session::CreateOptions {
                agent: self.agent_id.clone(),
                model: Some(self.model.to_string_ref()),
                ..Default::default()
            })
            .await?;
        let cursor = self.runtime.storage.log().cursor(&session.id)?;
        self.runtime
            .sessions
            .prompt(&session.id, neurust_core::session::PromptInput::new(prompt))
            .await?;
        wait_for_turn(&mut events, &self.runtime.storage, &session.id, cursor).await?;
        let messages =
            self.runtime.storage.transcript().messages_with_parts(&session.id, 10_000)?;
        let message = messages
            .into_iter()
            .rev()
            .find(|message| message.message.role == Role::Assistant)
            .ok_or_else(|| Error::msg("agent turn completed without an assistant message"))?;
        if let Some(error) = message.message.error {
            return Err(Error::msg(error));
        }
        let text = message
            .parts
            .into_iter()
            .filter(|part| part.kind == PartKind::Text)
            .filter_map(|part| part.text)
            .collect::<String>();
        if text.is_empty() {
            return Err(Error::msg("agent turn completed without a textual response"));
        }
        Ok(text)
    }
}

async fn wait_for_turn(
    events: &mut tokio::sync::broadcast::Receiver<neurust_core::bus::Event>,
    storage: &Storage,
    session_id: &str,
    mut cursor: i64,
) -> Result<()> {
    use neurust_core::bus::kind;

    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(300);
    let terminal = |event: &neurust_core::bus::Event| {
        event.session_id.as_deref() == Some(session_id)
            && matches!(
                event.kind.as_str(),
                kind::SESSION_EXECUTION_SUCCEEDED
                    | kind::SESSION_EXECUTION_FAILED
                    | kind::SESSION_EXECUTION_INTERRUPTED
            )
    };
    let outcome = |kind: &str, data: &serde_json::Value| -> Result<()> {
        if kind == kind::SESSION_EXECUTION_SUCCEEDED {
            return Ok(());
        }
        let error = data
            .get("error")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("agent turn did not succeed");
        Err(Error::msg(error.to_owned()))
    };

    loop {
        match tokio::time::timeout_at(deadline, events.recv()).await {
            Ok(Ok(event)) if terminal(&event) => return outcome(&event.kind, &event.data),
            Ok(Ok(_)) => {}
            Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_)))
            | Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => {
                let page = storage.log().read_after(session_id, cursor, 4096)?;
                cursor = page.cursor;
                if let Some(event) = page.events.iter().find(|event| {
                    matches!(
                        event.kind.as_str(),
                        kind::SESSION_EXECUTION_SUCCEEDED
                            | kind::SESSION_EXECUTION_FAILED
                            | kind::SESSION_EXECUTION_INTERRUPTED
                    )
                }) {
                    if event.kind == kind::SESSION_EXECUTION_SUCCEEDED {
                        return Ok(());
                    }
                    let data: serde_json::Value = serde_json::from_str(&event.payload)?;
                    return outcome(&event.kind, &data);
                }
                if events.is_closed() {
                    return Err(Error::msg("agent event stream closed before the turn finished"));
                }
            }
            Err(_) => return Err(Error::msg("agent turn did not finish before the timeout")),
        }
    }
}

impl RuntimeBuilder {
    /// Creates a workspaceless runtime builder.
    #[must_use]
    pub fn new(providers: Arc<dyn ProviderBackend>) -> Self {
        Self {
            config: Arc::new(Config::default()),
            providers,
            identity: Arc::new(Identity::anonymous()),
            tools: Vec::new(),
            storage: None,
            workspace: None,
            project_id: "default".into(),
            permission_mode: Mode::DenyAll,
            instruction_workspace_fs: None,
            tool_workspace_fs: None,
            repo_state_provider: None,
            workspace_context_provider: None,
        }
    }

    #[must_use]
    pub fn with_config(mut self, config: Arc<Config>) -> Self {
        self.config = config;
        self
    }

    #[must_use]
    pub fn with_identity(mut self, identity: Arc<Identity>) -> Self {
        self.identity = identity;
        self
    }

    #[must_use]
    pub fn with_tools(mut self, tools: Vec<Arc<ToolRegistration>>) -> Self {
        self.tools = tools;
        self
    }

    #[must_use]
    pub fn with_storage(mut self, storage: Arc<Storage>) -> Self {
        self.storage = Some(storage);
        self
    }

    /// Sets the current directory and root for workspace-aware sessions.
    ///
    /// Filesystem discovery is installed automatically when the `workspace`
    /// facade feature is enabled; otherwise the host must provide a context
    /// component with [`Self::with_workspace_context_provider`].
    #[must_use]
    pub fn with_workspace(mut self, cwd: PathBuf, root: PathBuf) -> Self {
        self.workspace = Some((cwd, root));
        #[cfg(feature = "workspace")]
        {
            self.workspace_context_provider =
                Some(Arc::new(neurust_workspace::FilesystemWorkspaceContext));
        }
        self
    }

    /// Installs a host-owned workspace discovery component.
    #[must_use]
    pub fn with_workspace_context_provider(
        mut self,
        provider: Arc<dyn WorkspaceContextProvider>,
    ) -> Self {
        self.workspace_context_provider = Some(provider);
        self
    }

    #[must_use]
    pub fn with_project_id(mut self, project_id: impl Into<String>) -> Self {
        self.project_id = project_id.into();
        self
    }

    #[must_use]
    pub fn with_permission_mode(mut self, mode: Mode) -> Self {
        self.permission_mode = mode;
        self
    }

    /// Installs the separate read capability used for project instruction
    /// discovery. It does not authorize ordinary tool calls.
    #[must_use]
    pub fn with_instruction_workspace_fs(mut self, fs: Arc<dyn WorkspaceFs>) -> Self {
        self.instruction_workspace_fs = Some(fs);
        self
    }

    /// Installs per-call workspace access. Instruction discovery remains a
    /// separate capability and is not enabled by this setting.
    #[must_use]
    pub fn with_tool_workspace_fs(mut self, provider: Arc<dyn WorkspaceFsProvider>) -> Self {
        self.tool_workspace_fs = Some(provider);
        self
    }

    #[must_use]
    pub fn with_repo_state_provider(
        mut self,
        provider: Arc<dyn neurust_core::vcs::RepoStateProvider>,
    ) -> Self {
        self.repo_state_provider = Some(provider);
        self
    }

    /// Builds the runtime. The default in-memory store is process-local and
    /// should be replaced when sessions must survive a restart.
    #[must_use]
    pub fn build(self) -> AgentRuntime {
        let storage = self.storage.unwrap_or_else(|| {
            let memory = Arc::new(Memory::new());
            memory::storage(&memory)
        });
        let bus = Bus::with_log(256, storage.log().clone());
        let root = self
            .workspace
            .as_ref()
            .map_or_else(String::new, |(_, root)| root.to_string_lossy().into_owned());
        let permissions = Arc::new(Permissions::new(
            &self.config,
            &self.project_id,
            &root,
            self.permission_mode,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let tools = Arc::new(ToolRegistry::new(self.tools));
        let sessions = match self.workspace {
            Some((cwd, root)) => SessionManager::new(
                self.config,
                Arc::clone(&storage),
                bus.clone(),
                self.providers,
                tools,
                permissions,
                cwd,
                root,
                self.identity,
            ),
            None => SessionManager::new_without_workspace(
                self.config,
                Arc::clone(&storage),
                bus.clone(),
                self.providers,
                tools,
                permissions,
                self.identity,
            ),
        };
        let sessions = if let Some(provider) = self.repo_state_provider {
            sessions.with_repo_state_provider(provider)
        } else {
            sessions
        };
        let sessions = if let Some(provider) = self.workspace_context_provider {
            sessions.with_workspace_context_provider(provider)
        } else {
            sessions
        };
        let sessions = if let Some(fs) = self.instruction_workspace_fs {
            sessions.with_instruction_workspace_fs(fs)
        } else {
            sessions
        };
        let sessions = if let Some(provider) = self.tool_workspace_fs {
            sessions.with_tool_workspace_fs_provider(provider)
        } else {
            sessions
        };
        AgentRuntime { sessions, storage, bus }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust_core::catalog::Catalog;
    use neurust_core::provider::{ChatRequest, ProviderError, ProviderStream};
    use neurust_core::session::CreateOptions;

    struct OfflineProvider;

    impl ProviderBackend for OfflineProvider {
        fn catalog(&self) -> &Catalog {
            Catalog::bundled()
        }

        fn default_model(
            &self,
            _config: &neurust_core::provider::ProviderSettings,
        ) -> Option<neurust_core::ModelRef> {
            neurust_core::ModelRef::parse("local/test")
        }

        fn stream<'a>(
            &'a self,
            _model: &'a neurust_core::ModelRef,
            _request: &'a ChatRequest,
        ) -> futures_util::future::BoxFuture<'a, std::result::Result<ProviderStream, ProviderError>>
        {
            Box::pin(async {
                Err(ProviderError::new("offline", "no completion expected in this test"))
            })
        }
    }

    struct TextProvider;

    impl ProviderBackend for TextProvider {
        fn catalog(&self) -> &Catalog {
            Catalog::bundled()
        }

        fn default_model(
            &self,
            _config: &neurust_core::provider::ProviderSettings,
        ) -> Option<neurust_core::ModelRef> {
            neurust_core::ModelRef::parse("local/test")
        }

        fn stream<'a>(
            &'a self,
            _model: &'a neurust_core::ModelRef,
            _request: &'a ChatRequest,
        ) -> futures_util::future::BoxFuture<'a, std::result::Result<ProviderStream, ProviderError>>
        {
            Box::pin(async {
                Ok(Box::pin(futures_util::stream::iter([
                    Ok(neurust_core::provider::StreamEvent::TextDelta(
                        "hello from the agent".into(),
                    )),
                    Ok(neurust_core::provider::StreamEvent::StepFinish {
                        usage: None,
                        finish: Some(neurust_core::provider::FinishReason::Stop),
                    }),
                ])) as ProviderStream)
            })
        }
    }

    #[tokio::test]
    async fn default_builder_creates_a_workspaceless_session_runtime() {
        let runtime = RuntimeBuilder::new(Arc::new(OfflineProvider)).build();
        let session = runtime.sessions.create(CreateOptions::default()).await.unwrap();
        assert!(!session.id.is_empty());
        assert_eq!(runtime.storage.log().cursor(&session.id).unwrap(), 1);
    }

    #[tokio::test]
    async fn agent_builder_runs_through_the_session_engine() {
        let agent = AgentBuilder::new(
            Arc::new(TextProvider),
            neurust_core::ModelRef::parse("local/test").unwrap(),
        )
        .build();

        assert_eq!(agent.run("say hello").await.unwrap(), "hello from the agent");
    }

    #[cfg(feature = "workspace")]
    #[test]
    fn workspace_feature_installs_the_optional_filesystem_discovery_component() {
        let workspace = tempfile::tempdir().unwrap();
        std::fs::write(workspace.path().join("AGENTS.md"), "project rules").unwrap();
        std::fs::write(workspace.path().join("EXTRA.md"), "configured rules").unwrap();
        let config =
            Arc::new(Config { instructions: vec!["EXTRA.md".to_owned()], ..Config::default() });
        let runtime = RuntimeBuilder::new(Arc::new(OfflineProvider))
            .with_config(config)
            .with_workspace(workspace.path().to_path_buf(), workspace.path().to_path_buf())
            .build();

        let instructions = runtime.sessions.services_snapshot().project_instructions();
        assert_eq!(instructions.len(), 1);
        assert_eq!(instructions[0].content, "project rules");
        let configured = runtime.sessions.services_snapshot().configured_instructions();
        assert_eq!(configured.len(), 1);
        assert_eq!(configured[0].content, "configured rules");
    }
}
