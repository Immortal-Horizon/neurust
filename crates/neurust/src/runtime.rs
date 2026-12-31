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
use neurust_core::tool::{ToolExecutor, ToolRegistration, WorkspaceFs, WorkspaceFsProvider};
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
    tool_output_store: Option<Arc<dyn neurust_core::tool::ToolOutputStore>>,
    repo_state_provider: Option<Arc<dyn neurust_core::vcs::RepoStateProvider>>,
    workspace_context_provider: Option<Arc<dyn WorkspaceContextProvider>>,
    tool_executor: Option<Arc<dyn ToolExecutor>>,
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
    runtime: Arc<AgentRuntime>,
    model: ModelRef,
    agent_id: Option<String>,
}

/// Controls how long a convenience call waits. `None` waits without a caller
/// deadline; timing out never interrupts the durable session.
#[derive(Clone, Copy, Debug, Default)]
pub struct RunOptions {
    pub wait_timeout: Option<std::time::Duration>,
}

/// Result of a convenience run with a caller deadline.
#[derive(Debug)]
pub enum RunOutcome {
    Completed(String),
    /// The caller stopped waiting. The session remains admitted and can be
    /// inspected or waited on through this handle.
    TimedOut(ExecutionHandle),
}

/// Process-local observer for one admitted session execution.
///
/// The session and its event log may be durable when the host supplies durable
/// storage, but this handle itself contains a runtime reference and replay
/// cursor. It cannot be serialized or resumed in another process.
pub struct ExecutionHandle {
    runtime: Arc<AgentRuntime>,
    session_id: String,
    submission_id: String,
    admission_failure_sequence: u64,
}

impl std::fmt::Debug for ExecutionHandle {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ExecutionHandle")
            .field("session_id", &self.session_id)
            .finish_non_exhaustive()
    }
}

/// Durable state observed for an execution handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionStatus {
    Running,
    Idle,
    Succeeded,
    Failed(String),
    Interrupted,
    OutcomeUnknown(String),
}

impl AgentBuilder {
    #[must_use]
    pub fn new(providers: Arc<dyn ProviderBackend>, model: ModelRef) -> Self {
        Self { runtime: RuntimeBuilder::new(providers), model, agent_id: None }
    }

    /// Continues from a fully configured runtime builder when the convenience
    /// builder's forwarding methods do not cover a host capability.
    #[must_use]
    pub fn from_runtime(runtime: RuntimeBuilder, model: ModelRef) -> Self {
        Self { runtime, model, agent_id: None }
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
        AgentClient {
            runtime: Arc::new(self.runtime.build()),
            model: self.model,
            agent_id: self.agent_id,
        }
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
        self.start(prompt).await?.wait().await
    }

    /// Starts a durable execution and returns its handle as soon as prompt
    /// admission succeeds. Dropping the handle does not cancel the session.
    pub async fn start(&self, prompt: impl Into<String>) -> Result<ExecutionHandle> {
        let session = self
            .runtime
            .sessions
            .create(neurust_core::session::CreateOptions {
                agent: self.agent_id.clone(),
                model: Some(self.model.to_string_ref()),
                ..Default::default()
            })
            .await?;
        let admission_failure_sequence = self.runtime.bus.persistence_failure_sequence();
        let submission_id = neurust_core::id::inbox();
        let mut input = neurust_core::session::PromptInput::new(prompt);
        input.id = Some(submission_id.clone());
        self.runtime.sessions.prompt(&session.id, input).await?;
        Ok(ExecutionHandle {
            runtime: Arc::clone(&self.runtime),
            session_id: session.id,
            submission_id,
            admission_failure_sequence,
        })
    }

    /// Runs a prompt with an optional caller-side wait deadline. A timeout
    /// returns the live handle; it never implies that execution was cancelled.
    pub async fn run_with_options(
        &self,
        prompt: impl Into<String>,
        options: RunOptions,
    ) -> Result<RunOutcome> {
        let handle = self.start(prompt).await?;
        if let Some(timeout) = options.wait_timeout {
            return Ok(match handle.wait_for(timeout).await? {
                Some(text) => RunOutcome::Completed(text),
                None => RunOutcome::TimedOut(handle),
            });
        }
        Ok(RunOutcome::Completed(handle.wait().await?))
    }
}

impl ExecutionHandle {
    #[must_use]
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// Waits until durable execution state reaches a terminal event.
    pub async fn wait(&self) -> Result<String> {
        let Some(execution_id) = wait_for_terminal(
            &self.runtime,
            &self.session_id,
            &self.submission_id,
            self.admission_failure_sequence,
            None,
        )
        .await?
        else {
            return Err(Error::msg("execution wait ended without a terminal result"));
        };
        self.response_text(execution_id)
    }

    /// Waits up to a caller-owned duration. `None` means only that this caller
    /// stopped waiting; the execution remains active or recoverable.
    pub async fn wait_for(&self, timeout: std::time::Duration) -> Result<Option<String>> {
        if let Some(execution_id) = wait_for_terminal(
            &self.runtime,
            &self.session_id,
            &self.submission_id,
            self.admission_failure_sequence,
            Some(timeout),
        )
        .await?
        {
            Ok(Some(self.response_text(execution_id)?))
        } else {
            Ok(None)
        }
    }

    /// Explicitly interrupts the underlying session. This is distinct from a
    /// wait timeout and is persisted by the session engine.
    pub async fn cancel(&self) -> Result<()> {
        self.runtime.sessions.interrupt(&self.session_id).await
    }

    /// Returns the current durable terminal state, or whether the session is
    /// currently executing/idle.
    pub fn status(&self) -> Result<ExecutionStatus> {
        if let Some(execution_id) =
            self.runtime.sessions.submission_execution_id(&self.session_id, &self.submission_id)?
        {
            if let Some(outcome) =
                self.runtime.sessions.execution_outcome(&self.session_id, execution_id)?
            {
                return Ok(match outcome {
                    neurust_core::session::ExecutionOutcome::Succeeded => {
                        ExecutionStatus::Succeeded
                    }
                    neurust_core::session::ExecutionOutcome::Failed(error) => {
                        ExecutionStatus::Failed(error)
                    }
                    neurust_core::session::ExecutionOutcome::Interrupted => {
                        ExecutionStatus::Interrupted
                    }
                    neurust_core::session::ExecutionOutcome::OutcomeUnknown(error) => {
                        ExecutionStatus::OutcomeUnknown(error)
                    }
                });
            }
            return Ok(ExecutionStatus::Running);
        }
        if let Some(failure) = self
            .runtime
            .bus
            .execution_admission_failure(&self.session_id, self.admission_failure_sequence)
        {
            return Ok(ExecutionStatus::Failed(format!(
                "could not persist `{}` before execution began: {}",
                failure.event_kind, failure.error
            )));
        }
        Ok(if self.runtime.sessions.is_running(&self.session_id) {
            ExecutionStatus::Running
        } else {
            ExecutionStatus::Idle
        })
    }

    /// Subscribes to the runtime's live event bus. Consumers should filter by
    /// `session_id`; durable replay remains the source of truth.
    #[must_use]
    pub fn subscribe(&self) -> tokio::sync::broadcast::Receiver<neurust_core::bus::Event> {
        self.runtime.bus.subscribe()
    }

    fn response_text(&self, execution_id: i64) -> Result<String> {
        let message_ids =
            execution_assistant_message_ids(&self.runtime.storage, &self.session_id, execution_id)?;
        let messages =
            self.runtime.storage.transcript().messages_with_parts(&self.session_id, 10_000)?;
        let message = messages
            .into_iter()
            .rev()
            .find(|message| {
                message.message.role == Role::Assistant && message_ids.contains(&message.message.id)
            })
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

fn execution_assistant_message_ids(
    storage: &Storage,
    session_id: &str,
    execution_id: i64,
) -> Result<Vec<String>> {
    use neurust_core::bus::kind;

    let mut cursor = 0;
    let mut in_execution = false;
    let mut terminal_seen = false;
    let mut message_ids = Vec::new();
    loop {
        let page = storage.log().read_after(session_id, cursor, 4096)?;
        for event in &page.events {
            if event.kind == kind::SESSION_EXECUTION_STARTED && event.seq == execution_id {
                in_execution = true;
                continue;
            }
            if !in_execution {
                continue;
            }
            if matches!(
                event.kind.as_str(),
                kind::SESSION_EXECUTION_SUCCEEDED
                    | kind::SESSION_EXECUTION_FAILED
                    | kind::SESSION_EXECUTION_INTERRUPTED
            ) {
                let payload: serde_json::Value = serde_json::from_str(&event.payload)?;
                if payload.get("execution_id").and_then(serde_json::Value::as_i64)
                    == Some(execution_id)
                {
                    terminal_seen = true;
                    break;
                }
            }
            if event.kind == kind::MESSAGE_UPDATED {
                let payload: serde_json::Value = serde_json::from_str(&event.payload)?;
                let message = payload.get("info").unwrap_or(&payload);
                if let Some(id) = message.get("id").and_then(serde_json::Value::as_str)
                    && !message_ids.iter().any(|existing| existing == id)
                {
                    message_ids.push(id.to_owned());
                }
            }
        }
        if terminal_seen || page.events.is_empty() {
            break;
        }
        if page.cursor <= cursor {
            return Err(Error::msg("event log pagination did not make forward progress"));
        }
        cursor = page.cursor;
    }
    if !terminal_seen {
        return Err(Error::msg(format!("execution {execution_id} has no durable terminal event")));
    }
    Ok(message_ids)
}

async fn wait_for_terminal(
    runtime: &AgentRuntime,
    session_id: &str,
    submission_id: &str,
    admission_failure_sequence: u64,
    timeout: Option<std::time::Duration>,
) -> Result<Option<i64>> {
    use neurust_core::session::ExecutionOutcome;
    match runtime
        .sessions
        .wait_for_submission(session_id, submission_id, admission_failure_sequence, timeout)
        .await?
    {
        Some(ExecutionOutcome::Succeeded) => runtime
            .sessions
            .submission_execution_id(session_id, submission_id)?
            .map(Some)
            .ok_or_else(|| Error::msg("completed submission has no current execution owner")),
        Some(ExecutionOutcome::Failed(error)) => Err(Error::msg(error)),
        Some(ExecutionOutcome::Interrupted) => Err(Error::msg("agent execution was interrupted")),
        Some(ExecutionOutcome::OutcomeUnknown(error)) => {
            Err(Error::msg(format!("agent execution outcome is unknown: {error}")))
        }
        None => Ok(None),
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
            tool_output_store: None,
            repo_state_provider: None,
            workspace_context_provider: None,
            tool_executor: None,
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

    /// Sets the current directory and root used as workspace identity.
    ///
    /// This does not enable filesystem discovery. Compose that behavior
    /// separately with `with_filesystem_workspace` or install a
    /// host-owned provider with [`Self::with_workspace_context_provider`].
    #[must_use]
    pub fn with_workspace(mut self, cwd: PathBuf, root: PathBuf) -> Self {
        self.workspace = Some((cwd, root));
        self
    }

    /// Enables Neurust's filesystem-backed workspace discovery when the
    /// `workspace` facade feature is enabled.
    #[cfg(feature = "workspace")]
    #[must_use]
    pub fn with_filesystem_workspace(mut self) -> Self {
        self.workspace_context_provider =
            Some(Arc::new(neurust_workspace::FilesystemWorkspaceContext));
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

    /// Installs the host-owned executor used for all registered tools.
    #[must_use]
    pub fn with_tool_executor(mut self, executor: Arc<dyn ToolExecutor>) -> Self {
        self.tool_executor = Some(executor);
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

    /// Installs host-owned persistence for oversized tool output. Without this
    /// capability, results are truncated and the engine performs no filesystem IO.
    #[must_use]
    pub fn with_tool_output_store(
        mut self,
        store: Arc<dyn neurust_core::tool::ToolOutputStore>,
    ) -> Self {
        self.tool_output_store = Some(store);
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
        let sessions = if let Some(executor) = self.tool_executor {
            sessions.with_tool_executor(executor)
        } else {
            sessions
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
        let sessions = if let Some(store) = self.tool_output_store {
            sessions.with_tool_output_store(store)
        } else {
            sessions
        };
        AgentRuntime { sessions, storage, bus }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    use neurust_core::catalog::Catalog;
    use neurust_core::provider::{ChatRequest, ProviderError, ProviderStream};
    use neurust_core::session::CreateOptions;

    #[cfg(feature = "providers")]
    #[derive(Clone, Copy, Debug)]
    enum RoundTripDialect {
        Gemini,
        Responses,
    }

    #[cfg(feature = "providers")]
    struct ToolRoundTripProvider {
        dialect: RoundTripDialect,
        requests: std::sync::Mutex<Vec<ChatRequest>>,
    }

    #[cfg(feature = "providers")]
    impl ToolRoundTripProvider {
        fn translated(&self, fixture: &str) -> ProviderStream {
            let events = neurust_providers::provider::parse_fixture(fixture)
                .into_iter()
                .map(Ok::<_, ProviderError>);
            match self.dialect {
                RoundTripDialect::Gemini => {
                    Box::pin(neurust_providers::provider::gemini::Translator::new(
                        futures_util::stream::iter(events),
                    ))
                }
                RoundTripDialect::Responses => {
                    Box::pin(neurust_providers::provider::responses::Translator::new(
                        futures_util::stream::iter(events),
                    ))
                }
            }
        }
    }

    #[cfg(feature = "providers")]
    impl ProviderBackend for ToolRoundTripProvider {
        fn catalog(&self) -> &Catalog {
            Catalog::bundled()
        }

        fn default_model(
            &self,
            _config: &neurust_core::provider::ProviderSettings,
        ) -> Option<neurust_core::ModelRef> {
            None
        }

        fn stream<'a>(
            &'a self,
            _model: &'a neurust_core::ModelRef,
            request: &'a ChatRequest,
        ) -> futures_util::future::BoxFuture<'a, std::result::Result<ProviderStream, ProviderError>>
        {
            Box::pin(async move {
                let turn = {
                    let mut requests = self.requests.lock().unwrap();
                    requests.push(request.clone());
                    requests.len()
                };
                match (self.dialect, turn) {
                    (RoundTripDialect::Gemini, 1) => Ok(self.translated(
                        r#"data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"lookup","args":{"key":"item"}}}]},"finishReason":"STOP"}]}

"#,
                    )),
                    (RoundTripDialect::Responses, 1) => Ok(self.translated(concat!(
                        r#"event: response.output_item.added
data: {"type":"response.output_item.added","output_index":0,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup"}}

"#,
                        r#"event: response.function_call_arguments.delta
data: {"type":"response.function_call_arguments.delta","item_id":"fc_1","output_index":0,"delta":"{\"key\":\"item\"}"}

"#,
                        r#"event: response.output_item.done
data: {"type":"response.output_item.done","output_index":0,"item":{"type":"function_call","call_id":"call_1","name":"lookup"}}

"#,
                        r#"event: response.completed
data: {"type":"response.completed","response":{"status":"completed"}}

"#,
                    ))),
                    (dialect, 2) => {
                        assert!(request.messages.iter().any(|message| message.content.iter().any(
                            |content| matches!(content,
                                neurust_core::provider::WireContent::ToolResult { content, is_error: false, .. }
                                if content.contains("round-trip-value"))
                        )), "the second {dialect:?} request omitted the tool result");
                        let fixture = match dialect {
                            RoundTripDialect::Gemini => {
                                r#"data: {"candidates":[{"content":{"parts":[{"text":"final answer"}]},"finishReason":"STOP"}]}

"#
                            }
                            RoundTripDialect::Responses => concat!(
                                r#"event: response.output_text.delta
data: {"type":"response.output_text.delta","delta":"final answer"}

"#,
                                r#"event: response.completed
data: {"type":"response.completed","response":{"status":"completed"}}

"#,
                            ),
                        };
                        Ok(self.translated(fixture))
                    }
                    (_, _) => Err(ProviderError::new("fixture", "unexpected provider round")),
                }
            })
        }
    }

    #[cfg(feature = "providers")]
    struct LookupTool;

    #[cfg(feature = "providers")]
    impl neurust_core::tool::Tool for LookupTool {
        fn name(&self) -> &'static str {
            "lookup"
        }
        fn description(&self) -> &'static str {
            "Return the fixture value."
        }
        fn schema(&self) -> serde_json::Value {
            serde_json::json!({"type":"object"})
        }
        fn execute<'a>(
            &'a self,
            _context: &'a neurust_core::tool::ToolContext,
            _input: serde_json::Value,
        ) -> futures_util::future::BoxFuture<'a, neurust_core::Result<neurust_core::tool::ToolOutput>>
        {
            Box::pin(async {
                Ok(neurust_core::tool::ToolOutput {
                    text: "round-trip-value".into(),
                    ..Default::default()
                })
            })
        }
    }

    #[cfg(feature = "providers")]
    #[tokio::test]
    async fn gemini_and_responses_complete_a_full_tool_round_trip_offline() {
        for dialect in [RoundTripDialect::Gemini, RoundTripDialect::Responses] {
            let provider = Arc::new(ToolRoundTripProvider {
                dialect,
                requests: std::sync::Mutex::new(Vec::new()),
            });
            let mut config = Config::default();
            config.agent.insert(
                "assistant".into(),
                neurust_core::config::AgentConfig {
                    tools: [("lookup".to_string(), true)].into_iter().collect(),
                    ..Default::default()
                },
            );
            let client = AgentBuilder::new(
                provider.clone(),
                neurust_core::ModelRef::parse("openai/gpt-4.1").unwrap(),
            )
            .with_config(Arc::new(config))
            .with_permission_mode(neurust_core::permission::Mode::AutoAccept)
            .tool(Arc::new(neurust_core::tool::ToolRegistration::new(Arc::new(LookupTool))))
            .build();

            assert_eq!(client.run("look up item").await.unwrap(), "final answer");
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 2, "{dialect:?} did not continue after its tool call");
            assert!(requests[1].messages.iter().any(|message| message.content.iter().any(
                |content| matches!(content,
                    neurust_core::provider::WireContent::ToolResult { content, .. }
                    if content.contains("round-trip-value"))
            )));
        }
    }

    struct FailedToolHandoffProvider(Option<neurust_core::provider::FinishReason>);

    impl ProviderBackend for FailedToolHandoffProvider {
        fn catalog(&self) -> &Catalog {
            Catalog::bundled()
        }
        fn default_model(
            &self,
            _settings: &neurust_core::provider::ProviderSettings,
        ) -> Option<neurust_core::ModelRef> {
            None
        }
        fn stream<'a>(
            &'a self,
            _model: &'a neurust_core::ModelRef,
            _request: &'a ChatRequest,
        ) -> futures_util::future::BoxFuture<'a, std::result::Result<ProviderStream, ProviderError>>
        {
            let finish = self.0;
            Box::pin(async move {
                let mut events = vec![
                    Ok(neurust_core::provider::StreamEvent::ToolCallStart {
                        index: 0,
                        id: "call_1".into(),
                        name: "lookup".into(),
                        metadata: None,
                    }),
                    Ok(neurust_core::provider::StreamEvent::ToolCallDelta {
                        index: 0,
                        json: "{}".into(),
                    }),
                    Ok(neurust_core::provider::StreamEvent::ToolCallEnd { index: 0 }),
                ];
                if let Some(finish) = finish {
                    events.push(Ok(neurust_core::provider::StreamEvent::StepFinish {
                        usage: None,
                        finish: Some(finish),
                    }));
                }
                Ok(Box::pin(futures_util::stream::iter(events)) as ProviderStream)
            })
        }
    }

    struct SideEffectTool(Arc<std::sync::atomic::AtomicUsize>);

    impl neurust_core::tool::Tool for SideEffectTool {
        fn name(&self) -> &'static str {
            "lookup"
        }
        fn description(&self) -> &'static str {
            "Count executions."
        }
        fn schema(&self) -> serde_json::Value {
            serde_json::json!({"type":"object"})
        }
        fn execute<'a>(
            &'a self,
            _context: &'a neurust_core::tool::ToolContext,
            _input: serde_json::Value,
        ) -> futures_util::future::BoxFuture<'a, neurust_core::Result<neurust_core::tool::ToolOutput>>
        {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async {
                Ok(neurust_core::tool::ToolOutput {
                    text: "lookup-ran-once".into(),
                    ..Default::default()
                })
            })
        }
    }

    #[tokio::test]
    async fn terminal_failure_and_eof_never_execute_collected_tools() {
        for finish in [
            Some(neurust_core::provider::FinishReason::Length),
            Some(neurust_core::provider::FinishReason::ContentFilter),
            Some(neurust_core::provider::FinishReason::Error),
            None,
        ] {
            let executions = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let mut config = Config::default();
            config.retry.max_attempts = 1;
            config.agent.insert(
                "assistant".into(),
                neurust_core::config::AgentConfig {
                    tools: [("lookup".to_string(), true)].into_iter().collect(),
                    ..Default::default()
                },
            );
            let client = AgentBuilder::new(
                Arc::new(FailedToolHandoffProvider(finish)),
                neurust_core::ModelRef::parse("openai/gpt-4.1").unwrap(),
            )
            .with_config(Arc::new(config))
            .with_permission_mode(neurust_core::permission::Mode::AutoAccept)
            .tool(Arc::new(neurust_core::tool::ToolRegistration::new(Arc::new(SideEffectTool(
                Arc::clone(&executions),
            )))))
            .build();
            assert!(client.run("trigger an invalid handoff").await.is_err());
            assert_eq!(executions.load(std::sync::atomic::Ordering::SeqCst), 0);
        }
    }

    struct RetryHandoff(std::sync::atomic::AtomicUsize);

    impl ProviderBackend for RetryHandoff {
        fn catalog(&self) -> &Catalog {
            Catalog::bundled()
        }

        fn default_model(
            &self,
            _settings: &neurust_core::provider::ProviderSettings,
        ) -> Option<neurust_core::ModelRef> {
            None
        }

        fn stream<'a>(
            &'a self,
            _model: &'a neurust_core::ModelRef,
            request: &'a ChatRequest,
        ) -> futures_util::future::BoxFuture<'a, std::result::Result<ProviderStream, ProviderError>>
        {
            use neurust_core::provider::{FinishReason, StreamEvent, WireContent};
            let attempt = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async move {
                let call = |id: &str| StreamEvent::ToolCallStart {
                    index: 0,
                    id: id.into(),
                    name: "lookup".into(),
                    metadata: None,
                };
                let finish = |reason| StreamEvent::StepFinish { usage: None, finish: Some(reason) };
                let mut calls = Vec::new();
                let mut results = Vec::new();
                for part in request.messages.iter().flat_map(|msg| &msg.content) {
                    match part {
                        WireContent::ToolUse { id, .. } => calls.push(id.as_str()),
                        WireContent::ToolResult { tool_use_id, content, is_error } => {
                            assert!(!*is_error && content.contains("lookup-ran-once"));
                            results.push(tool_use_id.as_str());
                        }
                        WireContent::Text(text) => assert!(!text.contains("abandoned-text")),
                        _ => {}
                    }
                }
                let events = match attempt {
                    0 => vec![
                        Ok(StreamEvent::TextDelta("abandoned-text".into())),
                        Ok(StreamEvent::ReasoningDelta("abandoned-reasoning".into())),
                        Ok(call("old-id")),
                        Err(ProviderError::with_status("fixture", 500, "temporary", None)),
                    ],
                    1 => {
                        assert!(calls.is_empty() && results.is_empty());
                        vec![
                            Ok(call("new-id")),
                            Ok(StreamEvent::ToolCallDelta { index: 0, json: "{}".into() }),
                            Ok(StreamEvent::ToolCallEnd { index: 0 }),
                            Ok(finish(FinishReason::ToolCalls)),
                        ]
                    }
                    2 => {
                        assert_eq!(calls, ["new-id"]);
                        assert_eq!(results, ["new-id"]);
                        vec![
                            Ok(StreamEvent::TextDelta("done".into())),
                            Ok(finish(FinishReason::Stop)),
                        ]
                    }
                    _ => return Err(ProviderError::new("fixture", "extra request")),
                };
                Ok(Box::pin(futures_util::stream::iter(events)) as ProviderStream)
            })
        }
    }

    #[tokio::test]
    async fn successful_retry_preserves_completed_tool_results_when_call_ids_change() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let provider = Arc::new(RetryHandoff(AtomicUsize::new(0)));
        let executions = Arc::new(AtomicUsize::new(0));
        let mut config = Config::default();
        config.retry.max_attempts = 2;
        config.retry.base_backoff_ms = 0;
        config.agent.insert(
            "assistant".into(),
            neurust_core::config::AgentConfig {
                tools: [("lookup".to_string(), true)].into_iter().collect(),
                ..Default::default()
            },
        );
        let client = AgentBuilder::new(
            provider.clone(),
            neurust_core::ModelRef::parse("openai/gpt-4.1").unwrap(),
        )
        .with_config(Arc::new(config))
        .with_permission_mode(neurust_core::permission::Mode::AutoAccept)
        .tool(Arc::new(neurust_core::tool::ToolRegistration::new(Arc::new(SideEffectTool(
            Arc::clone(&executions),
        )))))
        .build();
        assert_eq!(client.run("look up item").await.unwrap(), "done");
        assert_eq!(provider.0.load(Ordering::SeqCst), 3);
        assert_eq!(executions.load(Ordering::SeqCst), 1);
    }

    struct RetryHistoryProvider {
        calls: std::sync::atomic::AtomicUsize,
    }

    impl ProviderBackend for RetryHistoryProvider {
        fn catalog(&self) -> &Catalog {
            Catalog::bundled()
        }
        fn default_model(
            &self,
            _settings: &neurust_core::provider::ProviderSettings,
        ) -> Option<neurust_core::ModelRef> {
            None
        }
        fn stream<'a>(
            &'a self,
            _model: &'a neurust_core::ModelRef,
            request: &'a ChatRequest,
        ) -> futures_util::future::BoxFuture<'a, std::result::Result<ProviderStream, ProviderError>>
        {
            let attempt = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async move {
                if attempt == 0 {
                    Ok(Box::pin(futures_util::stream::iter([
                        Ok(neurust_core::provider::StreamEvent::TextDelta(
                            "partial-from-failed-attempt".into(),
                        )),
                        Err(ProviderError::with_status("fixture", 500, "temporary", None)),
                    ])) as ProviderStream)
                } else {
                    assert!(
                        request.messages.iter().all(|message| {
                            message.content.iter().all(|content| {
                                !matches!(content, neurust_core::provider::WireContent::Text(text)
                            if text.contains("partial-from-failed-attempt"))
                            })
                        }),
                        "retry request included its own failed assistant output"
                    );
                    Ok(Box::pin(futures_util::stream::iter([
                        Ok(neurust_core::provider::StreamEvent::TextDelta("recovered".into())),
                        Ok(neurust_core::provider::StreamEvent::StepFinish {
                            usage: None,
                            finish: Some(neurust_core::provider::FinishReason::Stop),
                        }),
                    ])) as ProviderStream)
                }
            })
        }
    }

    #[tokio::test]
    async fn retry_rebuilds_history_without_partial_output_from_its_previous_attempt() {
        let provider =
            Arc::new(RetryHistoryProvider { calls: std::sync::atomic::AtomicUsize::new(0) });
        let mut config = Config::default();
        config.retry.max_attempts = 2;
        config.retry.base_backoff_ms = 0;
        let client = AgentBuilder::new(
            provider.clone(),
            neurust_core::ModelRef::parse("openai/gpt-4.1").unwrap(),
        )
        .with_config(Arc::new(config))
        .build();
        assert_eq!(client.run("retry this").await.unwrap(), "recovered");
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn interrupt_during_retry_backoff_does_not_restore_abandoned_parts() {
        use neurust_core::bus::kind;
        use std::time::Duration;

        let provider =
            Arc::new(RetryHistoryProvider { calls: std::sync::atomic::AtomicUsize::new(0) });
        let mut config = Config::default();
        config.retry.max_attempts = 2;
        config.retry.base_backoff_ms = 500;
        let client = AgentBuilder::new(
            provider.clone(),
            neurust_core::ModelRef::parse("openai/gpt-4.1").unwrap(),
        )
        .with_config(Arc::new(config))
        .build();
        let mut events = client.runtime.bus.subscribe();
        let handle = client.start("retry this").await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            loop {
                if events.recv().await.unwrap().kind == kind::RETRY_SCHEDULED {
                    break;
                }
            }
        })
        .await
        .expect("provider retry should be scheduled");

        handle.cancel().await.unwrap();
        assert!(handle.wait().await.is_err());
        assert_eq!(provider.calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        let transcript = client
            .runtime
            .storage
            .transcript()
            .messages_with_parts(handle.session_id(), 10)
            .unwrap();
        let assistant = transcript
            .iter()
            .find(|message| message.message.role == Role::Assistant)
            .expect("interrupted step remains in the transcript");
        assert!(assistant.parts.is_empty(), "abandoned stream parts were restored");
    }

    struct OfflineProvider;

    fn client_with_storeless_bus() -> AgentClient {
        let config = Arc::new(Config::default());
        let storage = memory::storage(&Arc::new(Memory::new()));
        let bus = Bus::new(16);
        let permissions = Arc::new(Permissions::new(
            &config,
            "prj",
            "",
            Mode::DenyAll,
            bus.clone(),
            storage.permissions().clone(),
        ));
        let sessions = SessionManager::new_without_workspace(
            Arc::clone(&config),
            Arc::clone(&storage),
            bus.clone(),
            Arc::new(OfflineProvider),
            Arc::new(ToolRegistry::new(Vec::new())),
            permissions,
            Arc::new(Identity::anonymous()),
        );
        AgentClient {
            runtime: Arc::new(AgentRuntime { sessions, storage, bus }),
            model: neurust_core::ModelRef::parse("local/test").unwrap(),
            agent_id: None,
        }
    }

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

    struct DelayedTextProvider;

    impl ProviderBackend for DelayedTextProvider {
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
                Ok(Box::pin(
                    futures_util::stream::once(async {
                        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
                        Ok(neurust_core::provider::StreamEvent::TextDelta("eventually".into()))
                    })
                    .chain(futures_util::stream::iter([Ok(
                        neurust_core::provider::StreamEvent::StepFinish {
                            usage: None,
                            finish: Some(neurust_core::provider::FinishReason::Stop),
                        },
                    )])),
                ) as ProviderStream)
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
    async fn agent_client_and_handle_report_failed_execution_start_persistence() {
        let client = client_with_storeless_bus();
        let error = client
            .run("this must stop before provider execution")
            .await
            .expect_err("failed durable admission is an explicit error");
        assert!(error.to_string().contains("before execution began"));

        let handle = client.start("this also must stop before provider execution").await.unwrap();
        let wait_error = handle.wait().await.expect_err("the observer must not wait forever");
        assert!(wait_error.to_string().contains("before execution began"));
        assert!(matches!(handle.status().unwrap(), ExecutionStatus::Failed(message)
            if message.contains("before execution began")));

        let session = client.runtime.storage.transcript().session(&handle.session_id).unwrap();
        assert!(session.is_some());
        assert!(client.runtime.storage.log().execution_claims().unwrap().is_empty());
        let inbox = client.runtime.storage.inbox().items(&handle.session_id).unwrap();
        assert!(inbox.iter().all(neurust_core::log::InboxItem::is_pending));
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

    #[tokio::test]
    async fn execution_handle_returns_its_own_response_when_session_continues() {
        use neurust_core::bus::kind;
        use neurust_core::model::{Message, Part};

        let runtime = Arc::new(RuntimeBuilder::new(Arc::new(OfflineProvider)).build());
        let session = runtime.sessions.create(CreateOptions::default()).await.unwrap();
        let mut executions = Vec::new();

        for (message_id, text, at) in
            [("assistant_a", "first response", 1), ("assistant_b", "later response", 2)]
        {
            let execution_id = runtime
                .bus
                .publish_checked(
                    kind::SESSION_EXECUTION_STARTED,
                    &session.id,
                    serde_json::json!({}),
                )
                .unwrap();
            let message = Message {
                id: message_id.to_owned(),
                session_id: session.id.clone(),
                role: Role::Assistant,
                created_at: at,
                completed_at: Some(at),
                agent_id: None,
                model_ref: None,
                finish: Some("stop".to_owned()),
                error: None,
                tokens: Default::default(),
                cost: 0.0,
            };
            runtime.bus.publish(
                kind::MESSAGE_UPDATED,
                Some(&session.id),
                serde_json::json!({"info": message}),
            );
            let part = Part {
                id: format!("part_{message_id}"),
                message_id: message_id.to_owned(),
                session_id: session.id.clone(),
                ordinal: 0,
                kind: PartKind::Text,
                text: Some(text.to_owned()),
                tool_call_id: None,
                tool_name: None,
                tool_input: None,
                tool_output: None,
                tool_error: None,
                tool_status: None,
                tool_metadata: None,
                created_at: at,
                completed_at: Some(at),
            };
            runtime.bus.publish(kind::MESSAGE_PART_UPDATED, Some(&session.id), part);
            runtime
                .bus
                .publish_checked(
                    kind::SESSION_EXECUTION_SUCCEEDED,
                    &session.id,
                    serde_json::json!({"execution_id": execution_id, "outcome": "succeeded"}),
                )
                .unwrap();
            executions.push(execution_id);
        }

        let handle = ExecutionHandle {
            runtime,
            session_id: session.id,
            submission_id: "completed_submission".to_owned(),
            admission_failure_sequence: 0,
        };
        assert_eq!(handle.response_text(executions[0]).unwrap(), "first response");
        assert_eq!(handle.response_text(executions[1]).unwrap(), "later response");
    }

    #[tokio::test]
    async fn wait_deadline_does_not_cancel_the_durable_execution() {
        let agent = AgentBuilder::from_runtime(
            RuntimeBuilder::new(Arc::new(DelayedTextProvider)),
            neurust_core::ModelRef::parse("local/test").unwrap(),
        )
        .build();
        let execution = agent.start("continue after I stop waiting").await.unwrap();

        assert!(execution.wait_for(std::time::Duration::from_millis(1)).await.unwrap().is_none());
        assert_eq!(execution.wait().await.unwrap(), "eventually");
        assert_eq!(execution.status().unwrap(), ExecutionStatus::Succeeded);
    }

    #[tokio::test]
    async fn completion_replay_drains_more_than_one_page_without_a_live_broadcast() {
        let runtime = RuntimeBuilder::new(Arc::new(OfflineProvider)).build();
        let session = runtime.sessions.create(CreateOptions::default()).await.unwrap();
        let cursor = runtime.sessions.execution_wait_cursor(&session.id).unwrap();
        let execution_id = runtime
            .bus
            .publish_checked(
                neurust_core::bus::kind::SESSION_EXECUTION_STARTED,
                &session.id,
                serde_json::json!({}),
            )
            .unwrap();
        for _ in 0..4100 {
            runtime.storage.log().append(&session.id, "fixture.noop", "{}").unwrap();
        }
        runtime
            .storage
            .log()
            .append(
                &session.id,
                neurust_core::bus::kind::SESSION_EXECUTION_SUCCEEDED,
                &serde_json::json!({"execution_id": execution_id}).to_string(),
            )
            .unwrap();

        let outcome = runtime
            .sessions
            .wait_for_execution(&session.id, cursor, Some(std::time::Duration::from_secs(1)))
            .await
            .unwrap();
        assert_eq!(outcome, Some(neurust_core::session::ExecutionOutcome::Succeeded));
    }

    #[tokio::test]
    async fn durable_unknown_outcome_is_not_reported_as_failure_or_success() {
        let runtime = Arc::new(RuntimeBuilder::new(Arc::new(OfflineProvider)).build());
        let session = runtime.sessions.create(CreateOptions::default()).await.unwrap();
        let admission_failure_sequence = runtime.bus.persistence_failure_sequence();
        let submission_id = "unknown-outcome-submission".to_owned();
        runtime
            .storage
            .inbox()
            .admit(
                &submission_id,
                &session.id,
                "prompt",
                "{\"text\":\"test\"}",
                None,
                neurust_core::log::Delivery::Steer,
                1,
            )
            .unwrap();
        let execution_id = runtime
            .bus
            .publish_checked(
                neurust_core::bus::kind::SESSION_EXECUTION_STARTED,
                &session.id,
                serde_json::json!({}),
            )
            .unwrap();
        runtime
            .storage
            .inbox()
            .deliver_for_execution(&submission_id, &session.id, execution_id, 2)
            .unwrap();
        runtime.bus.publish(
            neurust_core::bus::kind::SESSION_INBOX_DELIVERED,
            Some(&session.id),
            serde_json::json!({"inbox_id": submission_id, "execution_id": execution_id}),
        );
        runtime
            .storage
            .log()
            .append(
                &session.id,
                neurust_core::bus::kind::SESSION_EXECUTION_FAILED,
                &serde_json::json!({
                    "execution_id": execution_id,
                    "outcome": "unknown",
                    "error": "actor exited after a possible side effect",
                })
                .to_string(),
            )
            .unwrap();

        let outcome = runtime
            .sessions
            .wait_for_submission(
                &session.id,
                &submission_id,
                admission_failure_sequence,
                Some(std::time::Duration::from_secs(1)),
            )
            .await
            .unwrap();
        assert_eq!(
            outcome,
            Some(neurust_core::session::ExecutionOutcome::OutcomeUnknown(
                "actor exited after a possible side effect".into()
            ))
        );
        let handle = ExecutionHandle {
            runtime,
            session_id: session.id,
            submission_id,
            admission_failure_sequence,
        };
        assert_eq!(
            handle.status().unwrap(),
            ExecutionStatus::OutcomeUnknown("actor exited after a possible side effect".into())
        );
    }

    #[cfg(feature = "workspace")]
    #[test]
    fn filesystem_workspace_discovery_is_an_explicit_composition() {
        let workspace = tempfile::tempdir().unwrap();
        std::fs::write(workspace.path().join("AGENTS.md"), "project rules").unwrap();
        std::fs::write(workspace.path().join("EXTRA.md"), "configured rules").unwrap();
        let config =
            Arc::new(Config { instructions: vec!["EXTRA.md".to_owned()], ..Config::default() });
        let runtime = RuntimeBuilder::new(Arc::new(OfflineProvider))
            .with_config(config)
            .with_workspace(workspace.path().to_path_buf(), workspace.path().to_path_buf())
            .with_filesystem_workspace()
            .build();

        let instructions = runtime.sessions.services_snapshot().project_instructions();
        assert_eq!(instructions.len(), 1);
        assert_eq!(instructions[0].content, "project rules");
        let configured = runtime.sessions.services_snapshot().configured_instructions();
        assert_eq!(configured.len(), 1);
        assert_eq!(configured[0].content, "configured rules");
    }
}
