//! One turn: admit a prompt, then step until the model stops calling tools.

use super::stream::StreamCollector;
use super::{
    ExecutionOutcome, PromptInput, PromptResponseStyle, SessionActor, SessionRuntime, TurnResult,
    history, prompt_policy, prompt_response_style, prompt_sandbox_modes, session_permissions,
};
use crate::agent::Agent;
use crate::bus::kind;
use crate::catalog::ModelRef;
use crate::error::{Error, Result};
use crate::instructions;
use crate::permission::SessionPermissions;
use crate::prompt::{self, Environment};
use crate::provider::{
    ChatRequest, FinishReason, ReasoningOptions, StreamEvent, SystemBlock, ToolChoice, Usage,
};

use crate::log::InboxItem;
use crate::model::{Message, Part, PartKind, Role as StoreRole, Session, TokenUsage, ToolStatus};
use crate::tool::{ApprovedExternalPath, ToolContext, ToolExecutionCapabilities};
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// What the runner should do after a step.
pub enum Outcome {
    /// The model called tools; run another step.
    Continue,
    /// The model finished the turn.
    Done,
    /// The user interrupted the turn.
    Interrupted,
}
/// Tool result budget inside a request, in characters.
const TOOL_HISTORY_LIMIT: usize = 30_000;

impl SessionRuntime {
    /// Drives one turn: deliver what is waiting, step, repeat until the model
    /// stops asking for tools.
    ///
    /// `token` is the shared interrupt flag, cleared here rather than in the
    /// caller so a flag raised between turns cannot leak into the next one.
    ///
    /// ## Delivery order
    ///
    /// Before the first step, anything waiting is fair game. After that only a
    /// steer may cut in, at the step boundary; a queued item is delivered when
    /// the model says it is finished, one per step, so a backlog drains a turn at
    /// a time.
    pub async fn run_prompt(actor: &mut SessionActor<'_>, token: Arc<AtomicBool>) -> TurnResult {
        Self::run_prompt_with_claim(actor, token, None).await
    }

    /// Runs a turn whose execution claim was durably recorded before scheduling.
    ///
    /// Used by detached delegation so the child is recoverable even if the
    /// process exits before its background future is first polled.
    pub async fn run_claimed_prompt(
        actor: &mut SessionActor<'_>,
        token: Arc<AtomicBool>,
        execution_id: i64,
    ) -> TurnResult {
        Self::run_prompt_with_claim(actor, token, Some(execution_id)).await
    }

    async fn run_prompt_with_claim(
        actor: &mut SessionActor<'_>,
        token: Arc<AtomicBool>,
        claimed_execution: Option<i64>,
    ) -> TurnResult {
        {
            let _control =
                actor.execution_control.lock().unwrap_or_else(|error| error.into_inner());
            actor.running = true;
            actor.interrupted = Arc::clone(&token);
            actor.execution_id = None;
            actor.active_execution_id.store(0, Ordering::SeqCst);
            token.store(false, Ordering::SeqCst);
        }
        // The step budget belongs to this turn, not to the session's lifetime.
        actor.step = 0;
        actor.runtime.idle.set_running(true);
        actor.turn_prompt_layers = None;
        let session_id = actor.session.id.clone();
        actor.repo = if actor.runtime.workspace_enabled {
            let repo_start = if actor.runtime.cwd.starts_with(&actor.runtime.workspace_root) {
                actor.runtime.cwd.as_path()
            } else {
                actor.runtime.workspace_root.as_path()
            };
            actor
                .runtime
                .repo_state_provider
                .snapshot(repo_start, &actor.runtime.workspace_root)
                .await
        } else {
            crate::vcs::RepoState::default()
        };

        // The claim is projected from this event in the same transaction, so an
        // execution can never be recorded without one.
        let execution_id = if let Some(execution_id) = claimed_execution {
            execution_id
        } else {
            match actor.runtime.bus.publish_checked(
                kind::SESSION_EXECUTION_STARTED,
                &session_id,
                json!({}),
            ) {
                Ok(execution_id) => execution_id,
                Err(error) => {
                    tracing::error!(%error, %session_id, "could not persist execution admission");
                    actor.running = false;
                    actor.runtime.idle.set_running(false);
                    return TurnResult {
                        execution_id: None,
                        outcome: ExecutionOutcome::Failed(error.to_string()),
                        deferred_work: false,
                    };
                }
            }
        };
        {
            let _control =
                actor.execution_control.lock().unwrap_or_else(|error| error.into_inner());
            actor.execution_id = Some(execution_id);
            actor.active_execution_id.store(execution_id, Ordering::SeqCst);
        }

        let mut failure: Option<String> = None;
        let mut interrupted = false;
        let mut stepped = false;
        let mut deferred_policy_group = false;
        let mut turn_policy = None;
        let mut turn_response_style = None;
        actor.response_style = PromptResponseStyle::Text;
        loop {
            if actor.stop_requested() {
                interrupted = true;
                break;
            }

            let mut batch: Vec<InboxItem> = Vec::new();
            let mut drain_error = None;
            while let Some(item) =
                match actor.deliver_next(stepped, turn_policy, turn_response_style) {
                    Ok(Some(item)) => {
                        let response_style_ready =
                            if item.kind == "prompt" && turn_response_style.is_none() {
                                match prompt_response_style(&item) {
                                    Ok(style) => {
                                        turn_response_style = Some(style);
                                        actor.response_style = style;
                                        true
                                    }
                                    Err(err) => {
                                        batch.push(item.clone());
                                        drain_error = Some(err.to_string());
                                        false
                                    }
                                }
                            } else {
                                true
                            };
                        if !response_style_ready {
                            None
                        } else if item.kind == "prompt" && turn_policy.is_none() {
                            match prompt_policy(
                                &item,
                                actor.session.permission_mode,
                                actor.session.policy_generation,
                            ) {
                                Ok(policy) => match prompt_sandbox_modes(&item) {
                                    Ok(sandbox_modes) => {
                                        turn_policy = Some(policy);
                                        actor.session.permission_mode = policy.0;
                                        actor.session.policy_generation = policy.1;
                                        actor.sandbox_modes = sandbox_modes;
                                        Some(item)
                                    }
                                    Err(err) => {
                                        batch.push(item.clone());
                                        drain_error = Some(err.to_string());
                                        None
                                    }
                                },
                                Err(err) => {
                                    batch.push(item.clone());
                                    drain_error = Some(err.to_string());
                                    None
                                }
                            }
                        } else {
                            Some(item)
                        }
                    }
                    Ok(None) => None,
                    Err(err) => {
                        drain_error = Some(err.to_string());
                        None
                    }
                }
            {
                batch.push(item);
            }
            if let Some(err) = drain_error {
                actor.release_unapplied(&batch);
                failure = Some(err);
                break;
            }
            // Nothing was admitted and nothing has run: there is no turn to do.
            if batch.is_empty() && !stepped {
                break;
            }
            // Everything is claimed as it is drained and applied afterwards.
            // A failure before application releases the full batch above; once
            // application begins, only later items are known to be unapplied.
            for (index, item) in batch.iter().enumerate() {
                if let Err(err) = actor.apply_inbox_item(item).await {
                    // Application may have written some durable state before
                    // failing. Keep this item claimed for recovery; only later
                    // items are known not to have been applied.
                    actor.release_unapplied(&batch[index + 1..]);
                    failure = Some(err.to_string());
                    break;
                }
            }
            if failure.is_some() {
                break;
            }

            match actor.run_step().await {
                Ok(Outcome::Continue) => {
                    stepped = true;
                }
                Ok(Outcome::Interrupted) => {
                    interrupted = true;
                    break;
                }
                Ok(Outcome::Done) => {
                    // The model has finished. Anything still waiting asked to
                    // wait, so this is where it gets the turn it was promised.
                    match actor.deliver_next(false, turn_policy, turn_response_style) {
                        Ok(Some(item)) => {
                            if let Err(err) = actor.apply_inbox_item(&item).await {
                                failure = Some(err.to_string());
                                break;
                            }
                        }
                        Ok(None) => {
                            deferred_policy_group = actor.has_pending_work();
                            break;
                        }
                        Err(err) => {
                            failure = Some(err.to_string());
                            break;
                        }
                    }
                    stepped = true;
                }
                Err(err) => {
                    failure = Some(err.to_string());
                    break;
                }
            }
        }

        // A shutdown is not the same as finishing: the execution claim stays so
        // recovery can find what was in flight.
        let shutdown = actor.runtime.shutting_down.load(Ordering::SeqCst);
        actor.running = false;
        actor.interrupted.store(false, Ordering::SeqCst);
        // Re-read before writing: another thread may have renamed the session or
        // switched its agent or model, and writing the actor's stale copy back
        // would undo it. The re-read also refreshes the usage counters.
        //
        // A failed read skips the write and says so, rather than carrying a stale
        // title back over a rename.
        let refreshed = match actor.runtime.storage.transcript().session(&session_id) {
            Ok(Some(current)) => {
                actor.session = current;
                true
            }
            Ok(None) => false,
            Err(err) => {
                tracing::warn!(
                    target: "engine::session",
                    "could not re-read session {session_id}; leaving its metadata unwritten this turn: {err}"
                );
                false
            }
        };
        if refreshed {
            actor.session.updated_at = crate::time::now_ms_i64();
        }
        if refreshed
            && let Err(err) = actor.runtime.storage.transcript().update_session(&actor.session)
        {
            tracing::warn!(
                target: "engine::session",
                "could not update session {session_id}: {err}"
            );
        }

        let event = if interrupted {
            kind::SESSION_EXECUTION_INTERRUPTED
        } else if failure.is_some() {
            kind::SESSION_EXECUTION_FAILED
        } else {
            kind::SESSION_EXECUTION_SUCCEEDED
        };
        let outcome = if interrupted {
            "interrupted"
        } else if failure.is_some() {
            "failed"
        } else {
            "succeeded"
        };
        let terminal_error = actor
            .runtime
            .bus
            .publish_checked(
                event,
                &session_id,
                json!({
                    "execution_id": execution_id,
                    "outcome": outcome,
                    "error": failure,
                    "cause": if shutdown { "shutdown" } else { "user" },
                    "steps": actor.step,
                }),
            )
            .err();
        if let Some(error) = &terminal_error {
            tracing::error!(%error, %session_id, event, "could not persist terminal execution outcome");
        }
        if terminal_error.is_none() {
            let _control =
                actor.execution_control.lock().unwrap_or_else(|error| error.into_inner());
            actor.active_execution_id.store(0, Ordering::SeqCst);
        }
        actor.runtime.idle.set_running(false);
        let outcome = if let Some(error) = terminal_error {
            ExecutionOutcome::OutcomeUnknown(format!(
                "could not persist execution {execution_id} terminal outcome: {error}"
            ))
        } else if interrupted {
            ExecutionOutcome::Interrupted
        } else if let Some(error) = failure {
            ExecutionOutcome::Failed(error)
        } else {
            ExecutionOutcome::Succeeded
        };
        TurnResult {
            execution_id: Some(execution_id),
            outcome,
            deferred_work: deferred_policy_group,
        }
    }
}

/// Builds the prompt's message and parts without persisting either.
///
/// Persistence is the bus's job: publishing `message.updated` and
/// `message.part.updated` projects them into the read model inside the same
/// transaction that records the events. Nothing here touches the store, so the
/// log is the only place a message comes into being.
fn user_message(session: &Session, input: &PromptInput) -> (Message, Vec<Part>) {
    let now = crate::time::now_ms_i64();
    let message = Message {
        id: crate::id::message(),
        session_id: session.id.clone(),
        role: StoreRole::User,
        created_at: now,
        completed_at: Some(now),
        agent_id: None,
        model_ref: None,
        finish: None,
        error: None,
        tokens: TokenUsage::default(),
        cost: 0.0,
    };
    let mut parts = Vec::new();
    let mut ordinal = 0u32;
    if !input.text.is_empty() {
        parts.push(Part {
            id: crate::id::part(),
            message_id: message.id.clone(),
            session_id: session.id.clone(),
            ordinal,
            kind: PartKind::Text,
            text: Some(input.text.clone()),
            tool_call_id: None,
            tool_name: None,
            tool_input: None,
            tool_output: None,
            tool_error: None,
            tool_status: None,
            tool_metadata: None,
            created_at: now,
            completed_at: Some(now),
        });
        ordinal += 1;
    }
    for attachment in &input.attachments {
        let metadata = json!({"mime": attachment.mime, "name": attachment.name, "size": attachment.data.len()});
        parts.push(Part {
            id: crate::id::part(),
            message_id: message.id.clone(),
            session_id: session.id.clone(),
            ordinal,
            kind: PartKind::Tool,
            text: None,
            tool_call_id: None,
            tool_name: Some("attachment".to_string()),
            // Keep the attachment payload with the durable user message so
            // queued prompts and reopened sessions retain the exact input.
            tool_input: Some(
                json!({
                    "mime": attachment.mime,
                    "name": attachment.name,
                    "data": attachment.data,
                    "kind": attachment.kind,
                })
                .to_string(),
            ),
            tool_output: None,
            tool_error: None,
            tool_status: None,
            tool_metadata: Some(metadata),
            created_at: now,
            completed_at: Some(now),
        });
        ordinal += 1;
    }
    (message, parts)
}

impl SessionActor<'_> {
    /// Runs one host-requested tool call through the same policy gate and
    /// configured executor as a model-requested tool call.
    pub(crate) async fn preflight_tool(
        &mut self,
        name: &str,
        input: Value,
    ) -> Result<crate::model::Part> {
        let tools = self.runtime.tools.scope();
        let agent = self.current_agent_with_tools(&tools);
        let message_id = crate::id::message();
        let call_id = format!("call_{}", crate::id::ascending());
        let raw_input = serde_json::to_string(&input)?;
        let call = super::stream::ToolCall {
            id: call_id.clone(),
            name: name.to_owned(),
            input,
            raw_input,
            metadata: None,
        };
        let message = Message {
            id: message_id.clone(),
            session_id: self.session.id.clone(),
            role: StoreRole::Assistant,
            created_at: crate::time::now_ms_i64(),
            completed_at: None,
            agent_id: Some(self.agent_id.clone()),
            model_ref: Some(self.model.to_string_ref()),
            finish: Some("tool_preflight".to_string()),
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        self.runtime.bus.publish(kind::MESSAGE_UPDATED, Some(&self.session.id), &message);

        let collector = StreamCollector::new(
            message_id.clone(),
            self.session.id.clone(),
            self.runtime.bus.clone(),
        );
        let completed = collector.clone();
        let permissions = session_permissions(
            &self.runtime.permissions,
            &self.runtime.config(),
            &agent,
            &self.session.project_id,
            &self.runtime.workspace_root.to_string_lossy(),
            self.session.permission_mode,
            &self.session.id,
        );
        let execution = run_tool(
            self.runtime,
            ToolCallSite { tool: self.runtime.tools.get(name), call: call.clone(), ordinal: 0 },
            permissions,
            agent,
            collector,
            Nesting { depth: self.depth, ancestors: self.ancestors.clone() },
            ToolTurnState {
                interrupt: Arc::clone(&self.interrupted),
                policy_generation: self.session.policy_generation,
                sandbox_modes: self
                    .runtime
                    .storage
                    .session_policy()
                    .session_sandbox_modes(&self.session.id)
                    .unwrap_or_default(),
            },
        )
        .await;

        self.runtime.bus.publish(
            kind::MESSAGE_UPDATED,
            Some(&self.session.id),
            &Message { completed_at: Some(crate::time::now_ms_i64()), ..message },
        );
        execution?;
        let part = completed
            .completed_tool(&call_id)
            .ok_or_else(|| Error::tool(name, "tool preflight produced no terminal result"))?;
        match part.tool_status {
            Some(ToolStatus::Completed) => Ok(part),
            Some(ToolStatus::Error) => Err(Error::tool(
                name,
                part.tool_error.unwrap_or_else(|| "tool preflight failed".to_string()),
            )),
            _ => Err(Error::tool(name, "tool preflight did not finish")),
        }
    }

    /// Turns a delivered inbox item into work for the turn.
    ///
    /// The payload crossed a process boundary. It was serialised by an earlier
    /// process and read from the database, so a malformed one is a real error
    /// to report, not something to skip past silently.
    pub(super) async fn apply_inbox_item(&mut self, item: &InboxItem) -> Result<()> {
        let session_id = self.session.id.clone();
        if item.kind == "compaction" {
            self.compact().await?;
            return Ok(());
        }
        let input: PromptInput = serde_json::from_str(&item.payload).map_err(|err| {
            Error::msg(format!("inbox item {} has an unreadable payload: {err}", item.id))
        })?;
        if item.kind == "prompt" && self.turn_prompt_layers.is_none() {
            self.turn_prompt_layers =
                Some(Arc::new(input.prompt_layers.clone().unwrap_or_else(|| {
                    self.runtime.prompt_layers_for(&self.session.id).as_ref().clone()
                })));
        }
        self.response_style = input.response_style;
        if let Some(agent) = input.agent.clone() {
            self.switch_agent(&agent).await;
        }
        let (message, parts) = user_message(&self.session, &input);
        self.runtime.bus.publish(
            kind::MESSAGE_UPDATED,
            Some(&session_id),
            json!({"info": message}),
        );
        for part in &parts {
            self.runtime.bus.publish(kind::MESSAGE_PART_UPDATED, Some(&session_id), part);
        }
        Ok(())
    }

    /// The transcript a step should work from: the stored page, narrowed to the
    /// last compaction marker.
    ///
    /// One function, because reading the page directly happened in two places
    /// and only one of them narrowed it. The windowed copy fed the *compaction
    /// decision* while the request was built from the raw page, so the summary
    /// never replaced the history it stood for and the request was still the
    /// full 400 messages, the exact defect compaction exists to fix, with a
    /// passing unit test that called the window directly and never built a
    /// request.
    ///
    /// Owned, because callers hold it across an await.
    fn request_history(
        &self,
        session_id: &str,
        exclude_message_id: Option<&str>,
    ) -> Result<Vec<crate::model::MessageWithParts>> {
        let page = self.runtime.config().limits.resolved().history_page_size;
        let stored = self.runtime.storage.transcript().messages_with_parts(session_id, page)?;
        Ok(super::compact::window(&stored)
            .iter()
            .filter(|entry| Some(entry.message.id.as_str()) != exclude_message_id)
            .cloned()
            .collect())
    }

    /// One logical model call plus the tools it requested.
    ///
    /// # Errors
    ///
    /// Returns the provider's error if the model call failed, and
    /// [`crate::error::Error::Tool`] if a tool the model asked for failed.
    pub async fn run_step(&mut self) -> Result<Outcome> {
        self.step += 1;
        let step = self.step;
        let session_id = self.session.id.clone();
        let tools = self.runtime.tools.scope();
        let agent = self.current_agent_with_tools(&tools);

        let limit = agent.steps.unwrap_or(self.runtime.config().limits.resolved().max_steps);
        if step > limit {
            return Err(Error::msg(format!(
                "reached the agent step limit ({limit}); ask the user how to proceed"
            )));
        }

        let history = self.request_history(&session_id, None)?;
        let context_limit = self
            .runtime
            .providers()
            .catalog()
            .context_limit(&self.model.provider, &self.model.model)
            .unwrap_or(128_000);

        if super::compact::should_compact_with(
            &self.runtime.config().limits,
            &history,
            context_limit,
        ) {
            return self.compact().await;
        }

        let permissions = session_permissions(
            &self.runtime.permissions,
            &self.runtime.config(),
            &agent,
            &self.session.project_id,
            &self.runtime.workspace_root.to_string_lossy(),
            self.session.permission_mode,
            &self.session.id,
        );

        let force_no_tools = step >= limit;

        let assistant_id = crate::id::message();
        let now = crate::time::now_ms_i64();
        let assistant = Message {
            id: assistant_id.clone(),
            session_id: session_id.clone(),
            role: crate::model::Role::Assistant,
            created_at: now,
            completed_at: None,
            agent_id: Some(self.agent_id.clone()),
            model_ref: Some(self.model.to_string_ref()),
            finish: None,
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        // One logical step, however many physical attempts it takes. The
        // message is published once and the attempts fold into its parts.
        self.runtime.bus.publish(
            kind::STEP_STARTED,
            Some(&session_id),
            json!({
                "assistantMessageID": assistant_id,
                "agent": self.agent_id,
                "model": self.model.to_string_ref(),
                "step": step,
                "maxAttempts": self.runtime.config().retry.resolved().max_attempts,
            }),
        );
        self.runtime.bus.publish(
            kind::MESSAGE_UPDATED,
            Some(&session_id),
            json!({"info": assistant}),
        );

        let started = Instant::now();
        let mut collector = StreamCollector::new(
            assistant_id.clone(),
            session_id.clone(),
            self.runtime.bus.clone(),
        );
        let mut usage = Usage::default();
        let mut finish = None;
        let mut stream_error = None;
        let mut request_for_validation = None;
        // Tracked separately from `stream_error`: being stopped is not a failure.
        // Writing it into `stream_error` would publish `step.failed` and end the
        // turn as `SESSION_EXECUTION_FAILED`, telling a user who pressed Esc that
        // the turn broke.
        let mut stream_interrupted = false;

        let max_attempts = self.runtime.config().retry.resolved().max_attempts;
        for attempt in 0..max_attempts {
            if self.stop_requested() {
                stream_interrupted = true;
                break;
            }
            // Each physical attempt starts from a clean slate and a freshly read
            // history. Re-reading matters because a steer may have been delivered
            // during a backoff wait, and the model must see it on this attempt
            // rather than one that already failed.
            // Re-read through the same window the step decision used. A retry that
            // rebuilt the request from the raw page would put back exactly the
            // history the summary replaced, undoing compaction on any transient
            // provider error.
            let attempt_history = self.request_history(&session_id, Some(&assistant_id))?;
            let request = self
                .build_request(&agent, &attempt_history, force_no_tools, &permissions, &tools)
                .await?;

            match self.stream_step(&request, &mut collector).await {
                Ok((streamed, streamed_finish)) => {
                    usage = streamed;
                    finish = streamed_finish;
                    request_for_validation = Some(request);
                    break;
                }
                Err(err) => {
                    let last = attempt + 1 == max_attempts;
                    if !crate::retry::is_retryable(&err) || last {
                        // A terminal failure is reported as it arrived. A 401
                        // that has already been retried three times looks like
                        // a network problem and sends the user hunting for one.
                        stream_error = Some(if crate::retry::is_retryable(&err) {
                            format!("{err} (after {max_attempts} attempts)")
                        } else {
                            err.to_string()
                        });
                        break;
                    }
                    let delay = crate::retry::retry_delay_with(
                        self.runtime.config().retry.resolved(),
                        &err,
                        attempt,
                    );
                    // Do not start a replacement attempt unless replay will
                    // also discard the failed attempt's projected parts.
                    let boundary = self.runtime.bus.publish_checked(
                        kind::RETRY_SCHEDULED,
                        &session_id,
                        json!({
                            "assistantMessageID": assistant_id,
                            "step": step,
                            "attempt": attempt + 1,
                            "of": max_attempts,
                            "delayMs": delay.as_millis(),
                            "status": err.status(),
                            "error": err.to_string(),
                        }),
                    );
                    if let Err(error) = boundary {
                        stream_error = Some(format!("could not record retry boundary: {error}"));
                        break;
                    }
                    // An interrupt during backoff must not flush abandoned parts.
                    collector.reset_attempt();
                    tokio::time::sleep(delay).await;
                }
            }
        }

        if stream_interrupted || self.stop_requested() {
            // The same shape as an interrupt caught anywhere else in the step:
            // flush what streamed, publish no failure, and let the turn end as an
            // interruption.
            collector.flush();
            return Ok(Outcome::Interrupted);
        }

        if let Some(error) = stream_error {
            // `step.failed` projects the message's terminal error state.
            collector.abandon_pending_tools(&error);
            self.runtime.bus.publish(
                kind::STEP_FAILED,
                Some(&session_id),
                json!({"assistantMessageID": assistant_id, "error": error, "sessionID": session_id}),
            );
            return Err(Error::msg(error));
        }

        let terminal_finish = finish.ok_or_else(|| {
            let error = "provider stream ended without a terminal finish reason";
            self.runtime.bus.publish(
                kind::STEP_FAILED,
                Some(&session_id),
                json!({"assistantMessageID": assistant_id, "error": error, "sessionID": session_id}),
            );
            Error::msg(error)
        })?;

        // A tool call is executable only when the provider completed the
        // response as a tool handoff. Never run partial calls from a failed,
        // filtered, or truncated response.
        match terminal_finish {
            FinishReason::Stop | FinishReason::ToolCalls => {}
            FinishReason::Length => {
                let error = "provider response was truncated at its output limit";
                self.runtime.bus.publish(
                    kind::STEP_FAILED,
                    Some(&session_id),
                    json!({"assistantMessageID": assistant_id, "error": error, "sessionID": session_id}),
                );
                return Err(Error::msg(error));
            }
            FinishReason::ContentFilter => {
                let error = "provider filtered the response";
                self.runtime.bus.publish(
                    kind::STEP_FAILED,
                    Some(&session_id),
                    json!({"assistantMessageID": assistant_id, "error": error, "sessionID": session_id}),
                );
                return Err(Error::msg(error));
            }
            FinishReason::Error => {
                let error = "provider reported a failed response";
                self.runtime.bus.publish(
                    kind::STEP_FAILED,
                    Some(&session_id),
                    json!({"assistantMessageID": assistant_id, "error": error, "sessionID": session_id}),
                );
                return Err(Error::msg(error));
            }
            FinishReason::Other => {
                let error = "provider returned an unsupported terminal finish reason";
                self.runtime.bus.publish(
                    kind::STEP_FAILED,
                    Some(&session_id),
                    json!({"assistantMessageID": assistant_id, "error": error, "sessionID": session_id}),
                );
                return Err(Error::msg(error));
            }
        }

        collector.flush();
        let tool_calls = match collector.checked_tool_calls() {
            Ok(calls) => calls,
            Err(error) => {
                collector.abandon_pending_tools("provider tool handoff was rejected");
                self.runtime.bus.publish(
                    kind::STEP_FAILED,
                    Some(&session_id),
                    json!({"assistantMessageID": assistant_id, "error": error.to_string(), "sessionID": session_id}),
                );
                return Err(error);
            }
        };
        let request_for_validation = request_for_validation
            .as_ref()
            .ok_or_else(|| Error::msg("provider stream completed without a request snapshot"))?;
        if terminal_finish == FinishReason::ToolCalls && tool_calls.is_empty() {
            collector
                .abandon_pending_tools("provider tool-call finish contained no completed calls");
            return Err(Error::provider("stream", "tool-call finish contained no completed calls"));
        }
        if terminal_finish == FinishReason::Stop && !tool_calls.is_empty() {
            collector.abandon_pending_tools("stop finish contained tool calls");
            return Err(Error::provider("stream", "stop finish contained tool calls"));
        }
        if let Err(error) = validate_tool_admission(request_for_validation, &tool_calls, &tools) {
            collector.abandon_pending_tools("provider tool handoff was not admitted");
            self.runtime.bus.publish(
                kind::STEP_FAILED,
                Some(&session_id),
                json!({"assistantMessageID": assistant_id, "error": error.to_string(), "sessionID": session_id}),
            );
            return Err(error);
        }
        let interrupted = self.stop_requested();
        if !interrupted && terminal_finish == FinishReason::ToolCalls && !tool_calls.is_empty() {
            self.execute_tools(
                &tool_calls,
                &permissions,
                &agent,
                &collector,
                &tools,
                self.session.policy_generation,
            )
            .await;
        }

        let tokens = TokenUsage {
            input: usage.input,
            output: usage.output,
            reasoning: usage.reasoning,
            cache_read: usage.cache_read,
            cache_write: usage.cache_write,
        };
        let step_finish = if interrupted {
            "interrupted".to_string()
        } else {
            terminal_finish.as_str().to_string()
        };
        let step_cost = cost_of_with_usage(
            self.runtime.providers().catalog(),
            &self.model,
            tokens,
            usage.input_includes_cache,
        );

        // The in-memory session is kept in step for display and the next turn;
        // the durable totals are rolled up by the projector.
        self.session.tokens.add(tokens);
        self.session.cost += step_cost;
        self.session.updated_at = crate::time::now_ms_i64();

        let elapsed = started.elapsed().as_millis() as u64;
        self.runtime.bus.publish(
            kind::STEP_ENDED,
            Some(&session_id),
            json!({
                "assistantMessageID": assistant_id,
                "sessionID": session_id,
                "finish": step_finish,
                "tokens": {
                    "input": tokens.input,
                    "output": tokens.output,
                    "reasoning": tokens.reasoning,
                    "cacheRead": tokens.cache_read,
                    "cacheWrite": tokens.cache_write,
                },
                "cost": step_cost,
                "durationMs": elapsed,
            }),
        );

        if interrupted {
            return Ok(Outcome::Interrupted);
        }
        if terminal_finish == FinishReason::ToolCalls && !tool_calls.is_empty() {
            return Ok(Outcome::Continue);
        }
        Ok(Outcome::Done)
    }

    /// Builds the provider request for one step.
    async fn build_request(
        &self,
        agent: &Agent,
        history: &[crate::model::MessageWithParts],
        force_no_tools: bool,
        permissions: &SessionPermissions,
        tools: &crate::registry::ToolSet,
    ) -> Result<ChatRequest> {
        // Configured extras first, then what the tree says. Paths beneath the
        // workspace or client-supplied asset roots are ordinary instruction
        // inputs. An absolute path outside those roots needs exact-file session
        // approval before its contents can enter the model request.
        let mut instructions = self.runtime.configured_instructions();
        // Scheduled runs install their separately granted live instruction
        // files as session overrides. They must not inherit arbitrary external
        // paths from the interactive config snapshot.
        if permissions.tool_access_policy().is_none() {
            for path in self.runtime.external_instruction_paths() {
                match permissions
                    .approve_external_instruction(
                        &path,
                        &self.session.id,
                        self.runtime.storage.instructions().as_ref(),
                    )
                    .await
                {
                    Ok(()) => {
                        if let Some(instruction) = self.runtime.read_external_instruction(&path)
                            && !instructions::append_bounded(&mut instructions, instruction)
                        {
                            break;
                        }
                    }
                    Err(crate::error::Error::PermissionDenied { .. }) => {}
                    Err(error) => {
                        tracing::warn!(
                            "external instruction {} was skipped: {error}",
                            path.display()
                        );
                    }
                }
            }
        }
        if self.runtime.workspace_enabled {
            instructions.extend(self.runtime.project_instructions());
        }
        instructions.extend(self.runtime.session_instruction_overrides(&self.session.id));
        instructions = self.runtime.expand_instruction_imports(instructions);
        let instructions = instructions::limit_set(instructions);
        // Phase 1: durable instruction delta
        match instructions::persist_delta(
            &self.session.id,
            &instructions,
            self.runtime.storage.instructions().as_ref(),
        ) {
            Ok(changed) => {
                if changed {
                    self.runtime.bus.publish(
                        crate::bus::kind::SESSION_INSTRUCTIONS_UPDATED,
                        Some(&self.session.id),
                        json!({"delta": true, "session_id": self.session.id}),
                    );
                }
            }
            Err(err) => {
                tracing::warn!("instruction delta persistence failed: {err}");
            }
        }
        let mut request = ChatRequest {
            model: self.model.model.clone(),
            system: Vec::new(),
            messages: history::wire_messages(history, TOOL_HISTORY_LIMIT),
            tools: if force_no_tools { Vec::new() } else { tools.definitions(agent) },
            tool_choice: if force_no_tools { ToolChoice::None } else { ToolChoice::Auto },
            max_tokens: self.max_output_tokens(),
            temperature: agent.temperature.map(|value| value as f32),
            top_p: agent.top_p.map(|value| value as f32),
            reasoning: None,
            stream: true,
            metadata: Default::default(),
            extra_body: Map::new(),
            session_id: Some(self.session.id.clone()),
        };
        if let Some(variant) = &self.model.variant {
            request.reasoning = Some(ReasoningOptions::Effort(variant.clone()));
        } else if let Some(effort) = &agent.reasoning_effort {
            request.reasoning = Some(ReasoningOptions::Effort(effort.clone()));
        }

        let config = self.runtime.config();
        let environment = Environment {
            cwd: &self.runtime.cwd,
            workspace_root: &self.runtime.workspace_root,
            platform: std::env::consts::OS,
            date: crate::time::utc_date(crate::time::now_ms()),
            username: config.username.as_deref(),
            git: Some(&self.repo),
            instructions: &instructions,
            agents: &crate::agent::load(&config),
        };
        let guidance = tools.guidance(agent);
        let skills = self.runtime.skills();
        let host_prompt_instructions = match self.response_style.system_instruction() {
            Some(instruction) if !self.runtime.host_prompt_instructions.is_empty() => {
                format!("{}\n\n{instruction}", self.runtime.host_prompt_instructions)
            }
            Some(instruction) => instruction.to_owned(),
            None => self.runtime.host_prompt_instructions.to_string(),
        };
        let prompt_layers = self
            .turn_prompt_layers
            .clone()
            .unwrap_or_else(|| self.runtime.prompt_layers_for(&self.session.id));
        let sections = prompt::system_with_prompt_layers(
            agent,
            &guidance,
            &environment,
            &skills,
            &self.runtime.identity,
            &host_prompt_instructions,
            &prompt_layers,
        );
        // Two blocks: the stable half ends at a cache breakpoint, and the date,
        // cwd and git summary follow uncached, or the branch name alone would
        // invalidate the prefix.
        //
        // A budget of zero marks nothing, the escape hatch for a provider that
        // rejects `cache_control`.
        let budget = self.runtime.config().limits.resolved().cache_breakpoints;
        request.system = vec![SystemBlock { text: sections.stable, cache: budget > 0 }];
        if !sections.volatile.is_empty() {
            request.system.push(SystemBlock { text: sections.volatile, cache: false });
        }
        // The conversation markers share whatever the system block left over.
        history::apply_cache_breakpoints(
            &mut request.messages,
            budget.saturating_sub(u32::from(request.system.iter().any(|block| block.cache))),
            history::estimate_tokens(history),
        );

        Ok(request)
    }

    fn max_output_tokens(&self) -> u32 {
        // Two hardcoded numbers, neither of which a user could change: a 16k
        // fallback when the catalog says nothing, and a 32k ceiling over what it
        // does say. A reasoning model with a 64k output limit was silently held
        // to half of it.
        let limits = self.runtime.config().limits.resolved();
        self.runtime
            .providers()
            .catalog()
            .model(&self.model.provider, &self.model.model)
            .and_then(|model| model.limit)
            .and_then(|limit| limit.out)
            .unwrap_or(limits.default_max_output_tokens as u64)
            .min(limits.max_output_tokens as u64) as u32
    }

    fn current_agent_with_tools(&self, tools: &crate::registry::ToolSet) -> Agent {
        let agents = crate::agent::load(&self.runtime.config());
        let mut agent = crate::agent::get(&agents, &self.agent_id)
            .cloned()
            .or_else(|| agents.first().cloned())
            .unwrap_or_else(Agent::fallback);
        // This actor's own switches win over the agent's: the subagent depth
        // bound lives here, and it has to beat a subagent profile that leaves
        // every tool enabled.
        apply_capability_restrictions(&mut agent, tools, &self.capability_restrictions);
        agent
    }

    /// Streams one provider step, feeding the collector.
    async fn stream_step(
        &self,
        request: &ChatRequest,
        collector: &mut StreamCollector,
    ) -> Result<(Usage, Option<FinishReason>)> {
        let mut stream = self.runtime.providers().stream(&self.model, request).await?;
        let mut usage = Usage::default();
        let mut finish = None;
        let mut saw_finish = false;
        while let Some(event) = futures_util::StreamExt::next(&mut stream).await {
            if self.stop_requested() {
                break;
            }
            let event = event?;
            if saw_finish {
                return Err(Error::provider(
                    "stream",
                    "provider emitted data after terminal event",
                ));
            }
            match event {
                StreamEvent::StepStart => {}
                StreamEvent::TextDelta(text) => collector.text_delta(&text),
                StreamEvent::ReasoningDelta(text) => collector.reasoning_delta(&text),
                StreamEvent::ToolCallStart { index, id, name, metadata } => {
                    collector.tool_start_with_metadata(index, id, name, metadata)
                }
                StreamEvent::ToolCallDelta { index, json } => collector.tool_delta(index, &json),
                StreamEvent::ToolCallEnd { index } => collector.tool_end(index),
                StreamEvent::StepFinish { usage: stepped, finish: stepped_finish } => {
                    if saw_finish {
                        return Err(Error::provider("stream", "duplicate terminal event"));
                    }
                    saw_finish = true;
                    if let Some(stepped) = stepped {
                        usage = stepped;
                    }
                    finish = stepped_finish;
                }
            }
        }
        if !self.stop_requested() && !saw_finish {
            return Err(Error::provider(
                "stream",
                "provider stream ended before its terminal event",
            ));
        }
        if !self.stop_requested() && finish.is_none() {
            return Err(Error::msg("provider terminal event omitted its finish reason"));
        }
        Ok((usage, finish))
    }

    /// Runs every tool call of a step concurrently, then persists the results.
    async fn execute_tools(
        &self,
        calls: &[super::stream::ToolCall],
        permissions: &SessionPermissions,
        agent: &Agent,
        collector: &StreamCollector,
        tools: &crate::registry::ToolSet,
        policy_generation: u64,
    ) {
        let mut futures = Vec::new();
        let nesting = Nesting {
            depth: self.depth,
            ancestors: crate::session::subagent::inherited_flags(self),
        };
        for (ordinal, call) in calls.iter().enumerate() {
            let permissions = permissions.clone();
            let agent = agent.clone();
            let collector = collector.clone();
            futures.push(run_tool(
                self.runtime,
                ToolCallSite {
                    tool: tools.get(&call.name),
                    call: call.clone(),
                    ordinal: ordinal as u32,
                },
                permissions,
                agent,
                collector,
                nesting.clone(),
                ToolTurnState {
                    interrupt: Arc::clone(&self.interrupted),
                    policy_generation,
                    sandbox_modes: self.sandbox_modes.clone(),
                },
            ));
        }
        for result in futures_util::future::join_all(futures).await {
            match result {
                Ok(()) => {}
                Err(err) => tracing::debug!("tool execution error: {err}"),
            }
        }
    }

    pub async fn switch_agent(&mut self, agent_id: &str) {
        let agents = crate::agent::load(&self.runtime.config());
        if crate::agent::get(&agents, agent_id).is_none() {
            return;
        }
        self.agent_id = agent_id.to_string();
        self.session.agent_id = Some(agent_id.to_string());
        self.session.updated_at = crate::time::now_ms_i64();
        self.persist_session();
        self.runtime.bus.publish(
            kind::SESSION_UPDATED,
            Some(&self.session.id),
            json!({"agent": agent_id}),
        );
    }

    /// Writes the session row, saying so when it does not land.
    ///
    /// Not `.ok()`. A switch that silently failed to persist leaves the row
    /// claiming the old agent, and the next turn reports it as the current one.
    fn persist_session(&mut self) {
        if let Err(err) = self.runtime.storage.transcript().update_session(&self.session) {
            tracing::warn!(
                target: "engine::session",
                "could not update session {}: {err}",
                self.session.id
            );
        }
    }

    pub async fn switch_model(&mut self, model: &str) {
        if let Some(reference) = ModelRef::parse(model) {
            self.model = reference.clone();
            self.session.model_ref = Some(reference.to_string_ref());
            self.session.updated_at = crate::time::now_ms_i64();
            self.persist_session();
            self.runtime.bus.publish(
                kind::SESSION_UPDATED,
                Some(&self.session.id),
                json!({"model": reference.to_string_ref()}),
            );
        }
    }
}

fn apply_capability_restrictions(
    agent: &mut crate::agent::Agent,
    tools: &crate::registry::ToolSet,
    restrictions: &std::collections::HashMap<crate::tool::ToolCapability, bool>,
) {
    for registration in tools.list() {
        for (capability, enabled) in restrictions {
            if registration.has_capability(*capability) {
                agent.tools.insert(registration.name().to_owned(), *enabled);
            }
        }
    }
}

/// Validates provider tool calls against the exact request that admitted them.
/// The live registry is only used to confirm the captured registration still
/// exists; dispatch receives the same immutable `ToolSet` snapshot.
fn validate_tool_admission(
    request: &ChatRequest,
    calls: &[super::stream::ToolCall],
    tools: &crate::registry::ToolSet,
) -> Result<()> {
    let advertised: std::collections::HashSet<&str> =
        request.tools.iter().map(|tool| tool.name.as_str()).collect();
    if calls.is_empty() {
        if request.tool_choice == ToolChoice::Required {
            return Err(Error::provider("stream", "provider returned no required tool call"));
        }
        return Ok(());
    }
    if request.tools.is_empty() || request.tool_choice == ToolChoice::None {
        return Err(Error::provider(
            "stream",
            "provider returned a tool call when the request offered no tools",
        ));
    }
    for call in calls {
        if !advertised.contains(call.name.as_str()) {
            return Err(Error::provider("stream", "provider returned an unadvertised tool"));
        }
        if tools.get(&call.name).is_none() {
            return Err(Error::provider("stream", "advertised tool registration disappeared"));
        }
        if let ToolChoice::Tool(selected) = &request.tool_choice
            && selected != &call.name
        {
            return Err(Error::provider("stream", "provider returned a different selected tool"));
        }
    }
    Ok(())
}

/// Which tool call is being run, and where in the step it sits.
///
/// The three were separate parameters, and `ordinal`, which tool of the step,
/// is not a free-standing fact: it is meaningless without the call it numbers.
#[derive(Clone)]
struct ToolCallSite {
    tool: Option<Arc<crate::tool::ToolRegistration>>,
    call: super::stream::ToolCall,
    ordinal: u32,
}

/// Where in the subagent tree a call sits.
///
/// `depth` and `ancestors` are one fact rather than two, how deep this is, and
/// the stop flags of everything above it. Passing them apart invited one being
/// dropped at a call site, and they are only ever consumed together, by
/// `SubagentHost::new`.
#[derive(Clone)]
struct Nesting {
    depth: u32,
    ancestors: Vec<Arc<AtomicBool>>,
}

/// Turn-scoped cancellation and policy generation shared by its tool calls.
#[derive(Clone)]
struct ToolTurnState {
    interrupt: Arc<AtomicBool>,
    policy_generation: u64,
    sandbox_modes: std::collections::BTreeMap<String, crate::permission::SandboxSelection>,
}

/// Build the non-secret boundary description attached to every interactive
/// permission request for a tool call. The permission engine transports this
/// value without interpreting it; the host and its UIs can therefore explain
/// the exact admission snapshot that the tool is about to use.
fn permission_boundary_metadata(
    tool_name: &str,
    capability: Option<&str>,
    selection: Option<crate::permission::SandboxSelection>,
    network_access: &crate::tool::NetworkAccess,
    session_egress_allowlist: Option<&[crate::tool::NetworkDestination]>,
    task_policy: Option<&crate::permission::ToolAccessPolicy>,
    policy_generation: u64,
) -> Value {
    let mut metadata = json!({
        "schema": crate::permission::PERMISSION_REQUEST_METADATA_SCHEMA,
        "tool": tool_name,
        "policy_generation": policy_generation,
    });
    let object = metadata.as_object_mut().expect("boundary metadata object");
    if let Some(capability) = capability {
        object.insert("capability".to_owned(), json!(capability));
        let selection = selection.unwrap_or_default();
        object.insert("sandbox_mode".to_owned(), json!(selection.mode));
        object.insert("sandbox_acknowledged".to_owned(), json!(selection.acknowledged));
        object.insert("network_scope".to_owned(), json!(selection.network_scope));
        object.insert(
            "network_scope_acknowledged".to_owned(),
            json!(selection.network_scope_acknowledged),
        );
    }
    object.insert(
        "declared_network".to_owned(),
        match network_access {
            crate::tool::NetworkAccess::None => json!({"kind": "none"}),
            crate::tool::NetworkAccess::Destinations(destinations) => {
                json!({"kind": "destinations", "destinations": destinations})
            }
            crate::tool::NetworkAccess::Unrestricted => json!({"kind": "unrestricted"}),
        },
    );
    if let Some(destinations) = session_egress_allowlist {
        object.insert("session_egress_allowlist".to_owned(), json!(destinations));
    }
    if let Some(policy) = task_policy {
        let grants: Vec<_> = policy.egress.iter().filter(|grant| grant.tool == tool_name).collect();
        object.insert("task_egress_grants".to_owned(), json!(grants));
    }
    metadata
}

async fn run_tool(
    runtime: &SessionRuntime,
    site: ToolCallSite,
    permissions: SessionPermissions,
    agent: Agent,
    collector: StreamCollector,
    nesting: Nesting,
    turn: ToolTurnState,
) -> Result<()> {
    let ToolCallSite { tool, call, ordinal } = site;
    let Nesting { depth, ancestors } = nesting;
    let ToolTurnState { interrupt, policy_generation, sandbox_modes } = turn;
    let Some(tool) = tool else {
        let error = Error::tool(call.name.clone(), format!("unknown tool `{}`", call.name));
        collector.finish_tool(
            &call,
            ordinal,
            ToolStatus::Error,
            None,
            Some(error.to_string()),
            Some(json!({"denied": false})),
        );
        return Ok(());
    };

    // The agent's tool switches are enforced here, not by hiding tools from the
    // shared registry: a model told a tool is denied stops more reliably than
    // one that never saw it.
    //
    // `plan` denies only the `edit` action, so it can still write through the
    // shell; subagents hit the same gap through capability restrictions.
    if agent.tools.get(tool.name()).copied() == Some(false) {
        let error = Error::tool(
            call.name.clone(),
            format!("`{}` is not available to this agent", tool.name()),
        );
        collector.finish_tool(
            &call,
            ordinal,
            ToolStatus::Error,
            None,
            Some(error.to_string()),
            // `denied` is false: this is the agent's configuration, not a
            // permission the user refused, and reporting it as a denial would
            // make the transcript blame the wrong thing.
            Some(json!({"denied": false, "disabledForAgent": true})),
        );
        return Ok(());
    }

    // Built before the gate, not after: resolving a path into a permission
    // resource needs the cwd and the workspace root, so a rule can be written
    // against `src/main.rs` rather than against whatever wording of it the model
    // happened to send.
    let mut context = ToolContext {
        workspace_fs: None,
        output_store: None,
        session_id: collector.session_id.clone(),
        message_id: collector.message_id.clone(),
        call_id: call.id.clone(),
        agent,
        cwd: runtime.cwd.clone(),
        workspace_root: runtime.workspace_root.clone(),
        bus: runtime.bus.clone(),
        permissions: None,
        subagent: Some(crate::session::subagent::SubagentHost::new(
            runtime.services(),
            collector.session_id.clone(),
            depth,
            ancestors,
        )),
        // A subagent can ask too, and it is the same channel: the parent front
        // end is whoever can answer for the whole tree.
        interaction: Some(runtime.interaction.clone()),
        interrupt: Some(interrupt),
        identity: Arc::clone(&runtime.identity),
    };
    if tool.can_read_spilled_attachments() {
        context.output_store = runtime.services().tool_output_store.clone();
    }

    // The unattended policy is independent of interactive permission prompts:
    // every tool, including user-facing tools that opt out of permission
    // prompts, must be present in the task allowlist.
    let resources = tool.permission_resources(&context, &call.input);
    let task_resources = tool.task_resources(&context, &call.input);
    if let Err(err) = permissions.check_tool_access(tool.name(), &task_resources) {
        collector.finish_tool(
            &call,
            ordinal,
            ToolStatus::Error,
            None,
            Some(err.to_string()),
            Some(json!({"denied": true, "toolAllowlist": true})),
        );
        return Ok(());
    }
    let command_invocation = tool.command_invocation(&context, &call.input);
    if permissions.requires_command_access(tool.name()) || command_invocation.is_some() {
        let command_check = match command_invocation.as_ref() {
            Some(invocation) => permissions.check_command_access(
                tool.name(),
                &invocation.executable,
                &invocation.args,
            ),
            None => permissions.check_command_access(tool.name(), "", &[]),
        };
        if let Err(err) = command_check {
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Error,
                None,
                Some(err.to_string()),
                Some(json!({"denied": true, "commandAllowlist": true})),
            );
            return Ok(());
        }
    }
    let network_access = tool.network_access(&context, &call.input);
    let egress_scope = tool.egress_policy_scope();
    let task_policy = permissions.tool_access_policy();
    let capability = tool.worker_spec().map(|spec| spec.sandbox_capability().to_owned());
    let sandbox_selection = capability
        .as_ref()
        .and_then(|capability| {
            task_policy
                .as_ref()
                .and_then(|policy| policy.sandbox_modes.get(capability.as_str()))
                .or_else(|| sandbox_modes.get(capability.as_str()))
        })
        .copied();
    let network_scope = sandbox_selection.and_then(|selection| selection.network_scope);
    let direct_network = matches!(
        network_scope,
        Some(
            crate::permission::NetworkScope::DirectPublic
                | crate::permission::NetworkScope::PrivateOnly
                | crate::permission::NetworkScope::Unrestricted
        )
    );
    if !direct_network
        && let Err(err) =
            permissions.check_egress_with_scope(tool.name(), egress_scope, &network_access)
    {
        collector.finish_tool(
            &call,
            ordinal,
            ToolStatus::Error,
            None,
            Some(err.to_string()),
            Some(json!({"denied": true, "egressAllowlist": true})),
        );
        return Ok(());
    }
    let session_egress_allowlist = if task_policy.is_none()
        && egress_scope == crate::tool::EgressPolicyScope::BrokerAllowlist
        && !direct_network
    {
        Some(permissions.egress_allowlist())
    } else {
        None
    };
    let permission_metadata = permission_boundary_metadata(
        tool.name(),
        capability.as_deref(),
        sandbox_selection,
        &network_access,
        session_egress_allowlist.as_deref(),
        task_policy.as_deref(),
        policy_generation,
    );
    let mut allow_hardlink_writes =
        task_policy.as_ref().is_some_and(|policy| policy.allow_hardlink_writes);
    let mut sensitive_read_paths = Vec::new();
    let mut approved_external_paths = Vec::new();

    // A general read grant must not silently include common credential files.
    // Scheduled runs need a dedicated per-tool opt-in; interactive sessions
    // receive a separate prompt for the exact path.
    {
        let workspace_root = context
            .workspace_root
            .canonicalize()
            .unwrap_or_else(|_| crate::tool::normalize(&context.workspace_root));
        let sensitive: Vec<String> = tool
            .workspace_read_paths(&context, &call.input)
            .into_iter()
            .filter_map(|path| {
                if !crate::tool::worker::is_sensitive_workspace_file(&workspace_root, &path) {
                    return None;
                }
                let normalized = crate::tool::normalize(&path);
                let admitted = normalized
                    .strip_prefix(&workspace_root)
                    .ok()
                    .filter(|path| !path.as_os_str().is_empty())
                    .map(std::path::Path::to_path_buf);
                if let Some(candidate) = admitted
                    && !sensitive_read_paths.contains(&candidate)
                {
                    sensitive_read_paths.push(candidate);
                }
                Some(crate::tool::path_resource(&context, &path.to_string_lossy()))
            })
            .collect();
        if !sensitive.is_empty() {
            if task_policy.is_some() {
                if !permissions.allows_sensitive_reads(tool.name()) {
                    collector.finish_tool(
                        &call,
                        ordinal,
                        ToolStatus::Error,
                        None,
                        Some("scheduled tool policy denies sensitive workspace reads".into()),
                        Some(json!({"denied": true, "sensitiveWorkspaceRead": true})),
                    );
                    return Ok(());
                }
            } else if let Err(err) = permissions
                .check_with_message_and_metadata(
                    crate::permission::ACTION_SENSITIVE_WORKSPACE_READ,
                    &sensitive,
                    &collector.session_id,
                    Some(
                        "This path matches common credential or private-key filenames. Allowing this read can expose its contents to the model.".into(),
                    ),
                    Some(permission_metadata.clone()),
                )
                .await
            {
                let denied = matches!(err, Error::PermissionDenied { .. });
                collector.finish_tool(
                    &call,
                    ordinal,
                    ToolStatus::Error,
                    None,
                    Some(err.to_string()),
                    Some(json!({"denied": denied, "sensitiveWorkspaceRead": true})),
                );
                return Ok(());
            }
        }
    }

    // `question` opts out: a permission prompt in front of every question is a
    // prompt people stop reading. The task allowlist above still applies.
    if tool.requires_permission() {
        if let Err(err) = permissions
            .check_with_metadata(
                tool.permission_action(),
                &resources,
                &collector.session_id,
                Some(permission_metadata.clone()),
            )
            .await
        {
            let denied = matches!(err, Error::PermissionDenied { .. });
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Error,
                None,
                Some(err.to_string()),
                Some(json!({"denied": denied})),
            );
            return Ok(());
        }

        // Escalations the tool takes under their own action, so a blanket allow
        // on the tool itself does not carry them. Checked after the tool's own
        // gate: there is no point asking about a relaxed sandbox for a call that
        // was never going to run.
        for (action, resources) in tool.escalation_checks(&context, &call.input) {
            if let Err(err) = permissions
                .check_with_metadata(
                    &action,
                    &resources,
                    &collector.session_id,
                    Some(permission_metadata.clone()),
                )
                .await
            {
                let denied = matches!(err, Error::PermissionDenied { .. });
                collector.finish_tool(
                    &call,
                    ordinal,
                    ToolStatus::Error,
                    None,
                    Some(err.to_string()),
                    Some(json!({"denied": denied, "escalation": action})),
                );
                return Ok(());
            }
        }

        // The boundary is checked here over every path a tool names, because
        // `patch` lists files in its payload. Oversized output is represented by
        // an opaque store reference and does not create a filesystem exception.
        for path in tool.boundary_paths(&context, &call.input) {
            let Some(external) = permissions.external_directory(&path) else { continue };
            let workspace_access = tool
                .worker_spec()
                .map(|spec| spec.workspace)
                .unwrap_or(crate::tool::worker::WorkspaceAccess::None);
            let access_label = match workspace_access {
                crate::tool::worker::WorkspaceAccess::ReadWrite => "read and write",
                crate::tool::worker::WorkspaceAccess::ReadOnly
                | crate::tool::worker::WorkspaceAccess::TargetWrite => "read-only",
                crate::tool::worker::WorkspaceAccess::None => "no workspace",
            };
            if let Err(err) = permissions
                .check_with_message_and_metadata(
                    crate::permission::ACTION_EXTERNAL_DIRECTORY,
                    std::slice::from_ref(&external),
                    &collector.session_id,
                    Some(format!(
                        "This tool will access the approved external root {} with {access_label} rights through its workspace link.",
                        external
                    )),
                    Some(permission_metadata.clone()),
                )
                .await
            {
                let denied = matches!(err, Error::PermissionDenied { .. });
                collector.finish_tool(
                    &call,
                    ordinal,
                    ToolStatus::Error,
                    None,
                    Some(err.to_string()),
                    Some(json!({"denied": denied, "outsideWorkspace": true})),
                );
                return Ok(());
            }
            let external_path = std::path::PathBuf::from(external);
            let workspace_root = crate::tool::normalize(&context.workspace_root);
            let tool_path = crate::tool::normalize(&path);
            let worker_path = if let Ok(relative) = tool_path.strip_prefix(&workspace_root) {
                std::path::Path::new("/workspace").join(relative)
            } else {
                tool_path
            };
            let grant = ApprovedExternalPath { host_path: external_path, tool_path: worker_path };
            if !approved_external_paths.contains(&grant) {
                approved_external_paths.push(grant);
            }
        }
    }

    // Inspect existing write targets before a worker receives a read-write
    // workspace mount. A hard link can point outside the workspace even when
    // the target path itself is inside it, so this needs its own approval.
    let hardlinked = match crate::tool::worker::hardlinked_write_approval_snapshot(
        tool.as_ref(),
        &context,
        &call.input,
        &approved_external_paths.iter().map(|grant| grant.host_path.clone()).collect::<Vec<_>>(),
    ) {
        Ok(paths) => paths,
        Err(message) => {
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Error,
                None,
                Some(message.clone()),
                Some(json!({"denied": true, "hardlinkWrite": true, "warning": message})),
            );
            return Ok(());
        }
    };
    if !hardlinked.is_empty() && !allow_hardlink_writes {
        let paths =
            hardlinked.iter().map(|target| target.path.display().to_string()).collect::<Vec<_>>();
        let warning = format!(
            "These write targets have hard links and may also change files outside the workspace: {}",
            paths.join(", ")
        );
        if task_policy.is_some() {
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Error,
                None,
                Some(warning.clone()),
                Some(json!({"denied": true, "hardlinkWrite": true, "warning": warning})),
            );
            return Ok(());
        }
        if let Err(err) = permissions
            .check_with_message_and_metadata(
                crate::permission::ACTION_HARDLINK_WRITE,
                &paths,
                &collector.session_id,
                Some(warning.clone()),
                Some(permission_metadata),
            )
            .await
        {
            let denied = matches!(err, Error::PermissionDenied { .. });
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Error,
                None,
                Some(err.to_string()),
                Some(json!({"denied": denied, "hardlinkWrite": true, "warning": warning})),
            );
            return Ok(());
        }
        allow_hardlink_writes = true;
    }

    let execution_capabilities = ToolExecutionCapabilities {
        network_access,
        task_policy,
        sandbox_modes,
        system_tool_ceiling: permissions.system_tool_ceiling(),
        session_egress_allowlist,
        policy_generation,
        allow_hardlink_writes,
        approved_hardlink_paths: hardlinked,
        sensitive_read_paths,
        approved_external_paths,
    };

    // Workspace authority is requested only after permission, task-policy,
    // external-root, and hard-link checks have admitted this exact call.
    if let Some(access) = tool.workspace_fs_access(&call.input) {
        let Some(provider) = &runtime.tool_workspace_fs_provider else {
            let message = "host did not provide a workspace filesystem grant";
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Error,
                None,
                Some(message.into()),
                Some(json!({"denied": true, "workspaceFs": true})),
            );
            return Ok(());
        };
        context.workspace_fs =
            match provider.grant(&context.session_id, tool.name(), &call.input, access) {
                Ok(Some(workspace_fs)) => Some(workspace_fs),
                Ok(None) => {
                    let message = "host refused the requested workspace filesystem grant";
                    collector.finish_tool(
                        &call,
                        ordinal,
                        ToolStatus::Error,
                        None,
                        Some(message.into()),
                        Some(json!({"denied": true, "workspaceFs": true})),
                    );
                    return Ok(());
                }
                Err(message) => {
                    collector.finish_tool(
                        &call,
                        ordinal,
                        ToolStatus::Error,
                        None,
                        Some(message),
                        Some(json!({"denied": true, "workspaceFs": true})),
                    );
                    return Ok(());
                }
            };
    }

    collector.tool_started(&call, ordinal);

    let started = Instant::now();
    let result = runtime
        .tool_executor
        .execute(Arc::clone(&tool), &context, call.input.clone(), execution_capabilities)
        .await;
    let elapsed = started.elapsed().as_millis() as u64;

    match result {
        Ok(mut output) => {
            // Bounded here rather than inside each tool, because this is the one
            // place every tool passes through. Bytes, not characters: the guard
            // used `chars().count()` and the truncation `truncate_bytes`, so a
            // body of wide characters passed the guard and then lost two thirds
            // of itself to the cut.
            let spilled = crate::spill::bounded(
                runtime.services().tool_output_store.as_deref(),
                &output.text,
                TOOL_HISTORY_LIMIT,
                &context.session_id,
                &call.id,
            );
            let (text, spilled_meta) = rendered(spilled);
            output.text = text;
            let mut metadata = object_or_default(output.metadata);
            metadata.insert("durationMs".to_string(), json!(elapsed));
            metadata.extend(spilled_meta);
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Completed,
                Some(output.text),
                None,
                Some(Value::Object(metadata)),
            );
        }
        Err(err) => {
            let denied = matches!(err, Error::PermissionDenied { .. });
            // Errors are bounded too, and this is the case that matters most. A
            // truncated error is exactly when the model cannot ask for the rest,
            // because the rest is the diagnosis.
            let (text, spilled_meta) = rendered(crate::spill::bounded(
                runtime.services().tool_output_store.as_deref(),
                &err.to_string(),
                TOOL_HISTORY_LIMIT,
                &context.session_id,
                &call.id,
            ));
            let mut metadata = object_or_default(Value::Null);
            metadata.insert("denied".to_string(), json!(denied));
            metadata.insert("durationMs".to_string(), json!(elapsed));
            metadata.extend(spilled_meta);
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Error,
                None,
                Some(text),
                Some(Value::Object(metadata)),
            );
        }
    }
    Ok(())
}

/// The text to send and the metadata to carry with it.
///
/// Both halves come out of one [`Spilled`] and neither reads the other after the
/// split, so the note in the text and the `spilledTo` in the transcript can never
/// disagree about where the output went.
fn rendered(spilled: crate::spill::Spilled) -> (String, serde_json::Map<String, Value>) {
    let mut text = spilled.text.clone();
    let remaining = spilled.render_limit.saturating_sub(text.len());
    if let Some(note) = spilled.note(remaining) {
        text.push_str(&note);
    }
    let metadata =
        spilled.metadata().and_then(|value| value.as_object().cloned()).unwrap_or_default();
    (text, metadata)
}

/// The metadata map, or an empty one.
///
/// The previous shape had an `if let Value::Object` and an `else` that *replaced*
/// a non-object with a fresh map, so a tool that set `metadata` to a string or
/// an array lost it entirely, silently, on the way into the transcript.
fn object_or_default(value: Value) -> serde_json::Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    }
}

/// USD cost of one step, from catalog pricing.
#[must_use]
pub fn cost_of(catalog: &crate::catalog::Catalog, model: &ModelRef, usage: TokenUsage) -> f64 {
    cost_of_with_usage(catalog, model, usage, false)
}

/// USD cost using the provider's original usage counters. Some providers
/// include cache reads in their gross input count; derive the uncached portion
/// for billing without changing the public token totals.
#[must_use]
pub fn cost_of_with_usage(
    catalog: &crate::catalog::Catalog,
    model: &ModelRef,
    usage: TokenUsage,
    input_includes_cache: bool,
) -> f64 {
    let Some(entry) = catalog.model(&model.provider, &model.model) else { return 0.0 };
    let Some(cost) = entry.cost else { return 0.0 };
    let million = 1_000_000.0;
    let billable_input = if input_includes_cache {
        usage.input.saturating_sub(usage.cache_read)
    } else {
        usage.input
    };
    let input = billable_input as f64 * cost.input.unwrap_or(0.0) / million;
    let output = usage.output as f64 * cost.output.unwrap_or(0.0) / million;
    let cache = usage.cache_read as f64 * cost.cache_read.unwrap_or(0.0) / million;
    let cache_write = usage.cache_write as f64 * cost.cache_write.unwrap_or(0.0) / million;
    input + output + cache + cache_write
}

#[cfg(test)]
mod permission_metadata_tests {
    use super::permission_boundary_metadata;
    use crate::permission::{NetworkScope, SandboxMode, SandboxSelection};
    use crate::tool::{NetworkAccess, NetworkDestination};

    #[test]
    fn boundary_metadata_contains_effective_sandbox_and_network_snapshot() {
        let metadata = permission_boundary_metadata(
            "shell",
            Some("shell"),
            Some(SandboxSelection {
                mode: SandboxMode::Minimal,
                acknowledged: true,
                network_scope: Some(NetworkScope::PrivateOnly),
                network_scope_acknowledged: true,
            }),
            &NetworkAccess::Destinations(vec![NetworkDestination {
                host: "service.example.test".into(),
                port: 8443,
            }]),
            None,
            None,
            9,
        );
        assert_eq!(metadata["schema"], crate::permission::PERMISSION_REQUEST_METADATA_SCHEMA);
        assert_eq!(metadata["capability"], "shell");
        assert_eq!(metadata["sandbox_mode"], "minimal");
        assert_eq!(metadata["network_scope"], "private_only");
        assert_eq!(metadata["declared_network"]["destinations"][0]["port"], 8443);
        assert_eq!(metadata["policy_generation"], 9);
    }
}

#[cfg(test)]
mod tool_capability_tests {
    use super::apply_capability_restrictions;
    use crate::tool::{
        Tool, ToolCapability, ToolContext, ToolOutput, ToolRegistration, ToolRegistry,
    };
    use futures_util::future::BoxFuture;
    use serde_json::{Value, json};
    use std::sync::Arc;

    struct CustomDelegator;

    impl Tool for CustomDelegator {
        fn name(&self) -> &'static str {
            "consult_expert"
        }
        fn description(&self) -> &'static str {
            "Delegate a task to an expert."
        }
        fn schema(&self) -> Value {
            json!({"type": "object"})
        }
        fn execute<'a>(
            &'a self,
            _ctx: &'a ToolContext,
            _input: Value,
        ) -> BoxFuture<'a, crate::Result<ToolOutput>> {
            Box::pin(async { Ok(ToolOutput::default()) })
        }
    }

    #[test]
    fn depth_restrictions_follow_declared_capability_not_tool_name() {
        let registry = ToolRegistry::new(vec![Arc::new(
            ToolRegistration::new(Arc::new(CustomDelegator))
                .with_capability(ToolCapability::Delegation),
        )]);
        let tools = registry.scope();
        let mut agent = crate::agent::Agent::fallback();
        agent.tools.insert("consult_expert".into(), true);
        apply_capability_restrictions(
            &mut agent,
            &tools,
            &[(ToolCapability::Delegation, false)].into_iter().collect(),
        );
        assert_eq!(agent.tools.get("consult_expert"), Some(&false));
    }
}
