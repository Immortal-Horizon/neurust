//! One turn: admit a prompt, then step until the model stops calling tools.

use super::stream::StreamCollector;
use super::{history, session_permissions, PromptInput, SessionActor, SessionRuntime, DEFAULT_MAX_STEPS};
use crate::agent::Agent;
use crate::bus::kind;
use crate::catalog::ModelRef;
use crate::error::{Error, Result};
use crate::instructions;
use crate::permission::SessionPermissions;
use crate::prompt::{self, Environment, GitEnvironment};
use crate::provider::{
    ChatRequest, FinishReason, ReasoningOptions, StreamEvent, SystemBlock, ToolChoice, Usage,
    WireContent,
};
use crate::tool::{Tool, ToolContext};
use picogent_store::{Message, Part, PartKind, Role as StoreRole, Session, TokenUsage, ToolStatus};
use serde_json::{json, Map, Value};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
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
/// Provider attempts per step before failing.
const MAX_ATTEMPTS: u32 = 3;

impl SessionRuntime {
    /// Persists the prompt, then drives the step loop.
    ///
    /// `token` is the shared interrupt flag. It is cleared here rather than in
    /// the caller so a flag raised between turns cannot leak into the next one.
    pub async fn run_prompt(actor: &mut SessionActor<'_>, input: PromptInput, token: Arc<AtomicBool>) {
        actor.running = true;
        actor.interrupted = Arc::clone(&token);
        token.store(false, Ordering::SeqCst);
        // Claim execution for recovery.
        if let Some(attempt) = actor.runtime.store.get_execution_claim_attempt(&actor.session.id).ok().flatten() {
            actor.runtime.store.update_execution_claim_attempt(&actor.session.id, attempt + 1).ok();
        } else {
            actor.runtime.store.insert_execution_claim(&actor.session.id, 0).ok();
        }
        // Mark durable delivery for the initial prompt (already admitted).
        if let Some(ref id) = input.id {
            actor.runtime.store.deliver_inbox(id, &actor.session.id, picogent_store::store::now_ms()).ok();
            actor.runtime.bus.publish(kind::SESSION_INBOX_DELIVERED, Some(&actor.session.id), json!({"inbox_id": id}));
        } else {
            if let Ok(items) = actor.runtime.store.pending_inbox(&actor.session.id) {
                if let Some((first_id, _, _)) = items.first() {
                    actor.runtime.store.deliver_inbox(first_id, &actor.session.id, picogent_store::store::now_ms()).ok();
                    actor.runtime.bus.publish(kind::SESSION_INBOX_DELIVERED, Some(&actor.session.id), json!({"inbox_id": first_id}));
                }
            }
        }
        let session_id = actor.session.id.clone();
        // The bus appends this to the durable log before broadcasting it.
        actor
            .runtime
            .bus
            .publish(kind::SESSION_EXECUTION_STARTED, Some(&session_id), json!({}));

        if let Some(agent) = input.agent.clone() {
            actor.switch_agent(&agent).await;
        }

        let (user, user_parts) = user_message(&actor.session, &input);
        actor.runtime.bus.publish(
            kind::MESSAGE_UPDATED,
            Some(&session_id),
            json!({"info": user}),
        );
        for part in &user_parts {
            actor
                .runtime
                .bus
                .publish(kind::MESSAGE_PART_UPDATED, Some(&session_id), part);
        }

        let mut failure: Option<String> = None;
        loop {
            if actor.interrupted.load(Ordering::SeqCst) {
                break;
            }
            if let Some(queued) = actor.queue.pop_front() {
                // Mark durable inbox delivered for this queued prompt.
                if let Some(ref id) = queued.id {
                    actor.runtime.store.deliver_inbox(id, &actor.session.id, picogent_store::store::now_ms()).ok();
                    actor.runtime.bus.publish(kind::SESSION_INBOX_DELIVERED, Some(&actor.session.id), json!({"inbox_id": id}));
                } else {
                    if let Ok(items) = actor.runtime.store.pending_inbox(&actor.session.id) {
                        if let Some((first_id, _, _)) = items.first() {
                            actor.runtime.store.deliver_inbox(first_id, &actor.session.id, picogent_store::store::now_ms()).ok();
                            actor.runtime.bus.publish(kind::SESSION_INBOX_DELIVERED, Some(&actor.session.id), json!({"inbox_id": first_id}));
                        }
                    }
                }
                if queued.text.is_empty() {
                    if let Err(err) = actor.compact().await {
                        failure = Some(err.to_string());
                        break;
                    }
                    continue;
                }
                if let Some(agent) = queued.agent.clone() {
                    actor.switch_agent(&agent).await;
                }
                let (message, message_parts) = user_message(&actor.session, &queued);
                actor.runtime.bus.publish(
                    kind::MESSAGE_UPDATED,
                    Some(&session_id),
                    json!({"info": message}),
                );
                for part in &message_parts {
                    actor
                        .runtime
                        .bus
                        .publish(kind::MESSAGE_PART_UPDATED, Some(&session_id), part);
                }
            }

            match actor.run_step().await {
                Ok(Outcome::Continue) => continue,
                Ok(Outcome::Done) | Ok(Outcome::Interrupted) => break,
                Err(err) => {
                    failure = Some(err.to_string());
                    break;
                }
            }
        }

        let outcome = if actor.interrupted.load(Ordering::SeqCst) {
            "interrupted"
        } else if failure.is_some() {
            "failed"
        } else {
            "succeeded"
        };
        actor.running = false;
        actor.interrupted.store(false, Ordering::SeqCst);
        actor.session.updated_at = picogent_store::store::now_ms();
        actor.runtime.store.update_session(&actor.session).ok();

        let event = match outcome {
            "interrupted" => kind::SESSION_EXECUTION_INTERRUPTED,
            "failed" => kind::SESSION_EXECUTION_FAILED,
            _ => kind::SESSION_EXECUTION_SUCCEEDED,
        };
        actor
            .runtime
            .bus
            .publish(event, Some(&session_id), json!({"outcome": outcome, "error": failure}));
        // Release execution claim on terminal completion, unless shutdown interrupted.
        // Shutdown interruption preserves the claim for restart continuity.
        if !actor.shutdown_requested {
            actor.runtime.store.delete_execution_claim(&actor.session.id).ok();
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
    let now = picogent_store::store::now_ms();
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
            tool_input: Some(json!({"mime": attachment.mime, "name": attachment.name}).to_string()),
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
    /// One logical model call plus the tools it requested.
    pub async fn run_step(&mut self) -> Result<Outcome> {
        self.step += 1;
        let step = self.step;
        let session_id = self.session.id.clone();
        let agent = self.current_agent();

        let limit = agent.steps.unwrap_or(DEFAULT_MAX_STEPS);
        if step > limit {
            return Err(Error::msg(format!(
                "reached the agent step limit ({limit}); ask the user how to proceed"
            )));
        }

        let history = self.runtime.store.messages_with_parts(&session_id, 400)?;
        let context_limit = self
            .runtime
            .providers
            .catalog()
            .context_limit(&self.model.provider, &self.model.model)
            .unwrap_or(128_000);

        if super::compact::should_compact(&history, context_limit) {
            return self.compact().await;
        }

        let permissions = session_permissions(
            &self.runtime.permissions,
            &self.runtime.config,
            &agent,
            &self.session.project_id,
            &self.runtime.workspace_root.to_string_lossy(),
        );

        let force_no_tools = step >= limit;
        let request = self.build_request(&agent, &history, force_no_tools).await?;

        let assistant_id = crate::id::message();
        let now = picogent_store::store::now_ms();
        let assistant = Message {
            id: assistant_id.clone(),
            session_id: session_id.clone(),
            role: picogent_store::Role::Assistant,
            created_at: now,
            completed_at: None,
            agent_id: Some(self.agent_id.clone()),
            model_ref: Some(self.model.to_string_ref()),
            finish: None,
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        // Publishing projects the message; nothing writes it directly.
        self.runtime.bus.publish(
            kind::STEP_STARTED,
            Some(&session_id),
            json!({
                "assistantMessageID": assistant_id,
                "agent": self.agent_id,
                "model": self.model.to_string_ref(),
                "step": step,
            }),
        );
        self.runtime
            .bus
            .publish(kind::MESSAGE_UPDATED, Some(&session_id), json!({"info": assistant}));

        let started = Instant::now();
        let mut collector = StreamCollector::new(
            assistant_id.clone(),
            session_id.clone(),
            self.runtime.bus.clone(),
        );
        let mut usage = Usage::default();
        let mut finish = None;
        let mut stream_error = None;

        for attempt in 0..MAX_ATTEMPTS {
            match self.stream_step(&request, &mut collector).await {
                Ok((streamed, streamed_finish)) => {
                    usage = streamed;
                    finish = streamed_finish;
                    break;
                }
                Err(err) => {
                    let retryable = matches!(err, Error::Provider { .. } | Error::Http(_));
                    if !retryable || attempt + 1 == MAX_ATTEMPTS {
                        stream_error = Some(err.to_string());
                        break;
                    }
                    let delay_ms = 400u64 << attempt;
                    self.runtime.bus.publish(
                        kind::RETRY_SCHEDULED,
                        Some(&session_id),
                        json!({
                            "assistantMessageID": assistant_id,
                            "attempt": attempt + 1,
                            "delayMs": delay_ms,
                            "error": err.to_string(),
                        }),
                    );
                    tokio::time::sleep(std::time::Duration::from_millis(delay_ms)).await;
                }
            }
        }

        if let Some(error) = stream_error {
            // `step.failed` projects the message's terminal error state.
            self.runtime.bus.publish(
                kind::STEP_FAILED,
                Some(&session_id),
                json!({"assistantMessageID": assistant_id, "error": error, "sessionID": session_id}),
            );
            return Err(Error::msg(error));
        }

        collector.flush();
        let tool_calls = collector.tool_calls();
        let interrupted = self.interrupted.load(Ordering::SeqCst);
        if !interrupted && !tool_calls.is_empty() {
            self.execute_tools(&tool_calls, &permissions, &agent, &collector).await;
        }

        let tokens = TokenUsage {
            input: usage.input,
            output: usage.output,
            reasoning: usage.reasoning,
            cache_read: usage.cache_read,
            cache_write: 0,
        };
        let step_finish = if interrupted {
            "interrupted".to_string()
        } else {
            finish.unwrap_or(FinishReason::Stop).as_str().to_string()
        };
        let step_cost = cost_of(self.runtime.providers.catalog(), &self.model, tokens);

        // The in-memory session is kept in step for display and the next turn;
        // the durable totals are rolled up by the projector.
        self.session.tokens.add(tokens);
        self.session.cost += step_cost;
        self.session.updated_at = picogent_store::store::now_ms();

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
                },
                "cost": step_cost,
                "durationMs": elapsed,
            }),
        );

        if interrupted {
            return Ok(Outcome::Interrupted);
        }
        if finish == Some(FinishReason::ToolCalls) && !tool_calls.is_empty() {
            return Ok(Outcome::Continue);
        }
        Ok(Outcome::Done)
    }

    /// Builds the provider request for one step.
    async fn build_request(
        &self,
        agent: &Agent,
        history: &[picogent_store::MessageWithParts],
        force_no_tools: bool,
    ) -> Result<ChatRequest> {
        let instructions = instructions::discover(&self.runtime.cwd);
        // Phase 1: durable instruction delta
        match instructions::persist_delta(&self.session.id, &instructions, &self.runtime.store) {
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
            tools: if force_no_tools {
                Vec::new()
            } else {
                self.runtime.tools.definitions(agent)
            },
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
        // Phase 2: plugin prepare_request hook (full lifecycle effects).
        self.runtime.plugins.apply_prepare_request(&self.session.id, &mut request).ok();
        if let Some(variant) = &self.model.variant {
            request.reasoning = Some(ReasoningOptions::Effort(variant.clone()));
        } else if let Some(effort) = &agent.reasoning_effort {
            request.reasoning = Some(ReasoningOptions::Effort(effort.clone()));
        }

        let environment = Environment {
            cwd: &self.runtime.cwd,
            workspace_root: &self.runtime.workspace_root,
            platform: std::env::consts::OS,
            date: crate::time::utc_date(crate::time::now_ms()),
            git: Some(GitEnvironment {
                repo: self.runtime.workspace_root.join(".git").exists(),
                branch: git_branch(&self.runtime.workspace_root),
            }),
            instructions: &instructions,
            agents: &crate::agent::load(&self.runtime.config),
        };
        let guidance = self.runtime.tools.guidance(agent);
        request.system = vec![SystemBlock {
            text: prompt::system(agent, &guidance, &environment),
            cache: true,
        }];

        let file_attachments = attachment_contents(history);
        if !file_attachments.is_empty() {
            if let Some(WireContent::Text(text)) = request.messages.first_mut().and_then(|message| {
                message.content.first_mut().filter(|content| matches!(content, WireContent::Text(_)))
            }) {
                let mut combined = std::mem::take(text);
                for attachment in file_attachments {
                    combined.push('\n');
                    combined.push_str(&attachment);
                }
                *text = combined;
            }
        }
        Ok(request)
    }

    fn max_output_tokens(&self) -> u32 {
        self.runtime
            .providers
            .catalog()
            .model(&self.model.provider, &self.model.model)
            .and_then(|model| model.limit)
            .and_then(|limit| limit.out)
            .unwrap_or(16_384)
            .min(32_000) as u32
    }

    fn current_agent(&self) -> Agent {
        let agents = crate::agent::load(&self.runtime.config);
        crate::agent::get(&agents, &self.agent_id)
            .cloned()
            .or_else(|| agents.first().cloned())
            .unwrap_or_else(Agent::fallback)
    }

    /// Streams one provider step, feeding the collector.
    async fn stream_step(
        &self,
        request: &ChatRequest,
        collector: &mut StreamCollector,
    ) -> Result<(Usage, Option<FinishReason>)> {
        let mut stream = self.runtime.providers.stream(&self.model, request).await?;
        let mut usage = Usage::default();
        let mut finish = None;
        while let Some(event) = futures_util::StreamExt::next(&mut stream).await {
            if self.interrupted.load(Ordering::SeqCst) {
                break;
            }
            match event? {
                StreamEvent::StepStart => {}
                StreamEvent::TextDelta(text) => collector.text_delta(&text),
                StreamEvent::ReasoningDelta(text) => collector.reasoning_delta(&text),
                StreamEvent::ToolCallStart { index, id, name } => collector.tool_start(index, id, name),
                StreamEvent::ToolCallDelta { index, json } => collector.tool_delta(index, &json),
                StreamEvent::ToolCallEnd { index } => collector.tool_end(index),
                StreamEvent::StepFinish { usage: stepped, finish: stepped_finish } => {
                    if let Some(stepped) = stepped {
                        usage = stepped;
                    }
                    if stepped_finish.is_some() {
                        finish = stepped_finish;
                    }
                }
            }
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
    ) {
        let mut futures = Vec::new();
        for (ordinal, call) in calls.iter().enumerate() {
            let tool = self.runtime.tools.get(&call.name);
            let permissions = permissions.clone();
            let agent = agent.clone();
            let collector = collector.clone();
            futures.push(run_tool(self.runtime, tool, call.clone(), permissions, agent, collector, ordinal));
        }
        for result in futures_util::future::join_all(futures).await {
            match result {
                Ok(()) => {}
                Err(err) => tracing::debug!("tool execution error: {err}"),
            }
        }
    }

    pub async fn switch_agent(&mut self, agent_id: &str) {
        let agents = crate::agent::load(&self.runtime.config);
        if crate::agent::get(&agents, agent_id).is_none() {
            return;
        }
        self.agent_id = agent_id.to_string();
        self.session.agent_id = Some(agent_id.to_string());
        self.session.updated_at = picogent_store::store::now_ms();
        self.runtime.store.update_session(&self.session).ok();
        self.runtime.bus.publish(
            kind::SESSION_UPDATED,
            Some(&self.session.id),
            json!({"agent": agent_id}),
        );
    }

    pub async fn switch_model(&mut self, model: &str) {
        if let Some(reference) = ModelRef::parse(model) {
            self.model = reference.clone();
            self.session.model_ref = Some(reference.to_string_ref());
            self.session.updated_at = picogent_store::store::now_ms();
            self.runtime.store.update_session(&self.session).ok();
            self.runtime.bus.publish(
                kind::SESSION_UPDATED,
                Some(&self.session.id),
                json!({"model": reference.to_string_ref()}),
            );
        }
    }
}

/// File attachments rendered inline as `<file name="...">` blocks so the model
/// sees them regardless of provider image support.
fn attachment_contents(history: &[picogent_store::MessageWithParts]) -> Vec<String> {
    let mut out = Vec::new();
    for entry in history {
        for part in &entry.parts {
            if part.tool_name.as_deref() == Some("attachment") {
                let name = part
                    .tool_metadata
                    .as_ref()
                    .and_then(|metadata| metadata.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or("attachment");
                out.push(format!("<file name=\"{name}\"> attached </file>"));
            }
        }
    }
    out
}

async fn run_tool(
    runtime: &SessionRuntime,
    tool: Option<Arc<dyn Tool>>,
    call: super::stream::ToolCall,
    permissions: SessionPermissions,
    agent: Agent,
    collector: StreamCollector,
    ordinal: usize,
) -> Result<()> {
    let ordinal = ordinal as u32;
    let Some(tool) = tool else {
        let error = Error::tool(call.name.clone(), format!("unknown tool `{}`", call.name));
        return collector.finish_tool(&call, ordinal, ToolStatus::Error, None, Some(error.to_string()), Some(json!({"denied": false})));
    };

    let resources = tool.permission_resources(&call.input);
    if let Err(err) = permissions
        .check(tool.permission_action(), &resources, &collector.session_id)
        .await
    {
        let denied = matches!(err, Error::PermissionDenied { .. });
        return collector.finish_tool(
            &call,
            ordinal,
            ToolStatus::Error,
            None,
            Some(err.to_string()),
            Some(json!({"denied": denied})),
        );
    }

    collector.tool_started(&call, ordinal as u32);

    let context = ToolContext {
        session_id: collector.session_id.clone(),
        message_id: collector.message_id.clone(),
        call_id: call.id.clone(),
        agent,
        cwd: runtime.cwd.clone(),
        workspace_root: runtime.workspace_root.clone(),
        bus: runtime.bus.clone(),
        permissions: None,
    };
    let started = Instant::now();
    let result = tool.execute(&context, call.input.clone()).await;
    let elapsed = started.elapsed().as_millis() as u64;

    match result {
        Ok(mut output) => {
            if output.text.chars().count() > TOOL_HISTORY_LIMIT {
                let (truncated, _) = crate::util::truncate_bytes(&output.text, TOOL_HISTORY_LIMIT);
                output.text = truncated;
            }
            let mut metadata = output.metadata;
            if let Value::Object(map) = &mut metadata {
                map.insert("durationMs".to_string(), json!(elapsed));
            } else {
                metadata = json!({"durationMs": elapsed});
            }
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Completed,
                Some(output.text),
                None,
                Some(metadata),
            )
        }
        Err(err) => {
            let denied = matches!(err, Error::PermissionDenied { .. });
            collector.finish_tool(
                &call,
                ordinal,
                ToolStatus::Error,
                None,
                Some(err.to_string()),
                Some(json!({"denied": denied, "durationMs": elapsed})),
            )
        }
    }
}

pub fn git_branch(root: &Path) -> Option<String> {
    let head = std::fs::read_to_string(root.join(".git").join("HEAD")).ok()?;
    let head = head.trim();
    match head.strip_prefix("ref: refs/heads/") {
        Some(branch) => Some(branch.to_string()),
        None => head.get(..7).map(str::to_string),
    }
}

/// USD cost of one step, from catalog pricing.
pub fn cost_of(catalog: &crate::catalog::Catalog, model: &ModelRef, usage: TokenUsage) -> f64 {
    let Some(entry) = catalog.model(&model.provider, &model.model) else {
        return 0.0
    };
    let Some(cost) = entry.cost else {
        return 0.0
    };
    let million = 1_000_000.0;
    let input = usage.input as f64 * cost.input.unwrap_or(0.0) / million;
    let output = usage.output as f64 * cost.output.unwrap_or(0.0) / million;
    let cache = usage.cache_read as f64 * cost.cache_read.unwrap_or(0.0) / million;
    input + output + cache
}