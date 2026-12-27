//! Subagents: a child session run inside a parent's turn, for a scoped task.
//!
//! ## Why a real session, not a prompt-shaped function
//!
//! A subagent has its own transcript, token spend, model resolution and
//! recovery. An actual `session` row and turn make it inspectable afterwards and
//! billable. A helper that calls the model and returns a string would be
//! invisible in the session list, absent from the usage report, and leave
//! nothing to read when it got the answer wrong.
//!
//! ## Depth is enforced where it matters
//!
//! A subagent may spawn a subagent, up to [`MAX_SUBAGENT_DEPTH`]. The bound is
//! applied to the child's tool map, so at the limit the `task` definition is
//! never sent and the model cannot call it, rather than spending a turn on a
//! call that could only fail. The tool checks too, because a bound in one place
//! gets moved.
//!
//! ## Interrupts
//!
//! The child inherits its ancestors' interrupt flags. Without that, `/interrupt`
//! would stop the parent while the subagent ran to completion.

use super::{
    CreateOptions, IdleSignal, SessionActor, SessionManager, SessionRuntime, SessionServices,
};
use crate::error::{Error, Result};
use crate::model::{Message, Role, Session, TokenUsage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// How deep a chain of subagents may go.
///
/// `0` is a top-level session, so a top-level session's tasks run at depth 1 and
/// those at depth 2. Beyond that a model can keep nesting indefinitely, which is
/// both unbounded cost and unbounded context.
pub const MAX_SUBAGENT_DEPTH: u32 = 2;
/// Maximum number of unfinished direct children owned by one parent session.
pub const MAX_ACTIVE_SUBAGENTS_PER_PARENT: usize = 8;

/// What the model asked for.
#[derive(Clone, Debug, Deserialize)]
pub struct SubagentSpec {
    /// One line naming the task. Becomes the child session's title, so the
    /// session list stays readable afterwards.
    pub description: String,
    /// The task itself: a complete, self-contained brief.
    ///
    /// It has to be self-contained. The child's transcript starts empty. It does
    /// not inherit the parent's, so anything the child needs to know has to be in
    /// here. Saying so in the guidance below is cheaper than letting a model
    /// discover it.
    pub prompt: String,
    /// Which configured subagent to use. If omitted or unknown, the configured
    /// default subagent is selected, then the first available subagent.
    #[serde(default)]
    pub agent: Option<String>,
}

/// What a subagent came back with.
#[derive(Clone, Debug, Serialize)]
pub struct SubagentResult {
    pub session: String,
    pub agent: String,
    pub steps: u32,
    pub text: String,
    /// True when the parent or an ancestor was interrupted partway through.
    /// The text is whatever the child managed to produce, and saying so is the
    /// difference between a partial answer and a lie.
    pub interrupted: bool,
}

/// What a tool needs in order to start a child session.
///
/// Holds the *shared* half of the runtime, so there is no reference back to the
/// actor that would keep it alive or form a cycle.
#[derive(Clone)]
pub struct SubagentHost {
    services: Arc<SessionServices>,
    /// The session asking for the child.
    pub parent: String,
    /// How deep the asking session already is.
    pub depth: u32,
    /// Interrupt flags to inherit, nearest ancestor last.
    pub ancestors: Vec<Arc<AtomicBool>>,
}

impl SubagentHost {
    #[must_use]
    pub fn new(
        services: Arc<SessionServices>,
        parent: String,
        depth: u32,
        ancestors: Vec<Arc<AtomicBool>>,
    ) -> Self {
        SubagentHost { services, parent, depth, ancestors }
    }

    /// Depth a child of this session would run at.
    #[must_use]
    pub fn child_depth(&self) -> u32 {
        self.depth + 1
    }

    /// True when a session at this depth may still spawn.
    #[must_use]
    pub fn may_spawn(&self) -> bool {
        self.depth < MAX_SUBAGENT_DEPTH
    }

    #[must_use]
    pub fn parent(&self) -> &str {
        &self.parent
    }

    #[must_use]
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Creates a durable child session and starts its turn in the background.
    ///
    /// The execution claim is written before the background task is scheduled,
    /// so startup recovery can resume the admitted prompt if the process exits
    /// before the child actor starts.
    pub async fn dispatch(&self, spec: SubagentSpec) -> Result<String> {
        if !self.services.bus.is_durable() {
            return Err(Error::msg("detached subagents require a durable session event log"));
        }
        if !self.may_spawn() {
            return Err(Error::msg(format!(
                "subagents may not nest deeper than {MAX_SUBAGENT_DEPTH}; do the work here instead"
            )));
        }
        let prompt = spec.prompt.trim();
        if prompt.is_empty() {
            return Err(Error::msg("a subagent needs a prompt to do"));
        }
        let parent = self
            .services
            .storage
            .transcript()
            .session(&self.parent)?
            .ok_or_else(|| Error::msg(format!("session {} no longer exists", self.parent)))?;
        let claims = self.services.storage.log().execution_claims()?;
        let active_children = self
            .services
            .storage
            .transcript()
            .children_of(&parent.id)?
            .iter()
            .filter(|child| claims.iter().any(|claim| claim.session_id == child.id))
            .count();
        if active_children >= MAX_ACTIVE_SUBAGENTS_PER_PARENT {
            return Err(Error::msg(format!(
                "a parent session may have at most {MAX_ACTIVE_SUBAGENTS_PER_PARENT} active subagents"
            )));
        }
        let config = self.services.config_snapshot();
        let agents = crate::agent::load(&config);
        let requested = spec.agent.as_deref().and_then(|id| crate::agent::get(&agents, id));
        if let Some(agent) = requested
            && agent.mode != crate::config::AgentMode::Subagent
        {
            return Err(Error::msg(format!(
                "`{}` is not a subagent; only a subagent can be run as one",
                agent.id
            )));
        }
        let agent = requested
            .or_else(|| {
                crate::agent::default_subagent_id(&config, &agents)
                    .and_then(|id| crate::agent::get(&agents, &id))
            })
            .ok_or_else(|| Error::msg("no subagent agent is configured"))?;
        let agent_id = agent.id.clone();
        let now = crate::time::now_ms_i64();
        let child = Session {
            id: crate::id::session(),
            parent_id: Some(parent.id.clone()),
            forked_from: None,
            project_id: parent.project_id.clone(),
            title: Some(spec.description.trim().to_string()),
            agent_id: Some(agent_id.clone()),
            model_ref: agent
                .model
                .clone()
                .or_else(|| parent.model_ref.clone())
                .or_else(|| config.model.clone()),
            permission_mode: parent.permission_mode,
            policy_generation: parent.policy_generation,
            pinned: false,
            created_at: now,
            updated_at: now,
            archived_at: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        self.services.storage.transcript().create_session(&child)?;
        self.services.bus.publish(
            crate::bus::kind::SESSION_CREATED,
            Some(&child.id),
            json!({
                "parent": parent.id,
                "agent": agent_id,
                "description": child.title,
                "depth": self.child_depth(),
            }),
        );
        let input = crate::session::PromptInput::new(prompt);
        let inbox_id = crate::id::inbox();
        let admitted = self.services.storage.inbox().admit_prompt(
            &inbox_id,
            &child.id,
            &serde_json::to_string(&input)?,
            None,
            crate::log::Delivery::Steer,
            now,
        )?;
        if !admitted {
            return Err(Error::msg("the subagent prompt was not admitted"));
        }

        // Persist a recovery claim before scheduling. If shutdown races with
        // Tokio scheduling, recover() will start the actor from the inbox.
        let execution_id = self.services.bus.publish_checked(
            crate::bus::kind::SESSION_EXECUTION_STARTED,
            &child.id,
            json!({"delegated": true}),
        )?;
        self.services.bus.publish(
            crate::bus::kind::SESSION_DELEGATION_STARTED,
            Some(&parent.id),
            json!({
                "child_session_id": child.id,
                "agent": agent_id,
                "description": spec.description,
            }),
        );
        let runtime = SessionRuntime {
            services: Arc::clone(&self.services),
            idle: Arc::new(IdleSignal::default()),
            skills: self.services.discover_skills(),
        };
        let child_id = child.id.clone();
        let host = self.clone();
        tokio::spawn(async move {
            run_dispatched_child(host, runtime, child, execution_id, agent_id, spec.description)
                .await;
        });
        Ok(child_id)
    }

    /// Reads the status of one direct child and optionally its bounded result.
    ///
    /// The child must belong to this parent and its workspace.
    pub fn inspect_child(&self, session_id: &str, include_result: bool) -> Result<Value> {
        let parent = self
            .services
            .storage
            .transcript()
            .session(&self.parent)?
            .ok_or_else(|| Error::msg(format!("session {} no longer exists", self.parent)))?;
        let child = self
            .services
            .storage
            .transcript()
            .session(session_id)?
            .ok_or_else(|| Error::msg(format!("child session {session_id} does not exist")))?;
        if child.parent_id.as_deref() != Some(self.parent.as_str())
            || child.project_id != parent.project_id
        {
            return Err(Error::msg("session is not a child of this session"));
        }
        let log = self.services.storage.log();
        let running = log.execution_claims()?.iter().any(|claim| claim.session_id == child.id);
        let cursor = log.cursor(&child.id)?;
        let events = log.read_after(&child.id, cursor.saturating_sub(1000), 1000)?;
        let execution_id = events
            .events
            .iter()
            .rev()
            .find(|event| event.kind == crate::bus::kind::SESSION_EXECUTION_STARTED)
            .map(|event| event.seq);
        let persistence_failed = execution_id.is_some_and(|execution_id| {
            self.services.bus.execution_persistence_failure(&child.id, execution_id).is_some()
        });
        let last_execution = events.events.iter().rev().find(|event| {
            matches!(
                event.kind.as_str(),
                crate::bus::kind::SESSION_EXECUTION_SUCCEEDED
                    | crate::bus::kind::SESSION_EXECUTION_FAILED
                    | crate::bus::kind::SESSION_EXECUTION_INTERRUPTED
            )
        });
        let result = last_assistant_text(self.services.storage.transcript().as_ref(), &child.id);
        let pending = self.services.storage.inbox().pending_count(&child.id)? > 0;
        let status = child_status(running, persistence_failed, last_execution, pending);
        let mut report = json!({
            "session_id": child.id,
            "agent": child.agent_id,
            "title": child.title,
            "status": status,
        });
        if include_result {
            if status != "succeeded" {
                return Err(Error::msg(format!("child session {session_id} is {status}")));
            }
            let text = result.map_err(|error| Error::msg(error.to_string()))?;
            report["result"] = json!(bounded_result(&text, 20_000));
        }
        Ok(report)
    }

    /// Runs a child session to completion and returns its final answer.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if the agent is unknown or
    /// the parent session is gone, and the model's own error if the child turn failed.
    pub async fn spawn(&self, spec: SubagentSpec) -> Result<SubagentResult> {
        if !self.may_spawn() {
            return Err(Error::msg(format!(
                "subagents may not nest deeper than {MAX_SUBAGENT_DEPTH}; do the work here instead"
            )));
        }
        let prompt = spec.prompt.trim();
        if prompt.is_empty() {
            return Err(Error::msg("a subagent needs a prompt to do"));
        }
        let parent = self
            .services
            .storage
            .transcript()
            .session(&self.parent)?
            .ok_or_else(|| Error::msg(format!("session {} no longer exists", self.parent)))?;

        let config = self.services.config_snapshot();
        let agents = crate::agent::load(&config);
        let requested = spec.agent.as_deref().and_then(|id| crate::agent::get(&agents, id));
        if let Some(agent) = requested
            && agent.mode != crate::config::AgentMode::Subagent
        {
            return Err(Error::msg(format!(
                "`{}` is not a subagent; only a subagent can be run as one",
                agent.id
            )));
        }
        let agent = requested
            .or_else(|| {
                crate::agent::default_subagent_id(&config, &agents)
                    .and_then(|id| crate::agent::get(&agents, &id))
            })
            .ok_or_else(|| Error::msg("no subagent agent is configured"))?;
        let agent_id = agent.id.as_str();
        let agent = agent.clone();

        let now = crate::time::now_ms_i64();
        let child = Session {
            id: crate::id::session(),
            parent_id: Some(parent.id.clone()),
            forked_from: None,
            project_id: parent.project_id.clone(),
            title: Some(spec.description.trim().to_string()),
            agent_id: Some(agent_id.to_string()),
            model_ref: agent
                .model
                .clone()
                .or_else(|| parent.model_ref.clone())
                .or_else(|| config.model.clone()),
            permission_mode: parent.permission_mode,
            policy_generation: parent.policy_generation,
            pinned: false,
            created_at: now,
            updated_at: now,
            archived_at: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        self.services.storage.transcript().create_session(&child)?;
        self.services.bus.publish(
            crate::bus::kind::SESSION_CREATED,
            Some(&child.id),
            json!({
                "parent": parent.id,
                "agent": agent_id,
                "description": child.title,
                "depth": self.child_depth(),
            }),
        );

        // The prompt goes through the durable inbox like any other, so a child
        // that dies mid-turn is recoverable on exactly the same terms as a
        // top-level one.
        let input = crate::session::PromptInput::new(prompt);
        let inbox_id = crate::id::inbox();
        let admitted = self.services.storage.inbox().admit_prompt(
            &inbox_id,
            &child.id,
            &serde_json::to_string(&input)?,
            None,
            crate::log::Delivery::Steer,
            now,
        )?;
        if !admitted {
            return Err(Error::msg("the subagent prompt was not admitted"));
        }

        let runtime = SessionRuntime {
            services: Arc::clone(&self.services),
            idle: Arc::new(IdleSignal::default()),
            skills: self.services.discover_skills(),
        };

        let mut actor = runtime.actor_with_ancestors(child.clone(), self.ancestors.clone());
        // The depth bound, applied to the definitions the model is sent. At the
        // limit `task` is simply not offered, so it cannot be called.
        if !self.may_spawn_child() {
            actor.capability_restrictions.insert(crate::tool::ToolCapability::Delegation, false);
        }
        let token = Arc::clone(&actor.interrupted);
        let bus = self.services.bus.clone();
        let mut events = bus.subscribe();
        bus.publish(
            crate::bus::kind::SESSION_DELEGATION_STARTED,
            Some(&parent.id),
            json!({
                "child_session_id": child.id.clone(),
                "agent": agent_id,
                "description": spec.description.clone(),
            }),
        );
        let run_result = {
            let run = SessionRuntime::run_prompt(&mut actor, token);
            tokio::pin!(run);
            loop {
                tokio::select! {
                    result = &mut run => break result,
                    received = events.recv() => match received {
                        Ok(event) if event.session_id.as_deref() == Some(&child.id) => {
                            if let Some(progress) = delegation_progress(&event) {
                                bus.publish_ephemeral(
                                    crate::bus::kind::SESSION_DELEGATION_PROGRESS,
                                    Some(&parent.id),
                                    json!({
                                        "child_session_id": child.id,
                                        "agent": agent_id,
                                        "description": spec.description,
                                        "activity": progress,
                                    }),
                                );
                            }
                        }
                        Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                        Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                            break (&mut run).await;
                        }
                    }
                }
            }
        };

        let interrupted =
            matches!(&run_result.outcome, crate::session::ExecutionOutcome::Interrupted);
        let outcome = execution_outcome_name(&run_result.outcome);
        self.services.bus.publish(
            crate::bus::kind::SESSION_DELEGATION_FINISHED,
            Some(&parent.id),
            json!({
                "child_session_id": child.id.clone(),
                "execution_id": run_result.execution_id,
                "agent": agent_id,
                "description": spec.description.clone(),
                "outcome": outcome,
                "interrupted": interrupted,
            }),
        );
        let text = match run_result.outcome {
            crate::session::ExecutionOutcome::Succeeded => {
                last_assistant_text(self.services.storage.transcript().as_ref(), &child.id)?
            }
            crate::session::ExecutionOutcome::Failed(error) => return Err(Error::msg(error)),
            crate::session::ExecutionOutcome::Interrupted => {
                return Err(Error::msg("subagent execution was interrupted"));
            }
            crate::session::ExecutionOutcome::OutcomeUnknown(error) => {
                return Err(Error::msg(format!("subagent execution outcome is unknown: {error}")));
            }
        };
        Ok(SubagentResult {
            session: child.id,
            agent: agent_id.to_string(),
            steps: actor.step,
            text,
            interrupted,
        })
    }

    /// Whether a session at this depth may spawn a child.
    fn may_spawn_child(&self) -> bool {
        self.depth + 1 < MAX_SUBAGENT_DEPTH
    }
}

fn child_status(
    running: bool,
    persistence_failed: bool,
    last_execution: Option<&crate::log::Event>,
    pending: bool,
) -> &'static str {
    if persistence_failed {
        return "outcome_unknown";
    }
    if running {
        return "running";
    }
    if let Some(event) = last_execution {
        return match event.kind.as_str() {
            crate::bus::kind::SESSION_EXECUTION_SUCCEEDED => "succeeded",
            crate::bus::kind::SESSION_EXECUTION_INTERRUPTED => "interrupted",
            crate::bus::kind::SESSION_EXECUTION_FAILED => {
                let Ok(payload) = serde_json::from_str::<Value>(&event.payload) else {
                    return "outcome_unknown";
                };
                if payload.get("outcome").and_then(Value::as_str) == Some("unknown") {
                    "outcome_unknown"
                } else {
                    "failed"
                }
            }
            _ => "failed",
        };
    }
    if pending { "queued" } else { "outcome_unknown" }
}

fn bounded_result(text: &str, max_chars: usize) -> String {
    let mut result = text.chars().take(max_chars).collect::<String>();
    if text.chars().count() > max_chars {
        result.push_str("\n[truncated]");
    }
    result
}

async fn run_dispatched_child(
    host: SubagentHost,
    runtime: SessionRuntime,
    child: Session,
    execution_id: i64,
    agent_id: String,
    description: String,
) {
    let child_id = child.id.clone();
    let parent_id = host.parent.clone();
    let bus = host.services.bus.clone();
    let mut actor = runtime.actor_with_ancestors(child, host.ancestors.clone());
    if !host.may_spawn_child() {
        actor.capability_restrictions.insert(crate::tool::ToolCapability::Delegation, false);
    }
    let token = Arc::clone(&actor.interrupted);
    let mut events = bus.subscribe();
    let run_result = {
        let run = SessionRuntime::run_claimed_prompt(&mut actor, token, execution_id);
        tokio::pin!(run);
        loop {
            tokio::select! {
                result = &mut run => break result,
                received = events.recv() => match received {
                    Ok(event) if event.session_id.as_deref() == Some(&child_id) => {
                        if let Some(progress) = delegation_progress(&event) {
                            bus.publish_ephemeral(
                                crate::bus::kind::SESSION_DELEGATION_PROGRESS,
                                Some(&parent_id),
                                json!({
                                    "child_session_id": child_id,
                                    "agent": agent_id,
                                    "description": description,
                                    "activity": progress,
                                }),
                            );
                        }
                    }
                    Ok(_) | Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => {
                        break (&mut run).await;
                    }
                }
            }
        }
    };
    let interrupted = matches!(&run_result.outcome, crate::session::ExecutionOutcome::Interrupted);
    let outcome = execution_outcome_name(&run_result.outcome);
    bus.publish(
        crate::bus::kind::SESSION_DELEGATION_FINISHED,
        Some(&parent_id),
        json!({
            "child_session_id": child_id,
            "execution_id": run_result.execution_id,
            "agent": agent_id,
            "description": description,
            "outcome": outcome,
            "interrupted": interrupted,
        }),
    );
}

fn execution_outcome_name(outcome: &crate::session::ExecutionOutcome) -> &'static str {
    match outcome {
        crate::session::ExecutionOutcome::Succeeded => "succeeded",
        crate::session::ExecutionOutcome::Failed(_) => "failed",
        crate::session::ExecutionOutcome::Interrupted => "interrupted",
        crate::session::ExecutionOutcome::OutcomeUnknown(_) => "outcome_unknown",
    }
}

fn delegation_progress(event: &crate::bus::Event) -> Option<Value> {
    use crate::bus::kind;

    let activity = match event.kind.as_str() {
        kind::STEP_STARTED => "step_started",
        kind::STEP_ENDED => "step_finished",
        kind::STEP_FAILED => "step_failed",
        kind::TOOL_CALLED => "tool_started",
        kind::MESSAGE_PART_UPDATED => {
            if event.data.get("kind").and_then(Value::as_str) != Some("tool") {
                return None;
            }
            match event.data.get("tool_status").and_then(Value::as_str) {
                Some("completed") => "tool_finished",
                Some("error") => "tool_failed",
                _ => return None,
            }
        }
        _ => return None,
    };

    let mut progress = json!({"activity": activity});
    if let Some(step) = event.data.get("step").and_then(Value::as_u64) {
        progress["step"] = json!(step);
    }
    let tool_name = if event.kind == kind::TOOL_CALLED {
        event.data.get("name").and_then(Value::as_str)
    } else {
        event.data.get("tool_name").and_then(Value::as_str)
    };
    if let Some(tool_name) = tool_name {
        progress["tool_name"] = json!(tool_name);
    }
    if event.kind == kind::MESSAGE_PART_UPDATED
        && let Some(status) = event.data.get("tool_status").and_then(Value::as_str)
    {
        progress["tool_status"] = json!(status);
    }
    Some(progress)
}

/// The final thing a child session said.
///
/// Errors rather than returning an empty string: a subagent that produced
/// nothing has not answered, and the parent model deserves to be told that
/// instead of being handed "" and drawing its own conclusion from it.
fn last_assistant_text(transcript: &dyn crate::log::Transcript, session: &str) -> Result<String> {
    let transcript = transcript.transcript(session, None, 400)?;
    let message: &Message = transcript
        .iter()
        .rev()
        .find(|entry| entry.message.role == Role::Assistant)
        .map(|entry| &entry.message)
        .ok_or_else(|| Error::msg("the subagent finished without answering"))?;
    let text = transcript
        .iter()
        .find(|entry| entry.message.id == message.id)
        .map(|entry| {
            entry
                .parts
                .iter()
                .filter_map(|part| part.text.as_deref())
                .collect::<Vec<_>>()
                .join("\n")
        })
        .unwrap_or_default();
    if text.trim().is_empty() {
        return Err(Error::msg("the subagent finished without saying anything"));
    }
    Ok(text.trim().to_string())
}

impl SessionManager {
    /// Creates a child session without running it.
    ///
    /// Separate from [`SubagentHost::spawn`] because the two failures are worth
    /// telling apart: creating a session can fail because the parent is gone,
    /// while running one can fail because the model did. A caller that wants the
    /// transcript and nothing else should not have to unwind a turn.
    ///
    /// # Errors
    ///
    /// Returns [`crate::error::Error::Message`] if the parent session
    /// is gone, and [`crate::error::Error::Storage`] if the store rejected the write.
    pub async fn spawn_session(&self, parent: &str, mut options: CreateOptions) -> Result<Session> {
        options.parent_id.get_or_insert_with(|| parent.to_string());
        self.create(options).await
    }
}

/// Flags a child inherits, so an interrupt reaches the whole tree.
#[must_use]
pub fn inherited_flags(actor: &SessionActor<'_>) -> Vec<Arc<AtomicBool>> {
    let mut flags = actor.ancestors.clone();
    flags.push(Arc::clone(&actor.interrupted));
    flags
}

/// Whether a flag is raised. Shared by the tree so a caller does not reimplement
/// the ordering.
#[must_use]
pub fn is_set(flag: &AtomicBool) -> bool {
    flag.load(Ordering::SeqCst)
}

#[cfg(test)]
mod delegation_progress_tests {
    use super::delegation_progress;
    use crate::bus::{Event, kind};
    use serde_json::{Value, json};

    fn event(kind: &str, data: Value) -> Event {
        Event {
            id: "evt_1".into(),
            created: 0,
            kind: kind.into(),
            session_id: Some("ses_child".into()),
            data,
            seq: None,
            durable: false,
        }
    }

    #[test]
    fn tool_progress_forwards_names_and_status_but_never_payloads() {
        let started = event(
            kind::TOOL_CALLED,
            json!({"name": "read", "input": {"path": ".env", "token": "secret"}}),
        );
        let progress = delegation_progress(&started).expect("tool start is visible");
        assert_eq!(progress, json!({"activity": "tool_started", "tool_name": "read"}));

        let finished = event(
            kind::MESSAGE_PART_UPDATED,
            json!({
                "kind": "tool",
                "tool_name": "read",
                "tool_status": "completed",
                "tool_input": "secret input",
                "tool_output": "secret output",
                "text": "transcript text",
            }),
        );
        let progress = delegation_progress(&finished).expect("tool completion is visible");
        assert_eq!(
            progress,
            json!({"activity": "tool_finished", "tool_name": "read", "tool_status": "completed"})
        );
        let encoded = progress.to_string();
        assert!(!encoded.contains("secret"));
        assert!(!encoded.contains("transcript"));
    }

    #[test]
    fn step_progress_forwards_only_the_step_number() {
        let started = event(
            kind::STEP_STARTED,
            json!({"step": 3, "model": "private-model", "prompt": "private prompt"}),
        );
        let progress = delegation_progress(&started).expect("step start is visible");
        assert_eq!(progress, json!({"activity": "step_started", "step": 3}));
    }

    #[test]
    fn unrelated_child_events_are_not_forwarded() {
        assert!(delegation_progress(&event(kind::TEXT_DELTA, json!({"text": "secret"}))).is_none());
        assert!(
            delegation_progress(&event(
                kind::MESSAGE_PART_UPDATED,
                json!({"kind": "text", "text": "secret"})
            ))
            .is_none()
        );
    }
}

#[cfg(test)]
mod child_status_tests {
    use super::child_status;
    use crate::bus::kind;
    use crate::log::Event;

    fn event(kind: &str, payload: &str) -> Event {
        Event {
            id: "evt_child".into(),
            aggregate_id: "ses_child".into(),
            seq: 3,
            kind: kind.into(),
            payload: payload.into(),
            created_at: 0,
        }
    }

    #[test]
    fn persisted_unknown_outcome_is_not_reported_as_an_ordinary_failure() {
        let event = event(kind::SESSION_EXECUTION_FAILED, r#"{"outcome":"unknown"}"#);
        assert_eq!(child_status(false, false, Some(&event), false), "outcome_unknown");
    }

    #[test]
    fn failed_terminal_persistence_overrides_a_still_open_execution_claim() {
        let event = event(kind::SESSION_EXECUTION_STARTED, "{}");
        assert_eq!(child_status(true, true, Some(&event), false), "outcome_unknown");
    }

    #[test]
    fn durable_terminal_states_keep_their_distinct_meanings() {
        let succeeded = event(kind::SESSION_EXECUTION_SUCCEEDED, "{}");
        let failed = event(kind::SESSION_EXECUTION_FAILED, r#"{"outcome":"failed"}"#);
        let interrupted = event(kind::SESSION_EXECUTION_INTERRUPTED, "{}");
        assert_eq!(child_status(false, false, Some(&succeeded), false), "succeeded");
        assert_eq!(child_status(false, false, Some(&failed), false), "failed");
        assert_eq!(child_status(false, false, Some(&interrupted), false), "interrupted");
    }
}
