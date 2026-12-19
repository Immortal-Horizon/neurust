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

        let config_roots = self.services.config_snapshot().dirs.clone();
        let runtime = SessionRuntime {
            services: Arc::clone(&self.services),
            idle: Arc::new(IdleSignal::default()),
            skills: super::discover_skills_with_roots(
                &self.services.cwd,
                &self.services.workspace_root,
                &self.services.identity,
                &config_roots,
            ),
        };

        let mut actor = runtime.actor_with_ancestors(child.clone(), self.ancestors.clone());
        // The depth bound, applied to the definitions the model is sent. At the
        // limit `task` is simply not offered, so it cannot be called.
        if !self.may_spawn_child() {
            actor.tool_restrictions.insert("task".to_string(), false);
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
        let _run_result = {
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

        let interrupted = actor.stop_requested();
        let text = last_assistant_text(self.services.storage.transcript().as_ref(), &child.id);
        let outcome = if interrupted {
            "interrupted"
        } else if text.is_ok() {
            "succeeded"
        } else {
            "failed"
        };
        self.services.bus.publish(
            crate::bus::kind::SESSION_DELEGATION_FINISHED,
            Some(&parent.id),
            json!({
                "child_session_id": child.id.clone(),
                "agent": agent_id,
                "description": spec.description.clone(),
                "outcome": outcome,
                "interrupted": interrupted,
            }),
        );
        let text = text?;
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
