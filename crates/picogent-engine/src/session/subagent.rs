//! Subagents: a child session run inside a parent's turn, for a scoped task.
//!
//! ## Why a real session and not a prompt-shaped function
//!
//! A subagent has its own transcript, its own token spend, its own model
//! resolution and its own recovery. Building it out of those — an actual
//! `session` row and an actual turn — is what makes it inspectable afterwards
//! ("what did that thing actually do?") and billable. A helper function that
//! calls the model and returns a string would be invisible in the session list,
//! absent from the usage report, and would leave nothing to read when it got the
//! answer wrong.
//!
//! ## Depth is enforced where it matters
//!
//! A subagent may spawn a subagent, up to [`MAX_SUBAGENT_DEPTH`]. The bound is
//! applied to the child's **tool map**, so at the limit the `task` definition is
//! never sent to the model and the model cannot call it — rather than being sent
//! and refused at runtime, which spends a turn on a tool call that could only
//! ever fail. The tool itself still checks, because a bound that exists only in
//! one place is a bound that gets moved.
//!
//! ## Interrupts
//!
//! The child inherits its ancestors' interrupt flags. Without that, `/interrupt`
//! would stop the parent while the subagent ran on to completion, and the user
//! would be told the turn stopped while work was still in flight.

use super::{
    CreateOptions, IdleSignal, SessionActor, SessionManager, SessionRuntime, SessionServices,
};
use crate::error::{Error, Result};
use picogent_store::{Message, Role, Session, TokenUsage};
use serde::{Deserialize, Serialize};
use serde_json::json;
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
    /// It has to be self-contained. The child's transcript starts empty — it does
    /// not inherit the parent's — so anything the child needs to know has to be in
    /// here. Saying so in the guidance below is cheaper than letting a model
    /// discover it.
    pub prompt: String,
    /// Which subagent to use. Defaults to `general`.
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
            .store
            .session(&self.parent)
            .map_err(Error::from)?
            .ok_or_else(|| Error::msg(format!("session {} no longer exists", self.parent)))?;

        let agents = crate::agent::load(&self.services.config, &self.services.identity);
        let agent_id = spec
            .agent
            .as_deref()
            .filter(|id| crate::agent::get(&agents, id).is_some())
            .unwrap_or(crate::agent::GENERAL);
        let agent = crate::agent::get(&agents, agent_id).cloned().ok_or_else(|| {
            Error::msg(format!("`{agent_id}` is not a known agent, so it cannot be a subagent"))
        })?;
        // A hidden or primary agent is a mode the user drives, not one a model
        // may summon. `general` is reserved precisely for this.
        if agent.mode != crate::config::AgentMode::Subagent {
            return Err(Error::msg(format!(
                "`{agent_id}` is not a subagent; only a subagent can be run as one"
            )));
        }

        let now = picogent_store::store::now_ms();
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
                .or_else(|| self.services.config.model.clone()),
            created_at: now,
            updated_at: now,
            archived_at: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        self.services.store.create_session(&child).map_err(Error::from)?;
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
        let admitted = self
            .services
            .store
            .admit_inbox(
                &inbox_id,
                &child.id,
                "prompt",
                &serde_json::to_string(&input)?,
                None,
                picogent_store::inbox::Delivery::Steer,
                now,
            )
            .map_err(Error::from)?;
        if !admitted {
            return Err(Error::msg("the subagent prompt was not admitted"));
        }

        let runtime = SessionRuntime {
            services: Arc::clone(&self.services),
            idle: Arc::new(IdleSignal::default()),
            skills: super::discover_skills(
                &self.services.cwd,
                &self.services.workspace_root,
                &self.services.identity,
            ),
        };

        let mut actor = runtime.actor_with_ancestors(child.clone(), self.ancestors.clone());
        // The depth bound, applied to the definitions the model is sent. At the
        // limit `task` is simply not offered, so it cannot be called.
        if !self.may_spawn_child() {
            actor.tool_restrictions.insert("task".to_string(), false);
        }
        let token = Arc::clone(&actor.interrupted);
        SessionRuntime::run_prompt(&mut actor, token).await;

        let text = last_assistant_text(&self.services.store, &child.id)?;
        Ok(SubagentResult {
            session: child.id,
            agent: agent_id.to_string(),
            steps: actor.step,
            text,
            interrupted: actor.stop_requested(),
        })
    }

    /// Whether a session at this depth may spawn a child.
    fn may_spawn_child(&self) -> bool {
        self.depth + 1 < MAX_SUBAGENT_DEPTH
    }
}

/// The final thing a child session said.
///
/// Errors rather than returning an empty string: a subagent that produced
/// nothing has not answered, and the parent model deserves to be told that
/// instead of being handed "" and drawing its own conclusion from it.
fn last_assistant_text(store: &Arc<picogent_store::Store>, session: &str) -> Result<String> {
    let transcript = store.transcript(session, None, 400).map_err(Error::from)?;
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
pub fn is_set(flag: &AtomicBool) -> bool {
    flag.load(Ordering::SeqCst)
}
