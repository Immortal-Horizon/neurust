//! The vocabulary.
//!
//! These are the types the engine's API speaks in: a session, a message, a part,
//! a piece of token usage. They are the engine's, not the store's; they live in
//! the store only because that is where they started, and
//! `SessionManager::create` returning a `crate::model::Session` is the coupling
//! in its most visible form.
//!
//! A host that persists them its own way reads and writes these, and needs
//! nothing else from the engine's storage layer.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Who said something.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// The person.
    User,
    /// The model.
    Assistant,
    /// The harness.
    System,
}

/// Tokens spent, and where they went.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    /// Read from the provider's context.
    #[serde(default)]
    pub input: u64,
    /// Written by the model.
    #[serde(default)]
    pub output: u64,
    /// Spent thinking.
    #[serde(default)]
    pub reasoning: u64,
    /// Read from the provider's cache.
    #[serde(default)]
    pub cache_read: u64,
    /// Written to the provider's cache.
    #[serde(default)]
    pub cache_write: u64,
}

impl TokenUsage {
    /// The tokens that count against the context.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.input + self.output
    }

    /// Adds another set of usage to this one.
    pub fn add(&mut self, other: TokenUsage) {
        self.input += other.input;
        self.output += other.output;
        self.reasoning += other.reasoning;
        self.cache_read += other.cache_read;
        self.cache_write += other.cache_write;
    }
}

/// One conversation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Session {
    /// The session's id.
    pub id: String,
    /// Set only for a subagent: a child session that exists for its parent and
    /// is hidden from the session list. A fork leaves this `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    /// The session this one was forked from, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub forked_from: Option<String>,
    /// The project this session belongs to.
    pub project_id: String,
    /// What the session is called.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The agent the session runs under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// `provider/model` reference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_ref: Option<String>,
    /// Durable permission mode used for future turns in this session.
    #[serde(default)]
    pub permission_mode: crate::permission::Mode,
    /// Incremented when the session's durable permission mode changes.
    #[serde(default)]
    pub policy_generation: u64,
    /// Whether the user pinned this session in their session list.
    #[serde(default)]
    pub pinned: bool,
    /// When the session was created.
    pub created_at: i64,
    /// When the session was last touched.
    pub updated_at: i64,
    /// When the session was archived, if it was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archived_at: Option<i64>,
    /// Tokens spent so far.
    #[serde(default)]
    pub tokens: TokenUsage,
    /// Money spent so far.
    #[serde(default)]
    pub cost: f64,
}

/// One thing said.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    /// The message's id.
    pub id: String,
    /// The session it belongs to.
    pub session_id: String,
    /// Who said it.
    pub role: Role,
    /// When it was said.
    pub created_at: i64,
    /// When it was finished, if it is finished.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<i64>,
    /// The agent that produced it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    /// The model that produced it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_ref: Option<String>,
    /// How the model stopped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish: Option<String>,
    /// What went wrong, if anything did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Tokens it cost.
    #[serde(default)]
    pub tokens: TokenUsage,
    /// Money it cost.
    #[serde(default)]
    pub cost: f64,
}

/// What a part of a message is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PartKind {
    /// Prose.
    Text,
    /// The model thinking out loud.
    Reasoning,
    /// A tool call and its result.
    Tool,
}

/// How a tool call ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ToolStatus {
    /// Not started.
    Pending,
    /// Running.
    Running,
    /// Finished.
    Completed,
    /// Failed.
    Error,
}

/// One piece of a message.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Part {
    /// The part's id.
    pub id: String,
    /// The message it belongs to.
    pub message_id: String,
    /// The session it belongs to.
    pub session_id: String,
    /// Its position in the message.
    pub ordinal: u32,
    /// What it is.
    pub kind: PartKind,
    /// The text, for text and reasoning parts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// The provider's id for the call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// The tool that was called.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
    /// Raw tool input as received from the model, kept verbatim for display.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_input: Option<String>,
    /// What the tool returned.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_output: Option<String>,
    /// What went wrong.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_error: Option<String>,
    /// How the call ended.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_status: Option<ToolStatus>,
    /// Structured tool output metadata (diffs, diagnostics, exit codes).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_metadata: Option<serde_json::Value>,
    /// When it was created.
    pub created_at: i64,
    /// When it was finished, if it is finished.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_at: Option<i64>,
}

/// A permission the user said "always" to.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedPermission {
    /// The rule's id.
    pub id: String,
    /// The project it belongs to.
    pub project_id: String,
    /// The action it covers.
    pub action: String,
    /// The resource it covers.
    pub resource: String,
    /// When it was saved.
    pub created_at: i64,
}

/// A workspace.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Project {
    /// The project's id.
    pub id: String,
    /// The directory it is.
    pub directory: String,
    /// When it was first seen.
    pub created_at: i64,
}

/// One message plus its parts, in ordinal order.
#[derive(Clone, Debug)]
pub struct MessageWithParts {
    /// The message.
    pub message: Message,
    /// Its parts.
    pub parts: Vec<Part>,
}

/// Aggregated statistics for a project or the whole database.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Stats {
    /// How many sessions.
    pub sessions: u64,
    /// How many messages.
    pub messages: u64,
    /// Tokens spent.
    pub tokens: TokenUsage,
    /// Money spent.
    pub cost: f64,
    /// How many times each tool ran.
    pub tools: HashMap<String, u64>,
}
