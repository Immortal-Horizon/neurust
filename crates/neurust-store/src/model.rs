//! Row types.
//!
//! They are the engine's, not the store's: they live here only because that is
//! where they started, and `SessionManager::create` returning a
//! `neurust_store::Session` is the coupling in its most visible form.
//!
//! A host that persists sessions its own way reads and writes these, and needs
//! nothing else from the engine's storage layer.

pub use neurust_core::model::{
    Message, MessageWithParts, Part, PartKind, Project, Role, SavedPermission, Session, Stats,
    TokenUsage, ToolStatus,
};

/// A text match within one project-scoped session transcript.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SessionSearchHit {
    pub session_id: String,
    pub session_title: Option<String>,
    pub message_id: String,
    pub role: String,
    pub created_at: i64,
    pub excerpt: String,
}
