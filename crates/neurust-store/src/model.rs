//! Row types.
//!
//! They are the engine's, not the store's: today they live here only because
//! that is where they started, and `SessionManager::create` returning a
//! `neurust_store::Session` is the coupling in its most visible form.
//!
//! A host that persists sessions its own way reads and writes these, and needs
//! nothing else from the engine's storage layer.

pub use neurust::model::{
    Message, MessageWithParts, Part, PartKind, Project, Role, SavedPermission, Session, Stats,
    TokenUsage, ToolStatus,
};
