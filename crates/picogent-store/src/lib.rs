//! Picogent storage layer: a SQLite database owning sessions, messages, parts,
//! saved permissions and small key/value state.

pub mod events;
pub mod execution;
pub mod inbox;
pub mod messages;
pub mod model;
pub mod permissions;
pub mod project;
pub mod schema;
pub mod sessions;
pub mod store;

pub use events::{EventPage, EventRow};
pub use model::{
    Message, MessageWithParts, Part, PartKind, Project, Role, SavedPermission, Session, Stats, TokenUsage,
    ToolStatus,
};
pub use store::{Error, Result, Store};

pub const VERSION: u32 = schema::VERSION;
