//! Picogent storage layer: a SQLite database owning sessions, messages, parts,
//! saved permissions and small key/value state.
//!
//! This is the implementation of the engine's durability ports. The engine
//! names the ports; this crate names SQLite. The dependency runs this way and
//! not the other, which is the whole point of the ports.

pub mod events;
pub mod execution;
pub mod inbox;
pub mod instructions;
pub mod messages;
pub mod model;
pub mod permissions;
pub mod ports;
pub mod project;
pub mod schema;
pub mod sessions;
pub mod store;
pub mod usage;

pub use events::{Event, EventPage};
pub use model::{
    Message, MessageWithParts, Part, PartKind, Project, Role, SavedPermission, Session, Stats,
    TokenUsage, ToolStatus,
};
pub use store::{Error, Result, Store, UndoableRevert};
pub use usage::{UsageReport, UsageRow};

pub const VERSION: u32 = schema::VERSION;
