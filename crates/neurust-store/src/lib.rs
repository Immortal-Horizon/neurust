//! SQLite storage for the engine's durability ports: sessions, messages, parts,
//! saved permissions and small key/value state.
//!
//! This is the implementation of the engine's durability ports. The engine
//! names the ports; this crate names SQLite. The dependency runs this way and
//! not the other, which is the whole point of the ports.
//!
//! ## Example
//!
//! A host opens the database, hands the engine a handle over it, and can check
//! its implementation against the engine's conformance suite:
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use neurust_core::conformance;
//! use neurust_store::ports;
//! use neurust_store::Store;
//! use std::sync::Arc;
//!
//! let store = Arc::new(Store::memory()?);
//! let storage = ports::storage(&store);
//!
//! // The suite is the contract: it panics on the first thing this
//! // implementation gets wrong.
//! conformance::all(
//!     storage.log().as_ref(),
//!     storage.transcript().as_ref(),
//!     storage.inbox().as_ref(),
//!     storage.state().as_ref(),
//!     storage.permissions().as_ref(),
//! );
//!
//! // The engine sees only the ports.
//! let event = storage.log().append("ses_1", "session.created", "{}")?;
//! assert_eq!(event.seq, 1);
//! # Ok(())
//! # }
//! ```

pub mod events;
pub mod execution;
pub mod inbox;
pub mod instructions;
pub mod messages;
pub mod model;
pub mod permissions;
pub mod ports;
pub mod project;
pub mod scheduled_tasks;
pub mod schema;
pub mod sessions;
pub mod store;
pub mod usage;

pub use events::{Event, EventPage};
pub use model::{
    Message, MessageWithParts, Part, PartKind, Project, Role, SavedPermission, Session,
    SessionSearchHit, Stats, TokenUsage, ToolStatus,
};
pub use store::{Error, Result, Store, UndoableRevert};
pub use usage::{UsageReport, UsageRow};

pub const VERSION: u32 = schema::VERSION;
