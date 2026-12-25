//! The engine: an agentic loop, and the protocol around it.
//!
//! It knows how to run a turn, read the configuration, offer the model some
//! tools, gate what it may do, stream the answer back, keep the transcript,
//! and it knows nothing else. It does not know its own name, where its files
//! go, which tools exist, or how anything is stored. A host supplies persistence
//! capabilities through [`log::Storage`].
//!
//! ## The capabilities a host provides
//!
//! - **An [`identity`](identity::Identity)**: the name, the version and the
//!   paths. Two hosts in one process get two identities and share nothing.
//! - **[Persistence ports](log)**: event log, transcript, inbox, key/value
//!   state, saved permissions, instruction state, and session policy. The
//!   engine names the traits and none of the implementation's database types.
//! - **[A tool set](registry::ToolRegistry)**: what the model may call.
//! - **Optional workspace services**: repository and instruction context are
//!   disabled for workspaceless sessions.
//!
//! ## Example
//!
//! The whole of it, over the engine's own in-memory ports:
//!
//! ```ignore
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use neurust_core::bus::Bus;
//! use neurust_core::catalog::Catalog;
//! use neurust_core::config::Config;
//! use neurust_core::identity::Identity;
//! use neurust_core::memory::Memory;
//! use neurust_core::permission::{Mode, Permissions};
//! use neurust_providers::provider::registry::Registry;
//! use neurust_core::session::{CreateOptions, SessionManager};
//! use neurust_core::tool::ToolRegistry;
//! use std::sync::Arc;
//!
//! // Who the host is.
//! let identity = Arc::new(Identity::anonymous());
//!
//! // Where it keeps what it knows. The engine's own implementation keeps
//! // nothing; a host supplies its own.
//! let memory = Arc::new(Memory::new());
//! let storage = neurust_core::memory::storage(&memory);
//!
//! // What it is allowed to do.
//! let config = Arc::new(Config::default());
//! let bus = Bus::with_log(64, storage.log().clone());
//! let permissions = Arc::new(Permissions::new(
//!     &config,
//!     "prj_1",
//!     "/w",
//!     Mode::DenyAll,
//!     bus.clone(),
//!     storage.permissions().clone(),
//! ));
//!
//! // And the manager that runs the turns.
//! let manager = SessionManager::new(
//!     Arc::clone(&config),
//!     Arc::clone(&storage),
//!     bus,
//!     Arc::new(Registry::build(&config, Catalog::bundled(), &identity)),
//!     Arc::new(ToolRegistry::new(Vec::new())),
//!     permissions,
//!     std::path::PathBuf::from("/w"),
//!     std::path::PathBuf::from("/w"),
//!     identity,
//! );
//!
//! let tokio = tokio::runtime::Runtime::new()?;
//! let session = tokio.block_on(manager.create(CreateOptions::default()))?;
//! assert!(!session.id.is_empty());
//! # Ok(())
//! # }
//! ```

pub mod agent;
pub mod bus;
pub mod catalog;
pub mod command;
pub mod config;
pub mod conformance;
pub mod credential;
pub mod error;
pub mod id;
pub mod identity;
pub mod instructions;
pub mod interaction;
pub mod log;
pub mod memory;
pub mod mime;
pub mod model;
pub mod permission;
pub mod prompt;
pub mod provider;
pub mod registry;
mod retry;
pub mod sandbox;
pub mod session;
pub mod skill;
mod spill;
pub mod time;
pub mod tool;
mod util;
pub mod vcs;
pub mod workspace;

pub use agent::Agent;
pub use bus::Bus;
pub use catalog::{Catalog, ModelRef};
pub use config::{Config, Effect, PermissionRule};
pub use error::{Error, Result};
pub use identity::{Identity, Paths};
pub use log::{
    Archived, Delivery, Event, EventLog, EventPage, ExecutionClaim, Inbox, InboxItem,
    InstructionState, Projection, ProjectionSink, State, Storage, Transcript, UndoableRevert,
};
pub use model::{
    Message, MessageWithParts, Part, PartKind, Project, Role, SavedPermission, Session, Stats,
    TokenUsage, ToolStatus,
};
pub use permission::{Permissions, Reply, Request as PermissionRequest};
