//! Picogent core: configuration, agents, tools, permissions and the session
//! runner. The crate is transport agnostic — the TUI, the CLI and (later) the
//! HTTP API all talk to the same session surface.

pub mod agent;
pub mod base64_lite;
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
pub mod jsonc;
pub mod log;
pub mod mcp;
pub mod memory;
pub mod mime;
pub mod model;
pub mod permission;
pub mod prompt;
pub mod provider;
pub mod registry;
pub mod retry;
pub mod search;
pub mod session;
pub mod shell;
pub mod skill;
pub mod time;
pub mod tool;
pub mod util;
pub mod vcs;
pub mod yaml_lite;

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
