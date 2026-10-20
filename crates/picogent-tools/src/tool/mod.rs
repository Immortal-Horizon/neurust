//! The built-in tools.
//!
//! Each module is one tool. They implement the engine's [`Tool`] trait, and
//! the engine knows nothing else about them.
//!
//! The protocol itself — the trait, the context a tool runs in, the helpers
//! every path-taking tool shares — lives in the engine, and is re-exported
//! here so that a tool file reads as one thing rather than as a list of
//! paths into another crate.
//!
//! [`Tool`]: picogent_engine::tool::Tool

pub mod browser;
pub mod edit;
pub mod formatter;
pub mod glob;
pub mod grep;
pub mod patch;
pub mod question;
pub mod read;
pub mod sandbox;
pub mod shell;
pub mod skill;
pub mod task;
pub mod webfetch;
pub mod websearch;
pub mod write;

pub use picogent_engine::tool::{
    Attachment, AttachmentKind, CappedBuffer, Tool, ToolContext, ToolOutput, collect_capped,
    display_path, normalize, object_schema, ok, path_resource, required_param, resolve_path,
};
