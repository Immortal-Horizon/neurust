//! The engine's seam between admitted tool calls and their implementation.
//!
//! The initial executor calls tools in process. A supervised executor can be
//! added behind this interface, but it must use a bounded worker protocol and
//! must never serialize [`super::ToolContext`]. The in-process executor does
//! not provide process isolation or sandboxing.

use super::{Tool, ToolContext, ToolOutput};
use crate::error::Result;
use futures_util::future::BoxFuture;
use serde_json::Value;
use std::sync::Arc;

/// Runs one tool call after the session runner has admitted its permissions.
///
/// Keeping this after admission leaves tool visibility, policy checks,
/// permission prompts, and durable result recording under session control.
pub trait ToolExecutor: Send + Sync {
    /// Execute a selected tool. Implementations must return one bounded result
    /// or an error; the runner remains responsible for recording the outcome.
    fn execute<'a>(
        &'a self,
        tool: Arc<dyn Tool>,
        context: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>>;
}

/// Compatibility executor used unless a host explicitly installs another.
///
/// This preserves current behavior and makes no isolation claim.
#[derive(Default)]
pub struct InProcessToolExecutor;

impl ToolExecutor for InProcessToolExecutor {
    fn execute<'a>(
        &'a self,
        tool: Arc<dyn Tool>,
        context: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move { tool.execute(context, input).await })
    }
}
