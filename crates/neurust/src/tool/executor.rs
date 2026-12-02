//! The engine's seam between admitted tool calls and their implementation.
//!
//! The compatibility executor calls tools in process only when they do not
//! declare a worker contract. A supervised executor must use a bounded worker
//! protocol and must never serialize [`super::ToolContext`]. In-process calls
//! do not provide process isolation or sandboxing.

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

/// Compatibility executor for tools without a worker contract.
///
/// Tools with a worker contract fail closed until the host installs an
/// executor that runs them through an isolated worker. This executor makes no
/// isolation claim for tools that remain in process.
#[derive(Default)]
pub struct InProcessToolExecutor;

impl ToolExecutor for InProcessToolExecutor {
    fn execute<'a>(
        &'a self,
        tool: Arc<dyn Tool>,
        context: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            reject_unisolated_worker(tool.as_ref())?;
            tool.execute(context, input).await
        })
    }
}

fn reject_unisolated_worker(tool: &dyn super::Tool) -> Result<()> {
    if tool.worker_spec().is_some() {
        return Err(crate::error::Error::tool(
            tool.name(),
            "requires an isolated worker, but this host has not configured one",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::worker::WorkerTool;
    use crate::tool::{NetworkAccess, ToolContext};
    use serde_json::{Value, json};

    struct WorkerToolFixture(bool);

    impl crate::tool::Tool for WorkerToolFixture {
        fn name(&self) -> &'static str {
            "worker_fixture"
        }

        fn description(&self) -> &'static str {
            "fixture"
        }

        fn worker_spec(&self) -> Option<WorkerTool> {
            self.0.then_some(WorkerTool::WebFetch {
                default_timeout_ms: 5_000,
                user_agent: "fixture".to_owned(),
            })
        }

        fn schema(&self) -> Value {
            json!({"type": "object"})
        }

        fn network_access(&self, _ctx: &ToolContext, _input: &Value) -> NetworkAccess {
            NetworkAccess::None
        }

        fn execute<'a>(
            &'a self,
            _ctx: &'a ToolContext,
            _input: Value,
        ) -> BoxFuture<'a, Result<ToolOutput>> {
            Box::pin(async { Ok(ToolOutput::default()) })
        }
    }

    #[test]
    fn worker_contract_cannot_fall_back_to_in_process_execution() {
        let tool = WorkerToolFixture(true);
        let error = reject_unisolated_worker(&tool).unwrap_err();
        assert!(error.to_string().contains("requires an isolated worker"));
    }

    #[test]
    fn tools_without_worker_contract_remain_compatible() {
        reject_unisolated_worker(&WorkerToolFixture(false)).unwrap();
    }
}
