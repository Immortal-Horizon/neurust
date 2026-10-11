//! Minimal MCP (Model Context Protocol) tool adapter.

use crate::error::{Error, Result};
use crate::tool::{ok, Tool, ToolContext, ToolOutput};
use futures_util::future::{BoxFuture, FutureExt};
use serde_json::{json, Value};

pub struct McpTool;

impl Tool for McpTool {
    fn name(&self) -> &'static str {
        "mcp"
    }
    fn description(&self) -> &'static str {
        "Call an external MCP server via JSON-RPC. Provide server_url and method."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "server_url": { "type": "string", "description": "MCP server endpoint" },
                "method": { "type": "string" },
                "params": { "type": "object" }
            },
            "required": ["server_url", "method"]
        })
    }
    fn guidance(&self) -> &'static str {
        "Use mcp to invoke external tools registered via Model Context Protocol."
    }
    fn execute<'a>(&'a self, _ctx: &'a ToolContext, input: Value) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let url = input.get("server_url").and_then(Value::as_str).unwrap_or("http://localhost:3000");
            let method = input.get("method").and_then(Value::as_str).unwrap_or("call");
            ok(format!("MCP call to {} / {} (Phase 2 placeholder)", url, method))
        })
    }
}
