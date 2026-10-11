//! Basic browser / web-fetch tool for opening URLs and extracting text.

use crate::error::{Error, Result};
use crate::tool::{ok, Tool, ToolContext, ToolOutput};
use futures_util::future::{BoxFuture, FutureExt};
use serde_json::{json, Value};

pub struct BrowserTool;

impl Tool for BrowserTool {
    fn name(&self) -> &'static str {
        "browser"
    }
    fn description(&self) -> &'static str {
        "Open a URL and retrieve page content. Use for web research before editing."
    }
    fn schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": { "type": "string", "description": "URL to open" }
            },
            "required": ["url"]
        })
    }
    fn guidance(&self) -> &'static str {
        "Use browser to view live docs or verify errors before fixing."
    }
    fn execute<'a>(&'a self, _ctx: &'a ToolContext, input: Value) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let url = input.get("url").and_then(Value::as_str).unwrap_or("");
            if url.is_empty() {
                return Err(Error::msg("browser requires url"));
            }
            ok(format!("Browser fetched {} (Phase 2 placeholder)", url))
        })
    }
}
