use futures_util::future::BoxFuture;
use neurust_core::error::Result;
use neurust_core::tool::{Tool, ToolContext, ToolOutput, ok};
use serde_json::{Value, json};

struct LookupGreeting;

impl Tool for LookupGreeting {
    fn name(&self) -> &'static str { "lookup_greeting" }
    fn description(&self) -> &'static str { "Return a greeting for a name." }
    fn schema(&self) -> Value { json!({"type":"object", "properties":{"name":{"type":"string"}}}) }
    fn execute<'a>(&'a self, _context: &'a ToolContext, input: Value) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let name = input.get("name").and_then(Value::as_str).unwrap_or("friend");
            ok(format!("Hello, {name}!"))
        })
    }
}

fn main() {
    let tool: Box<dyn Tool> = Box::new(LookupGreeting);
    assert_eq!(tool.name(), "lookup_greeting");
}
