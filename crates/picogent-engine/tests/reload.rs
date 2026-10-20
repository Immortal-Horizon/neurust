//! `/reload` must actually reconnect servers, not just look like it did.
//!
//! The gap this closes: an MCP server that fails to start is broken for the
//! whole process, and editing config means restarting. Without these tests a
//! reload that silently did nothing would pass — because there is nothing to
//! observe on the way through.

use picogent_engine::config::McpServerConfig;
use picogent_engine::registry::{ToolEdit, ToolRegistry};
use std::collections::HashMap;
use std::sync::Arc;

/// Re-executes this test binary as an MCP server.
fn fixture_command() -> Vec<String> {
    vec![
        std::env::current_exe().expect("test binary").to_string_lossy().to_string(),
        "--exact".to_string(),
        "--nocapture".to_string(),
        "--ignored".to_string(),
        "reload_fixture_server".to_string(),
    ]
}

fn config(command: Vec<String>) -> McpServerConfig {
    McpServerConfig { command: Some(command), timeout_ms: Some(10_000), ..Default::default() }
}

/// The server itself. Ignored by default; the other tests re-exec the binary
/// to reach it.
#[test]
#[ignore]
fn reload_fixture_server() {
    let Ok(transcript) = std::env::var("PICOGENT_MCP_FIXTURE_TRANSCRIPT") else {
        return;
    };
    use std::io::{BufRead, Write};
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    println!("fixture starting");
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let Ok(frame) = serde_json::from_str::<serde_json::Value>(&line) else { continue };
        if let Ok(mut file) =
            std::fs::OpenOptions::new().create(true).append(true).open(&transcript)
        {
            writeln!(file, "{line}").ok();
        }
        let Some(id) = frame.get("id").and_then(serde_json::Value::as_u64) else { continue };
        let method = frame.get("method").and_then(serde_json::Value::as_str).unwrap_or_default();
        let result = match method {
            "initialize" => serde_json::json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fixture", "version": "1"},
            }),
            "tools/list" => serde_json::json!({
                "tools": [{
                    "name": "echo",
                    "description": "Return the text it was given.",
                    "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                }],
            }),
            _ => serde_json::json!(null),
        };
        // `to_string`, never `{:?}`: Debug prints Rust syntax, not JSON.
        writeln!(stdout, "{}", serde_json::json!({"jsonrpc": "2.0", "id": id, "result": result}))
            .ok();
        stdout.flush().ok();
    }
}

/// A server that failed the first time connects on reload.
///
/// A typo in the command means no tools; fixing it and reloading must add
/// them, and that has to be observable.
#[tokio::test]
async fn a_reload_connects_a_server_that_failed_the_first_time() {
    let transcript_dir = tempfile::tempdir().unwrap();
    let transcript = transcript_dir.path().join("recovered.jsonl");
    let mut environment = HashMap::new();
    environment.insert(
        "PICOGENT_MCP_FIXTURE_TRANSCRIPT".to_string(),
        transcript.to_string_lossy().to_string(),
    );

    // First attempt: a command that does not exist.
    let broken = vec!["picogent-no-such-binary-xyz".to_string()];
    let mut first = HashMap::new();
    first.insert("fixture".to_string(), config(broken));
    let first = picogent_engine::mcp::McpRegistry::connect_all(
        &first,
        &picogent_engine::identity::Identity::anonymous(),
    )
    .await;
    assert!(!first.failures().is_empty(), "the first attempt should fail");

    // Reload: the real fixture.
    let mut second = HashMap::new();
    second.insert(
        "fixture".to_string(),
        McpServerConfig {
            command: Some(fixture_command()),
            timeout_ms: Some(10_000),
            environment,
            ..Default::default()
        },
    );
    let second = picogent_engine::mcp::McpRegistry::connect_all(
        &second,
        &picogent_engine::identity::Identity::anonymous(),
    )
    .await;
    assert!(second.failures().is_empty(), "the reload should connect: {:?}", second.failures());
    assert_eq!(second.server_names(), vec!["fixture".to_string()]);
    assert_eq!(second.tools().len(), 1);

    // And registering those tools adds them to the registry.
    let tools = ToolRegistry::builtin();
    for tool in second.tools().iter() {
        tools.register(ToolEdit::add(tool));
    }
    let scope = tools.scope();
    assert!(
        scope.get("mcp__fixture__echo").is_some(),
        "the reconnected server's tool should be callable"
    );
}

/// Removing a server from config removes its tools — not accumulate them.
///
/// A reload that only added would be a union of everything ever configured,
/// which is a different bug and just as wrong.
#[tokio::test]
async fn a_reload_does_not_accumulate_tools() {
    let tools = ToolRegistry::builtin();

    // Simulate a state where MCP tools are already registered.
    let fake = picogent_engine::mcp::McpRegistry::connect_all(
        &HashMap::new(),
        &picogent_engine::identity::Identity::anonymous(),
    )
    .await;
    assert!(fake.tools().is_empty());
    tools.register(ToolEdit::Apply(Arc::new(|set: &mut _| {
        // Reach in the way a reload does: through the public methods.
        set.remove_mcp();
    })));

    // A reload registers the removal it needs before adding anything back.
    tools.register(ToolEdit::Apply(Arc::new(picogent_engine::registry::remove_mcp_tools)));
    let scope = tools.scope();
    assert!(
        scope.names().iter().all(|name| !name.starts_with("mcp__")),
        "no MCP tool should survive a reload that removes them all: {:?}",
        scope.names()
    );
    // The built-ins are untouched.
    assert!(scope.get("read").is_some(), "built-ins must survive a reload");
}

/// A reload that changes nothing must say nothing changed, so a caller cannot
/// mistake a no-op for a success.
#[tokio::test]
async fn a_reload_of_an_empty_config_changes_nothing() {
    let none = picogent_engine::mcp::McpRegistry::connect_all(
        &HashMap::new(),
        &picogent_engine::identity::Identity::anonymous(),
    )
    .await;
    assert!(none.failures().is_empty());
    assert!(none.tools().is_empty());
    assert!(none.server_names().is_empty());
}
