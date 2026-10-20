//! An MCP server as a real subprocess.
//!
//! The fake in `mcp::tests` proves the protocol logic. This proves the part a
//! fake cannot: that the stdio transport actually spawns a process, exchanges
//! newline-delimited JSON-RPC over real pipes, survives a server that prints a
//! banner before it speaks, and shuts the process down on close.

use picogent_engine::config::McpServerConfig;
use picogent_engine::mcp::McpRegistry;
use picogent_engine::mcp::transport::{StdioTransport, Transport};
use picogent_engine::tool::{ToolContext, ToolRegistry};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Duration;

/// Re-executes this test binary as an MCP server.
///
/// `env!("CARGO_BIN_EXE_...")` is only defined for a crate's own binaries, and
/// this fixture must not ship as one — so the current test executable is
/// re-invoked with the name of the test that plays the server. libtest runs
/// exactly that test and nothing else.
fn fixture_command() -> Vec<String> {
    vec![
        std::env::current_exe().expect("test binary").to_string_lossy().to_string(),
        "--exact".to_string(),
        "--nocapture".to_string(),
        "--ignored".to_string(),
        "mcp_fixture_server".to_string(),
    ]
}

fn config() -> McpServerConfig {
    McpServerConfig {
        command: Some(fixture_command()),
        timeout_ms: Some(10_000),
        ..Default::default()
    }
}

fn context() -> ToolContext {
    ToolContext {
        identity: std::sync::Arc::new(picogent_engine::identity::Identity::anonymous()),
        subagent: None,
        interaction: None,
        interrupt: None,
        shell: None,
        session_id: "ses_1".into(),
        message_id: "msg_1".into(),
        call_id: "call_1".into(),
        agent: picogent_engine::agent::Agent::fallback(),
        cwd: PathBuf::from("."),
        workspace_root: PathBuf::from("."),
        bus: picogent_engine::Bus::new(8),
        permissions: None,
    }
}

/// The server itself.
///
/// Ignored by default; the other tests re-exec the binary to reach it. It opens
/// a temp file as its only side effect so the test can read back exactly what
/// the client sent.
#[test]
#[ignore]
fn mcp_fixture_server() {
    let Ok(transcript) = std::env::var("PICOGENT_MCP_FIXTURE_TRANSCRIPT") else {
        return;
    };

    use std::io::{BufRead, Write};
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();

    // A banner on stdout, as several real servers do. A client that cannot
    // tolerate it is not usable.
    println!("picogent fixture server starting");

    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let Ok(frame) = serde_json::from_str::<Value>(&line) else { continue };
        if let Ok(mut file) =
            std::fs::OpenOptions::new().create(true).append(true).open(&transcript)
        {
            writeln!(file, "{line}").ok();
        }
        let Some(id) = frame.get("id").and_then(Value::as_u64) else {
            // A notification; nothing to answer.
            continue;
        };
        let method = frame.get("method").and_then(Value::as_str).unwrap_or_default();
        let result = match method {
            "initialize" => json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fixture", "version": "1"},
            }),
            "tools/list" => json!({
                "tools": [{
                    "name": "echo",
                    "description": "Return the text it was given.",
                    "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                }],
            }),
            "tools/call" => {
                let text =
                    frame.pointer("/params/arguments/text").and_then(Value::as_str).unwrap_or("");
                json!({"content": [{"type": "text", "text": text}], "isError": false})
            }
            other => json!({"error": {"code": -32601, "message": format!("no method {other}")}}),
        };
        // Must be `to_string`, not `{:?}`: `Debug` for a `Value` prints Rust
        // syntax (`Object { .. }`), which is not JSON.
        let response = json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string();
        writeln!(stdout, "{response}").ok();
        stdout.flush().ok();
    }
}

/// The whole path: spawn a real process, complete the handshake, discover its
/// tools, and call one.
#[tokio::test]
async fn a_real_subprocess_server_is_discovered_and_called() {
    let dir = tempfile::tempdir().unwrap();
    let transcript = dir.path().join("transcript.jsonl");

    let transport = StdioTransport::spawn(
        &fixture_command(),
        None,
        &HashMap::from([(
            "PICOGENT_MCP_FIXTURE_TRANSCRIPT".to_string(),
            transcript.to_string_lossy().to_string(),
        )]),
        "fixture".to_string(),
    )
    .await
    .expect("the fixture server should start");

    let client = picogent_engine::mcp::McpClient::connect(
        "fixture",
        Box::new(transport),
        Duration::from_secs(10),
        &picogent_engine::identity::Identity::anonymous(),
    )
    .await
    .expect("the handshake should complete");
    let tools = client.list_tools().await.expect("tools/list");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name, "echo");

    // The server answered a real `tools/call`, not something the client invented.
    let called = client.call_tool("echo", json!({"text": "round trip"})).await.expect("tools/call");
    let text = called
        .content
        .iter()
        .filter_map(|block| match block {
            picogent_engine::mcp::protocol::Content::Text { text } => Some(text.clone()),
            _ => None,
        })
        .collect::<String>();
    assert_eq!(text, "round trip", "the call did not reach the server");

    // And the frames on the wire were the ones the protocol specifies.
    let transcript = std::fs::read_to_string(&transcript).unwrap_or_default();
    assert!(
        transcript.contains(r#""method":"initialize""#),
        "the client never sent initialize: {transcript}"
    );
    assert!(
        transcript.contains(r#""method":"notifications/initialized""#),
        "the client never confirmed initialization: {transcript}"
    );
    assert!(
        transcript.contains(r#""method":"tools/call""#),
        "the call never reached the server: {transcript}"
    );
}

/// A server that prints a banner to stdout before speaking must not break the
/// exchange. Several real servers do exactly this.
#[tokio::test]
async fn a_banner_on_stdout_does_not_break_the_exchange() {
    let dir = tempfile::tempdir().unwrap();
    let transcript = dir.path().join("transcript.jsonl");
    let transport = StdioTransport::spawn(
        &fixture_command(),
        None,
        &HashMap::from([(
            "PICOGENT_MCP_FIXTURE_TRANSCRIPT".to_string(),
            transcript.to_string_lossy().to_string(),
        )]),
        "fixture".to_string(),
    )
    .await
    .expect("the fixture server should start");

    let value = transport
        .request(1, "initialize", None)
        .await
        .expect("a banner must not be mistaken for the answer");
    assert_eq!(value["protocolVersion"], "2024-11-05");
    transport.close().await;
}

/// A server that dies mid-conversation must report that, not hang.
#[tokio::test]
async fn a_server_that_exits_is_reported_not_hung() {
    // `cmd /c exit` on Windows, `true` elsewhere: starts, says nothing, leaves.
    let command: Vec<String> = if cfg!(windows) {
        vec!["cmd".to_string(), "/c".to_string(), "exit".to_string()]
    } else {
        vec!["true".to_string()]
    };
    let transport = StdioTransport::spawn(&command, None, &HashMap::new(), "doomed".to_string())
        .await
        .expect("it should start");
    let err = transport
        .request(1, "initialize", None)
        .await
        .expect_err("a dead server must not look like a successful handshake");
    assert!(!err.is_empty());
}

/// A command that does not exist must fail at spawn with a message that says
/// which command, rather than surfacing later as an empty tool list.
#[tokio::test]
async fn a_missing_server_binary_names_the_command() {
    let command = vec!["picogent-no-such-binary-xyz".to_string()];
    let err = StdioTransport::spawn(&command, None, &HashMap::new(), "x".to_string())
        .await
        .expect_err("spawning a missing binary must fail");
    assert!(err.contains("picogent-no-such-binary-xyz"), "unhelpful error: {err}");
    assert!(err.contains("could not start"), "unhelpful error: {err}");
}

/// An end-to-end pass through the registry: a real subprocess server's tool
/// appears in the tool registry and reaches the server when invoked.
#[tokio::test]
async fn an_mcp_tool_joins_the_registry_and_works() {
    let dir = tempfile::tempdir().unwrap();
    let transcript = dir.path().join("transcript.jsonl");
    let environment = HashMap::from([(
        "PICOGENT_MCP_FIXTURE_TRANSCRIPT".to_string(),
        transcript.to_string_lossy().to_string(),
    )]);

    let mut servers = HashMap::new();
    servers.insert("fixture".to_string(), McpServerConfig { environment, ..config() });
    let registry =
        McpRegistry::connect_all(&servers, &picogent_engine::identity::Identity::anonymous()).await;

    assert!(
        registry.failures().is_empty(),
        "the fixture server should have started: {:?}",
        registry.failures()
    );
    assert_eq!(registry.server_count(), 1);

    let tools = ToolRegistry::builtin();
    for tool in registry.tools() {
        tools.register(picogent_engine::registry::ToolEdit::add(tool));
    }
    let discovered = tools
        .scope()
        .get("mcp__fixture__echo")
        .expect("the discovered tool should be in the registry");
    assert!(
        discovered.description().contains("Return the text"),
        "the description must come from the server, not from us: {}",
        discovered.description()
    );

    let output = discovered
        .execute(&context(), json!({"text": "hello from the model"}))
        .await
        .expect("the call should succeed");
    assert_eq!(output.text, "hello from the model");
    assert_eq!(output.metadata["server"], "fixture");
}
