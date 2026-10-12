//! End-to-end tests for the session runner. A mock Anthropic-compatible
//! server speaks real SSE so the whole stack is exercised: provider streaming,
//! tool execution, permission gating, persistence and event publication.

use picogent_core::catalog::Catalog;
use picogent_core::config::Config;
use picogent_core::permission::{Mode, Permissions};
use picogent_core::provider::registry::Registry;
use picogent_core::session::{CreateOptions, PromptInput, SessionManager};
use picogent_core::tool::ToolRegistry;
use picogent_core::Bus;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;

struct MockServer {
    url: String,
    requests: Arc<Mutex<Vec<Value>>>,
}

impl MockServer {
    /// Starts a server that answers each request with `handler(request, index)`.
    async fn start<F>(handler: F) -> MockServer
    where
        F: Fn(&Value, usize) -> (u16, String) + Send + Sync + 'static,
    {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let handler = Arc::new(handler);
        let requests_for_task = Arc::clone(&requests);
        let handler_for_task = Arc::clone(&handler);

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else { continue };
                let requests = Arc::clone(&requests_for_task);
                let handler = Arc::clone(&handler_for_task);
                tokio::spawn(async move {
                    let mut buffer = Vec::new();
                    let mut chunk = [0u8; 8192];
                    loop {
                        let Ok(read) = stream.read(&mut chunk).await else { return };
                        if read == 0 {
                            return;
                        }
                        buffer.extend_from_slice(&chunk[..read]);
                        let Some(split) = find_head_end(&buffer) else {
                            if buffer.len() > 1 << 20 {
                                return;
                            }
                            continue;
                        };
                        let head = String::from_utf8_lossy(&buffer[..split]).to_string();
                        let length = content_length(&head);
                        let body_start = split + 4;
                        while buffer.len() < body_start + length {
                            let Ok(read) = stream.read(&mut chunk).await else { return };
                            if read == 0 {
                                return;
                            }
                            buffer.extend_from_slice(&chunk[..read]);
                        }
                        let body = String::from_utf8_lossy(&buffer[body_start..body_start + length]).to_string();
                        let path = head
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1).map(str::to_string))
                            .unwrap_or_default();
                        if path != "/v1/messages" {
                            write_response(&mut stream, 404, "not found").await;
                            return;
                        }
                        let request: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                        let index = {
                            let mut guard = requests.lock().unwrap();
                            guard.push(request.clone());
                            guard.len() - 1
                        };
                        let (status, body) = handler(&request, index);
                        write_response(&mut stream, status, &body).await;
                        return;
                    }
                });
            }
        });

        MockServer { url: format!("http://127.0.0.1:{port}/v1"), requests }
    }

    fn request(&self, index: usize) -> Value {
        self.requests.lock().unwrap()[index].clone()
    }

    fn request_count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }
}

fn find_head_end(buffer: &[u8]) -> Option<usize> {
    let needle = b"\r\n\r\n";
    buffer.windows(4).position(|window| window == needle)
}

fn content_length(head: &str) -> usize {
    head.lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            if name.eq_ignore_ascii_case("content-length") {
                value.trim().parse::<usize>().ok()
            } else {
                None
            }
        })
        .unwrap_or(0)
}

async fn write_response(stream: &mut tokio::net::TcpStream, status: u16, body: &str) {
    use tokio::io::AsyncWriteExt;

    let reason = if status == 200 { "OK" } else { "ERROR" };
    let response = format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(response.as_bytes()).await.ok();
    stream.flush().await.ok();
}

/// Anthropic SSE frames for one step.
fn sse(frames: &[(&str, Value)]) -> String {
    let mut out = String::new();
    for (event, data) in frames {
        out.push_str(&format!("event: {event}\ndata: {}\n\n", data));
    }
    out
}

fn stream_with_tool_call(tool_name: &str, input: &Value) -> String {
    sse(&[
        ("message_start", json!({"type": "message_start", "message": {"usage": {"input_tokens": 20, "output_tokens": 0}}})),
        (
            "content_block_start",
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": tool_name}}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": input.to_string()}}),
        ),
        ("content_block_stop", json!({"type": "content_block_stop", "index": 1})),
        ("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 12}})),
        ("message_stop", json!({"type": "message_stop"})),
    ])
}

fn stream_with_text(text: &str) -> String {
    sse(&[
        ("message_start", json!({"type": "message_start", "message": {"usage": {"input_tokens": 30, "output_tokens": 0}}})),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ),
        ("message_delta", json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 8}})),
        ("message_stop", json!({"type": "message_stop"})),
    ])
}

async fn wait_for_event(bus: &Bus, session_id: &str, kind: &str) -> Value {
    let mut rx = bus.subscribe();
    for _ in 0..600 {
        if let Ok(event) = tokio::time::timeout(Duration::from_millis(100), rx.recv()).await {
            if let Ok(event) = event {
                if event.kind == kind && event.session_id.as_deref() == Some(session_id) {
                    return event.data;
                }
            }
        }
    }
    panic!("timed out waiting for {kind}");
}

fn config_for(url: &str) -> Config {
    let mut config = Config::default();
    config.model = Some("mock/test-model".to_string());
    config.permissions = picogent_core::config::PermissionSpec(vec![
        picogent_core::config::PermissionRule {
            action: "*".to_string(),
            resource: "*".to_string(),
            effect: picogent_core::config::Effect::Allow,
        },
    ]);
    config.provider.insert(
        "mock".to_string(),
        picogent_core::config::ProviderConfig {
            api: Some("anthropic".to_string()),
            base_url: Some(url.to_string()),
            ..Default::default()
        },
    );
    config
}

fn manager(config: Config, bus: Bus, workspace: &std::path::Path) -> SessionManager {
    let catalog = Catalog::bundled().clone();
    let registry = Registry::build(&config, &catalog);
    let store = Arc::new(picogent_store::Store::memory().unwrap());
    let permissions = Arc::new(Permissions::new(
        &config,
        "prj_test",
        &workspace.to_string_lossy(),
        Mode::DenyAll,
        bus.clone(),
        Arc::clone(&store),
    ));
    SessionManager::new(
        Arc::new(config),
        store,
        bus,
        Arc::new(registry),
        Arc::new(ToolRegistry::builtin()),
        permissions,
        workspace.to_path_buf(),
        workspace.to_path_buf(),
    )
}

#[tokio::test]
async fn runs_a_tool_and_reports_the_result() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("target.txt"), "contents of the file").unwrap();
    let server = MockServer::start(|request, index| match index {
        0 => {
            // The first step must offer the built-in tools.
            assert!(request["tools"].as_array().unwrap().iter().any(|tool| tool["name"] == "read"));
            assert!(request["messages"][0]["content"][0]["text"].as_str().unwrap().contains("read it"));
            (200, stream_with_tool_call("read", &json!({"path": "target.txt"})))
        }
        _ => {
            // The second step must carry the tool result back to the model.
            // Wire order is: user prompt, assistant tool_use, user tool_result.
            let text = request["messages"][2]["content"][0]["content"].as_str().unwrap_or_default();
            assert!(text.contains("contents of the file"), "tool result missing: {text}");
            // The model must also still see the arguments it supplied.
            let input = &request["messages"][1]["content"][0]["input"];
            assert_eq!(input["path"], json!("target.txt"), "tool arguments lost between steps");
            (200, stream_with_text("The file contains the expected text."))
        }
    })
    .await;

    let bus = Bus::new(256);
    let manager = manager(config_for(&server.url), bus.clone(), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(
            &session.id,
            PromptInput { id: None, text: "read it".to_string(), attachments: vec![], agent: None },
        )
        .await
        .unwrap();

    let data = wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
    assert_eq!(data["outcome"], "succeeded");
    assert_eq!(server.request_count(), 2);

    let history = manager_history(&manager, &session.id).await;
    // Two assistant messages: the tool-calling step and the final one.
    let assistants: Vec<_> = history
        .iter()
        .filter(|entry| entry.message.role == picogent_store::Role::Assistant)
        .collect();
    let tool_step = assistants.first().expect("assistant message");
    let tool_part = tool_step
        .parts
        .iter()
        .find(|part| part.tool_name.as_deref() == Some("read"))
        .expect("read tool part");
    assert_eq!(tool_part.tool_status, Some(picogent_store::ToolStatus::Completed));
    assert!(tool_part.tool_output.as_deref().unwrap().contains("contents of the file"));

    let final_step = assistants.last().expect("final assistant message");
    let text_part = final_step
        .parts
        .iter()
        .find(|part| part.kind == picogent_store::PartKind::Text)
        .expect("text part");
    assert_eq!(text_part.text.as_deref(), Some("The file contains the expected text."));
    assert!(final_step.message.tokens.input >= 20, "usage should be recorded");
    assert!(final_step.message.finish.is_some());
}

#[tokio::test]
async fn denied_permissions_surface_as_tool_errors() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => (200, stream_with_tool_call("shell", &json!({"command": "echo hi"}))),
        _ => (200, stream_with_text("I could not run that.")),
    })
    .await;

    let bus = Bus::new(256);
    let mut config = config_for(&server.url);
    // Only reads are permitted.
    config.permissions = picogent_core::config::PermissionSpec(vec![
        picogent_core::config::PermissionRule {
            action: "read".to_string(),
            resource: "*".to_string(),
            effect: picogent_core::config::Effect::Allow,
        },
    ]);
    let manager = manager(config, bus.clone(), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "run it".to_string(), attachments: vec![], agent: None })
        .await
        .unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let history = manager_history(&manager, &session.id).await;
    let tool_part = history
        .iter()
        .flat_map(|entry| entry.parts.iter())
        .find(|part| part.tool_name.as_deref() == Some("shell"))
        .expect("shell part");
    assert_eq!(tool_part.tool_status, Some(picogent_store::ToolStatus::Error));
    let error_text = tool_part.tool_error.clone().unwrap_or_default();
    assert!(error_text.contains("permission denied"), "unexpected error: {error_text}");
    assert_eq!(tool_part.tool_metadata.as_ref().unwrap()["denied"], true);
}

#[tokio::test]
async fn unknown_tools_are_reported_to_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => (200, stream_with_tool_call("nonexistent", &json!({}))),
        _ => (200, stream_with_text("Sorry.")),
    })
    .await;

    let bus = Bus::new(256);
    let manager = manager(config_for(&server.url), bus.clone(), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "go".to_string(), attachments: vec![], agent: None })
        .await
        .unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let history = manager_history(&manager, &session.id).await;
    let tool_part = history
        .iter()
        .flat_map(|entry| entry.parts.iter())
        .find(|part| part.tool_name.as_deref() == Some("nonexistent"))
        .expect("tool part");
    assert_eq!(tool_part.tool_status, Some(picogent_store::ToolStatus::Error));
    assert!(tool_part.tool_error.as_deref().unwrap().contains("unknown tool"));
}

#[tokio::test]
async fn provider_failures_fail_the_turn() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (500, "boom".to_string())).await;
    let bus = Bus::new(256);
    let manager = manager(config_for(&server.url), bus.clone(), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "go".to_string(), attachments: vec![], agent: None })
        .await
        .unwrap();
    let data = wait_for_event(&bus, &session.id, "session.execution.failed").await;
    assert_eq!(data["outcome"], "failed");
    assert!(data["error"].as_str().unwrap().contains("boom"));
}

#[tokio::test]
async fn interrupts_stop_the_loop() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| {
        // Always ask for a tool, so the loop would run forever.
        (200, stream_with_tool_call("read", &json!({"path": "missing.txt"})))
    })
    .await;
    let bus = Bus::new(256);
    let manager = manager(config_for(&server.url), bus.clone(), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "loop".to_string(), attachments: vec![], agent: None })
        .await
        .unwrap();

    tokio::time::sleep(Duration::from_millis(300)).await;
    manager.interrupt(&session.id).await.unwrap();
    let data = wait_for_event(&bus, &session.id, "session.execution.interrupted").await;
    assert_eq!(data["outcome"], "interrupted");
}

async fn manager_history(manager: &SessionManager, session_id: &str) -> Vec<picogent_store::MessageWithParts> {
    // The manager owns the store; read through a fresh session fetch.
    let session = manager.get(session_id).await.unwrap();
    assert!(!session.id.is_empty());
    let store = Arc::clone(&manager.store);
    store.messages_with_parts(session_id, 100).unwrap()
}

