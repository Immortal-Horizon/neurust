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

/// A manager wired to a durable in-memory store.
///
/// The bus must be durable: persistence now happens by projection, so a
/// non-durable bus would broadcast events and write nothing.
fn manager(config: Config, workspace: &std::path::Path) -> (SessionManager, Bus, Arc<picogent_store::Store>) {
    let catalog = Catalog::bundled().clone();
    let registry = Registry::build(&config, &catalog);
    let store = Arc::new(picogent_store::Store::memory().unwrap());
    let bus = Bus::with_store(1024, Arc::clone(&store));
    let permissions = Arc::new(Permissions::new(
        &config,
        "prj_test",
        &workspace.to_string_lossy(),
        Mode::DenyAll,
        bus.clone(),
        Arc::clone(&store),
    ));
    let manager = SessionManager::new(
        Arc::new(config),
        Arc::clone(&store),
        bus.clone(),
        Arc::new(registry),
        Arc::new(ToolRegistry::builtin()),
        permissions,
        workspace.to_path_buf(),
        workspace.to_path_buf(),
    );
    (manager, bus, store)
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

    let (manager, bus, _store) = manager(config_for(&server.url), dir.path());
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

    let mut config = config_for(&server.url);
    // Only reads are permitted.
    config.permissions = picogent_core::config::PermissionSpec(vec![
        picogent_core::config::PermissionRule {
            action: "read".to_string(),
            resource: "*".to_string(),
            effect: picogent_core::config::Effect::Allow,
        },
    ]);
    let (manager, bus, _store) = manager(config, dir.path());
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

    let (manager, bus, _store) = manager(config_for(&server.url), dir.path());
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
    let (manager, bus, _store) = manager(config_for(&server.url), dir.path());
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
    let (manager, bus, _store) = manager(config_for(&server.url), dir.path());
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

// ---------------------------------------------------------------------------
// Durable event log
// ---------------------------------------------------------------------------

/// A manager whose bus records durable events to disk, so durability can be
/// tested by closing and reopening the database.
fn durable_manager(
    config: Config,
    db_path: &std::path::Path,
    workspace: &std::path::Path,
) -> (SessionManager, Bus, Arc<picogent_store::Store>) {
    let catalog = Catalog::bundled().clone();
    let registry = Registry::build(&config, &catalog);
    let store = Arc::new(picogent_store::Store::open(db_path).unwrap());
    let bus = Bus::with_store(1024, Arc::clone(&store));
    let permissions = Arc::new(Permissions::new(
        &config,
        "prj_durable",
        &workspace.to_string_lossy(),
        Mode::DenyAll,
        bus.clone(),
        Arc::clone(&store),
    ));
    let manager = SessionManager::new(
        Arc::new(config),
        Arc::clone(&store),
        bus.clone(),
        Arc::new(registry),
        Arc::new(ToolRegistry::builtin()),
        permissions,
        workspace.to_path_buf(),
        workspace.to_path_buf(),
    );
    (manager, bus, store)
}

fn logged_kinds(store: &picogent_store::Store, session_id: &str) -> Vec<String> {
    store
        .events_after(session_id, 0, 1000)
        .unwrap()
        .events
        .into_iter()
        .map(|event| event.kind)
        .collect()
}

/// A completed turn must leave an ordered record of what happened.
#[tokio::test]
async fn a_turn_is_recorded_in_the_durable_log() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("target.txt"), "contents of the file").unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => (200, stream_with_tool_call("read", &json!({"path": "target.txt"}))),
        _ => (200, stream_with_text("All done.")),
    })
    .await;

    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "read it".into(), attachments: vec![], agent: None })
        .await
        .unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let kinds = logged_kinds(&store, &session.id);

    // The session predates the turn, so `session.created` legitimately leads.
    assert_eq!(
        kinds.first().map(String::as_str),
        Some("session.created"),
        "the log must begin with session creation: {kinds:?}"
    );

    // Admission must be recorded before delivery, which must precede execution.
    let position = |needle: &str| kinds.iter().position(|kind| kind == needle);
    let (Some(enqueued), Some(delivered), Some(started), Some(ended)) = (
        position("session.inbox.enqueued"),
        position("session.inbox.delivered"),
        position("session.execution.started"),
        position("session.execution.succeeded"),
    ) else {
        panic!("the turn is missing admission or execution facts: {kinds:?}");
    };
    assert!(
        enqueued < delivered && delivered < started && started < ended,
        "admission must precede delivery, which must precede execution: {kinds:?}"
    );

    // Both steps are recorded, in order, and the turn ends last.
    assert_eq!(
        kinds.iter().filter(|kind| *kind == "session.step.started").count(),
        2,
        "a tool call means two steps: {kinds:?}"
    );
    assert_eq!(
        kinds.last().map(String::as_str),
        Some("session.execution.succeeded"),
        "the turn must end with its completion: {kinds:?}"
    );

    // Every tool call and its result are recorded.
    assert!(kinds.contains(&"session.tool.called".to_string()), "{kinds:?}");
}

/// Streaming deltas are not facts. Logging one per token would be ruinous and
/// replaying a delta stream is meaningless.
#[tokio::test]
async fn streaming_deltas_never_reach_the_log() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("streamed answer"))).await;

    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "hi".into(), attachments: vec![], agent: None })
        .await
        .unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    assert_eq!(
        store.count_events(Some("session.text.delta")).unwrap(),
        0,
        "text deltas must not be persisted"
    );
    assert_eq!(
        store.count_events(Some("session.reasoning.delta")).unwrap(),
        0,
        "reasoning deltas must not be persisted"
    );
}

/// The whole point: a closed process leaves a readable record.
#[tokio::test]
async fn the_log_survives_reopening_the_database() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("done"))).await;
    let db = dir.path().join("picogent.db");

    let session_id;
    let before;
    {
        let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());
        let session = manager.create(CreateOptions::default()).await.unwrap();
        manager
            .prompt(&session.id, PromptInput { id: None, text: "hi".into(), attachments: vec![], agent: None })
            .await
            .unwrap();
        wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
        session_id = session.id.clone();
        before = logged_kinds(&store, &session.id);
    }

    // A fresh handle on the same file: nothing in memory is involved.
    let reopened = picogent_store::Store::open(&db).unwrap();
    let after = logged_kinds(&reopened, &session_id);
    assert_eq!(before, after, "the log must survive the process");
    assert!(!after.is_empty(), "the turn should have left a record");
}

/// Replay is a cursor, not a timestamp: resuming returns only what is new.
#[tokio::test]
async fn replay_resumes_from_a_cursor() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => (200, stream_with_tool_call("read", &json!({"path": "target.txt"}))),
        _ => (200, stream_with_text("done")),
    })
    .await;
    std::fs::write(dir.path().join("target.txt"), "body").unwrap();

    let db = dir.path().join("picogent.db");
    let (manager, bus, _store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "read it".into(), attachments: vec![], agent: None })
        .await
        .unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let full = manager.replay(&session.id, 0).unwrap();
    assert!(full.cursor > 0, "the cursor must advance");

    let tail = manager.replay(&session.id, full.cursor).unwrap();
    assert!(tail.events.is_empty(), "nothing new past the cursor");
    assert_eq!(tail.cursor, full.cursor, "an idle cursor must not regress");

    // Replaying from zero twice must be identical.
    let again = manager.replay(&session.id, 0).unwrap();
    let first: Vec<_> = full.events.iter().map(|event| event.id.clone()).collect();
    let second: Vec<_> = again.events.iter().map(|event| event.id.clone()).collect();
    assert_eq!(first, second, "replay must be deterministic");
}

/// The whole point of projection: the read model must be reconstructible from
/// the log alone. Delete every projected row, replay the events, and the
/// transcript must come back identical.
#[tokio::test]
async fn the_transcript_rebuilds_from_the_log_alone() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("target.txt"), "contents of the file").unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => (200, stream_with_tool_call("read", &json!({"path": "target.txt"}))),
        _ => (200, stream_with_text("All done.")),
    })
    .await;

    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(
            &session.id,
            PromptInput { id: None, text: "read it".into(), attachments: vec![], agent: None },
        )
        .await
        .unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let before = store.messages_with_parts(&session.id, 100).unwrap();
    assert!(before.len() >= 3, "expected a transcript, got {} messages", before.len());
    assert!(before.iter().flat_map(|e| &e.parts).any(|p| p.tool_name.as_deref() == Some("read")));

    // Wipe the projection. The log is untouched.
    store.clear_projection(&session.id).unwrap();
    assert_eq!(
        store.projected_message_count(&session.id).unwrap(),
        0,
        "the projection should be empty"
    );

    let applied = manager.rebuild_from_log(&session.id).unwrap();
    assert!(applied > 0, "rebuild applied no events");

    let after = store.messages_with_parts(&session.id, 100).unwrap();
    assert_eq!(
        before.len(),
        after.len(),
        "rebuilt transcript has a different message count"
    );

    // Compare the shapes, not the ids' incidental ordering.
    let shape = |history: &[picogent_store::MessageWithParts]| -> Vec<(String, String, Option<String>, Option<String>)> {
        history
            .iter()
            .flat_map(|entry| {
                entry.parts.iter().map(move |part| {
                    (
                        format!("{:?}", entry.message.role),
                        format!("{:?}", part.kind),
                        part.tool_status.as_ref().map(|s| format!("{s:?}")),
                        part.text.clone(),
                    )
                })
            })
            .collect()
    };
    assert_eq!(
        shape(&before),
        shape(&after),
        "the rebuilt transcript differs from the projected one"
    );

    // The tool's arguments and result must survive the rebuild too.
    let tool_after = after
        .iter()
        .flat_map(|entry| entry.parts.iter())
        .find(|part| part.tool_name.as_deref() == Some("read"))
        .expect("tool part after rebuild");
    assert!(tool_after.tool_input.as_deref().unwrap().contains("target.txt"));
    assert!(tool_after.tool_output.as_deref().unwrap().contains("contents of the file"));
}

/// Rebuilding twice must be idempotent, or replay would duplicate history.
#[tokio::test]
async fn rebuilding_twice_is_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("hello"))).await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "hi".into(), attachments: vec![], agent: None })
        .await
        .unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    manager.rebuild_from_log(&session.id).unwrap();
    let once = store.messages_with_parts(&session.id, 100).unwrap();
    manager.rebuild_from_log(&session.id).unwrap();
    let twice = store.messages_with_parts(&session.id, 100).unwrap();

    assert_eq!(once.len(), twice.len(), "rebuild duplicated history");
    assert_eq!(
        once.iter().flat_map(|e| &e.parts).count(),
        twice.iter().flat_map(|e| &e.parts).count(),
        "rebuild duplicated parts"
    );
}

/// Sequences must be dense: a gap means a lost or double-counted fact.
#[tokio::test]
async fn log_sequences_are_dense() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("done"))).await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, _store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager
        .prompt(&session.id, PromptInput { id: None, text: "hi".into(), attachments: vec![], agent: None })
        .await
        .unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let page = manager.replay(&session.id, 0).unwrap();
    let seqs: Vec<i64> = page.events.iter().map(|event| event.seq).collect();
    for (index, seq) in seqs.iter().enumerate() {
        assert_eq!(*seq, index as i64 + 1, "sequence gap at position {index}: {seqs:?}");
    }
    assert_eq!(
        manager.replay_cursor(&session.id).unwrap(),
        *seqs.last().unwrap_or(&0)
    );
}
