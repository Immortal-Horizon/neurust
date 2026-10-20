//! End-to-end tests for the session runner. A mock Anthropic-compatible
//! server speaks real SSE so the whole stack is exercised: provider streaming,
//! tool execution, permission gating, persistence and event publication.

use picogent_engine::Bus;
use picogent_engine::catalog::Catalog;
use picogent_engine::config::Config;
use picogent_engine::permission::{Mode, Permissions};
use picogent_engine::provider::registry::Registry;
use picogent_engine::session::{CreateOptions, PromptInput, SessionManager};
use picogent_engine::tool::ToolRegistry;
use picogent_store::inbox::Delivery;
use serde_json::{Value, json};
use std::fmt::Write;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What the mock server should answer with.
///
/// `truncate` is the interesting one: it declares a longer `content-length`
/// than it sends and then hangs up, which is what a connection dying mid-stream
/// looks like to the client. That is the only way to make a failure land
/// *after* some text has streamed, which is exactly the case a retry has to get
/// right.
struct Stub {
    status: u16,
    body: String,
    headers: Vec<(&'static str, String)>,
    truncate: bool,
}

impl From<(u16, String)> for Stub {
    fn from((status, body): (u16, String)) -> Self {
        Stub { status, body, headers: Vec::new(), truncate: false }
    }
}

impl Stub {
    fn ok(body: impl Into<String>) -> Self {
        Stub { status: 200, body: body.into(), headers: Vec::new(), truncate: false }
    }

    fn dropped(body: impl Into<String>) -> Self {
        Stub { status: 200, body: body.into(), headers: Vec::new(), truncate: true }
    }

    fn with_header(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.headers.push((name, value.into()));
        self
    }
}

/// Holds one response until the test releases it, so a turn can be made
/// provably mid-flight instead of relying on a sleep.
struct RequestGate {
    index: usize,
    release: Arc<tokio::sync::Notify>,
}

struct MockServer {
    url: String,
    requests: Arc<Mutex<Vec<Value>>>,
    gate: Arc<Mutex<Option<RequestGate>>>,
}

impl MockServer {
    /// Holds the response to request `index` until the returned notify fires.
    fn hold(&self, index: usize) -> Arc<tokio::sync::Notify> {
        let release = Arc::new(tokio::sync::Notify::new());
        *self.gate.lock().unwrap() = Some(RequestGate { index, release: Arc::clone(&release) });
        release
    }

    /// Waits until request `index` has actually arrived.
    async fn wait_for_request(&self, index: usize) {
        for _ in 0..600 {
            if self.request_count() > index {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("timed out waiting for request {index}");
    }

    /// Starts a server that answers each request with `handler(request, index)`.
    async fn start<F, R>(handler: F) -> MockServer
    where
        F: Fn(&Value, usize) -> R + Send + Sync + 'static,
        R: Into<Stub> + 'static,
    {
        use tokio::io::AsyncReadExt;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let gate: Arc<Mutex<Option<RequestGate>>> = Arc::new(Mutex::new(None));
        let handler = Arc::new(handler);
        let requests_for_task = Arc::clone(&requests);
        let handler_for_task = Arc::clone(&handler);
        let gate_for_task = Arc::clone(&gate);

        tokio::spawn(async move {
            loop {
                let Ok((mut stream, _)) = listener.accept().await else { continue };
                let requests = Arc::clone(&requests_for_task);
                let handler = Arc::clone(&handler_for_task);
                let gate = Arc::clone(&gate_for_task);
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
                        let body =
                            String::from_utf8_lossy(&buffer[body_start..body_start + length])
                                .to_string();
                        let path = head
                            .lines()
                            .next()
                            .and_then(|line| line.split_whitespace().nth(1).map(str::to_string))
                            .unwrap_or_default();
                        if path != "/v1/messages" {
                            write_stub(&mut stream, &Stub::from((404, "not found".to_string())))
                                .await;
                            return;
                        }
                        let request: Value = serde_json::from_str(&body).unwrap_or(Value::Null);
                        let index = {
                            let mut guard = requests.lock().unwrap();
                            guard.push(request.clone());
                            guard.len() - 1
                        };
                        let stub: Stub = handler(&request, index).into();
                        // Hold the response if this request was gated.
                        // `notify_one` stores a permit, so a release that lands
                        // before we get here is not lost.
                        let held = {
                            let guard = gate.lock().unwrap();
                            match guard.as_ref() {
                                Some(gate) if gate.index == index => {
                                    Some(Arc::clone(&gate.release))
                                }
                                _ => None,
                            }
                        };
                        if let Some(release) = held {
                            release.notified().await;
                        }
                        write_stub(&mut stream, &stub).await;
                        return;
                    }
                });
            }
        });

        MockServer { url: format!("http://127.0.0.1:{port}/v1"), requests, gate }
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

async fn write_stub(stream: &mut tokio::net::TcpStream, stub: &Stub) {
    use tokio::io::AsyncWriteExt;

    let reason = if stub.status == 200 { "OK" } else { "ERROR" };
    // A truncated stub promises more than it sends, so the client sees a
    // connection that dies part-way through the body.
    let declared = stub.body.len() + if stub.truncate { 4096 } else { 0 };
    let mut response = format!(
        "HTTP/1.1 {} {}\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n",
        stub.status, reason, declared
    );
    for (name, value) in &stub.headers {
        write!(response, "{name}: {value}\r\n").ok();
    }
    response.push_str("\r\n");
    response.push_str(&stub.body);
    stream.write_all(response.as_bytes()).await.ok();
    stream.flush().await.ok();
}

/// Anthropic SSE frames for one step.
fn sse(frames: &[(&str, Value)]) -> String {
    let mut out = String::new();
    for (event, data) in frames {
        write!(out, "event: {event}\ndata: {}\n\n", data).ok();
    }
    out
}

fn stream_with_tool_call(tool_name: &str, input: &Value) -> String {
    sse(&[
        (
            "message_start",
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 20, "output_tokens": 0}}}),
        ),
        (
            "content_block_start",
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": tool_name}}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": input.to_string()}}),
        ),
        ("content_block_stop", json!({"type": "content_block_stop", "index": 1})),
        (
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 12}}),
        ),
        ("message_stop", json!({"type": "message_stop"})),
    ])
}

fn stream_with_text(text: &str) -> String {
    sse(&[
        (
            "message_start",
            json!({"type": "message_start", "message": {"usage": {"input_tokens": 30, "output_tokens": 0}}}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}}),
        ),
        (
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 8}}),
        ),
        ("message_stop", json!({"type": "message_stop"})),
    ])
}

async fn wait_for_event(bus: &Bus, session_id: &str, kind: &str) -> Value {
    let mut rx = bus.subscribe();
    for _ in 0..600 {
        if let Ok(event) = tokio::time::timeout(Duration::from_millis(100), rx.recv()).await
            && let Ok(event) = event
            && event.kind == kind
            && event.session_id.as_deref() == Some(session_id)
        {
            return event.data;
        }
    }
    panic!("timed out waiting for {kind}");
}

fn config_for(url: &str) -> Config {
    let mut config = Config::default();
    config.model = Some("mock/test-model".to_string());
    config.permissions =
        picogent_engine::config::PermissionSpec(vec![picogent_engine::config::PermissionRule {
            action: "*".to_string(),
            resource: "*".to_string(),
            effect: picogent_engine::config::Effect::Allow,
        }]);
    config.provider.insert(
        "mock".to_string(),
        picogent_engine::config::ProviderConfig {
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
fn manager(
    config: Config,
    workspace: &std::path::Path,
) -> (SessionManager, Bus, Arc<picogent_store::Store>) {
    manager_with_permissions(config, workspace, Mode::DenyAll)
}

/// [`manager`], with the permission mode chosen.
///
/// `DenyAll` answers every request with "reject", so most of these tests are
/// about the permission check and nothing after it. `Bypass` skips permission
/// handling entirely, which is what makes a test about the *agent's* switches
/// meaningful: with permissions out of the way, the only thing that can stop a
/// tool is the agent configuration under test.
fn manager_with_permissions(
    config: Config,
    workspace: &std::path::Path,
    mode: Mode,
) -> (SessionManager, Bus, Arc<picogent_store::Store>) {
    let catalog = Catalog::bundled().clone();
    let registry =
        Registry::build(&config, &catalog, &picogent_engine::identity::Identity::anonymous());
    let store = Arc::new(picogent_store::Store::memory().unwrap());
    let bus = Bus::with_store(1024, Arc::clone(&store));
    let permissions = Arc::new(Permissions::new(
        &config,
        "prj_test",
        &workspace.to_string_lossy(),
        mode,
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
        std::sync::Arc::new(picogent_engine::identity::Identity::anonymous()),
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
            assert!(
                request["messages"][0]["content"][0]["text"].as_str().unwrap().contains("read it")
            );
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
    manager.prompt(&session.id, PromptInput::new("read it".to_string())).await.unwrap();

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
    config.permissions =
        picogent_engine::config::PermissionSpec(vec![picogent_engine::config::PermissionRule {
            action: "read".to_string(),
            resource: "*".to_string(),
            effect: picogent_engine::config::Effect::Allow,
        }]);
    let (manager, bus, _store) = manager(config, dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("run it".to_string())).await.unwrap();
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
    manager.prompt(&session.id, PromptInput::new("go".to_string())).await.unwrap();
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
    manager.prompt(&session.id, PromptInput::new("go".to_string())).await.unwrap();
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
    manager.prompt(&session.id, PromptInput::new("loop".to_string())).await.unwrap();

    tokio::time::sleep(Duration::from_millis(300)).await;
    manager.interrupt(&session.id).await.unwrap();
    let data = wait_for_event(&bus, &session.id, "session.execution.interrupted").await;
    assert_eq!(data["outcome"], "interrupted");
}

async fn manager_history(
    manager: &SessionManager,
    session_id: &str,
) -> Vec<picogent_store::MessageWithParts> {
    // The manager owns the store; read through a fresh session fetch.
    let session = manager.get(session_id).await.unwrap();
    assert!(!session.id.is_empty());
    let store = Arc::clone(&manager.store);
    store.messages_with_parts(session_id, 100).unwrap()
}

// Durable event log

/// A manager whose bus records durable events to disk, so durability can be
/// tested by closing and reopening the database.
fn durable_manager(
    config: Config,
    db_path: &std::path::Path,
    workspace: &std::path::Path,
) -> (SessionManager, Bus, Arc<picogent_store::Store>) {
    let catalog = Catalog::bundled().clone();
    let registry =
        Registry::build(&config, &catalog, &picogent_engine::identity::Identity::anonymous());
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
        std::sync::Arc::new(picogent_engine::identity::Identity::anonymous()),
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
    manager.prompt(&session.id, PromptInput::new("read it")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let kinds = logged_kinds(&store, &session.id);

    // The session predates the turn, so `session.created` legitimately leads.
    assert_eq!(
        kinds.first().map(String::as_str),
        Some("session.created"),
        "the log must begin with session creation: {kinds:?}"
    );

    // Admission must be recorded first, and the execution must be opened before
    // its first delivery. That order is the safe one: a crash between the two
    // would leave a delivered prompt with no execution claim and no evidence,
    // while the reverse leaves the prompt merely pending, for the next turn to
    // pick up.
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
        enqueued < started && started < delivered && delivered < ended,
        "admission must precede the execution, which must precede delivery: {kinds:?}"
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
    manager.prompt(&session.id, PromptInput::new("hi")).await.unwrap();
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
        manager.prompt(&session.id, PromptInput::new("hi")).await.unwrap();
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
    manager.prompt(&session.id, PromptInput::new("read it")).await.unwrap();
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
    manager.prompt(&session.id, PromptInput::new("read it")).await.unwrap();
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
    assert_eq!(before.len(), after.len(), "rebuilt transcript has a different message count");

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
    manager.prompt(&session.id, PromptInput::new("hi")).await.unwrap();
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

/// The Phase 3 exit criterion.
///
/// Three prompts are admitted *while a turn is provably in flight* — the mock
/// server holds its first response until they are all in — and must arrive in
/// the documented order: steers in admission order, then the queued item.
#[tokio::test]
async fn prompts_admitted_during_a_turn_arrive_in_the_documented_order() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("notes.txt"), "hello").unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => (200, stream_with_tool_call("read", &json!({"path": "notes.txt"}))),
        _ => (200, stream_with_text("understood")),
    })
    .await;
    let release = server.hold(0);

    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();

    let prompt = |id: &str, text: &str, queued: bool| PromptInput {
        id: Some(id.to_string()),
        text: text.to_string(),
        delivery: if queued { Delivery::Queue } else { Delivery::Steer },
        ..Default::default()
    };

    manager.prompt(&session.id, prompt("ib_first", "first", false)).await.unwrap();
    server.wait_for_request(0).await;

    // The turn is now blocked mid-flight, so these land during it.
    manager.prompt(&session.id, prompt("ib_steer1", "steer one", false)).await.unwrap();
    manager.prompt(&session.id, prompt("ib_queue", "queued one", true)).await.unwrap();
    manager.prompt(&session.id, prompt("ib_steer2", "steer two", false)).await.unwrap();
    release.notify_one();

    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    // The transcript is the contract: steers first in admission order, queued last.
    let history = store.messages_with_parts(&session.id, 100).unwrap();
    let seen: Vec<String> = history
        .iter()
        .filter(|entry| entry.message.role == picogent_store::Role::User)
        .flat_map(|entry| entry.parts.iter())
        .filter_map(|part| part.text.clone())
        .collect();
    assert_eq!(
        seen,
        vec!["first", "steer one", "steer two", "queued one"],
        "prompts must arrive steers-first, queued item last"
    );

    // The inbox table must match exactly: admitted in order, every mode kept.
    let items = store.inbox_items(&session.id).unwrap();
    let recorded: Vec<(String, &str, String)> = items
        .iter()
        .map(|item| (item.id.clone(), item.delivery.as_str(), item.state().to_string()))
        .collect();
    assert_eq!(
        recorded,
        vec![
            ("ib_first".to_string(), "steer", "delivered".to_string()),
            ("ib_steer1".to_string(), "steer", "delivered".to_string()),
            ("ib_queue".to_string(), "queue", "delivered".to_string()),
            ("ib_steer2".to_string(), "steer", "delivered".to_string()),
        ],
        "the inbox table must show admission order and preserved modes"
    );
}

/// A queued item waits: it must not be delivered while a turn is mid-step.
#[tokio::test]
async fn a_queued_prompt_waits_for_the_turn_to_end() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("notes.txt"), "hello").unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => (200, stream_with_tool_call("read", &json!({"path": "notes.txt"}))),
        _ => (200, stream_with_text("ok")),
    })
    .await;
    let release = server.hold(0);

    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();

    manager.prompt(&session.id, PromptInput::new("first")).await.unwrap();
    server.wait_for_request(0).await;
    manager.queue(&session.id, PromptInput::queued("later")).await.unwrap();

    // While step 1 is still in flight the queued item must be untouched.
    assert_eq!(
        store.inbox_items(&session.id).unwrap()[1].state(),
        "pending",
        "a queued prompt must not be delivered mid-turn"
    );
    release.notify_one();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let seen: Vec<String> = store
        .messages_with_parts(&session.id, 100)
        .unwrap()
        .iter()
        .filter(|entry| entry.message.role == picogent_store::Role::User)
        .flat_map(|entry| entry.parts.iter())
        .filter_map(|part| part.text.clone())
        .collect();
    assert_eq!(seen, vec!["first", "later"]);
    assert!(store.inbox_items(&session.id).unwrap().iter().all(|item| item.state() == "delivered"));
}

/// Cancelling before delivery means the prompt is never sent to the model.
#[tokio::test]
async fn a_cancelled_prompt_is_never_sent() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("hello"))).await;
    let release = server.hold(0);
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("keep")).await.unwrap();
    server.wait_for_request(0).await;
    let cancelled = manager.queue(&session.id, PromptInput::queued("drop me")).await;
    assert!(cancelled.is_ok());

    let pending = store.inbox_items(&session.id).unwrap();
    let drop_id = pending.iter().find(|item| item.payload.contains("drop me")).unwrap().id.clone();
    assert!(manager.cancel_inbox_item(&session.id, &drop_id).unwrap());
    // A second attempt must report honestly rather than pretend it worked.
    assert!(!manager.cancel_inbox_item(&session.id, &drop_id).unwrap());

    release.notify_one();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let seen: Vec<String> = store
        .messages_with_parts(&session.id, 100)
        .unwrap()
        .iter()
        .filter(|entry| entry.message.role == picogent_store::Role::User)
        .flat_map(|entry| entry.parts.iter())
        .filter_map(|part| part.text.clone())
        .collect();
    assert_eq!(seen, vec!["keep"], "a cancelled prompt must not reach the transcript");
    assert_eq!(store.inbox_item(&drop_id, &session.id).unwrap().unwrap().state(), "cancelled");
}

/// Re-routing a pending prompt is recorded, and takes effect immediately.
#[tokio::test]
async fn a_pending_prompt_can_be_re_routed() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("hello"))).await;
    let release = server.hold(0);
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("first")).await.unwrap();
    server.wait_for_request(0).await;
    manager.queue(&session.id, PromptInput::queued("promote me")).await.unwrap();

    let item = store
        .inbox_items(&session.id)
        .unwrap()
        .into_iter()
        .find(|item| item.payload.contains("promote me"))
        .unwrap();
    assert_eq!(item.delivery, Delivery::Queue);
    assert!(manager.set_inbox_delivery(&session.id, &item.id, Delivery::Steer).unwrap());

    release.notify_one();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
    assert_eq!(store.inbox_item(&item.id, &session.id).unwrap().unwrap().delivery, Delivery::Steer);
}

/// Admission is idempotent at the public API too: the same id is one prompt.
#[tokio::test]
async fn resubmitting_a_prompt_id_does_not_duplicate_it() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("hello"))).await;
    let release = server.hold(0);
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    let input =
        PromptInput { id: Some("ib_once".into()), text: "only once".into(), ..Default::default() };
    assert!(manager.admit(&session.id, &input, Delivery::Steer).unwrap().is_some());
    assert!(
        manager.admit(&session.id, &input, Delivery::Steer).unwrap().is_none(),
        "re-admitting the same id must be a no-op"
    );
    release.notify_one();

    manager.resume(&session.id).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let items = store.inbox_items(&session.id).unwrap();
    assert_eq!(items.len(), 1);
    let seen: Vec<String> = store
        .messages_with_parts(&session.id, 100)
        .unwrap()
        .iter()
        .filter(|entry| entry.message.role == picogent_store::Role::User)
        .flat_map(|entry| entry.parts.iter())
        .filter_map(|part| part.text.clone())
        .collect();
    assert_eq!(seen, vec!["only once"]);
}

/// A wrong API key cannot improve on a second identical attempt. The old
/// policy retried it twice first, costing two extra requests and a second of
/// waiting for news the user already had.
#[tokio::test]
async fn an_unauthorized_provider_is_not_retried() {
    let dir = tempfile::tempdir().unwrap();
    let server =
        MockServer::start(|_, _| (401, r#"{"error":{"message":"invalid api key"}}"#.to_string()))
            .await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    let failed = wait_for_event(&bus, &session.id, "session.execution.failed").await;

    assert_eq!(server.request_count(), 1, "a 401 must be reported immediately, not retried");
    assert_eq!(
        store.count_events_of_kind(&session.id, "session.retry.scheduled").unwrap(),
        0,
        "a terminal failure must not schedule a retry"
    );
    assert!(
        failed["error"].as_str().unwrap_or_default().contains("invalid api key"),
        "the user must be told what was actually wrong: {failed}"
    );
}

/// A rate limit is worth waiting out, and the wait is recorded.
#[tokio::test]
async fn a_rate_limited_provider_is_retried() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => Stub::from((429, "slow down".to_string())).with_header("retry-after", "1"),
        _ => Stub::ok(stream_with_text("recovered")),
    })
    .await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    assert_eq!(server.request_count(), 2, "a 429 must be retried once");
    assert_eq!(store.count_events_of_kind(&session.id, "session.retry.scheduled").unwrap(), 1);
    let page = store.events_after(&session.id, 0, 1000).unwrap();
    let retry = page
        .events
        .iter()
        .find(|event| event.kind == "session.retry.scheduled")
        .expect("a retry was scheduled");
    let payload: Value = serde_json::from_str(&retry.payload).unwrap();
    assert_eq!(payload["status"], 429);
    assert_eq!(
        payload["delayMs"], 1000,
        "the server's Retry-After must be honoured over local backoff"
    );
}

/// A retry is a second HTTP request for the *same* logical step. It must not
/// consume the agent's step budget, or a flaky provider silently shortens
/// every turn.
#[tokio::test]
async fn a_retry_is_not_a_second_step() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, index| match index {
        0 => Stub::from((503, "overloaded".to_string())),
        _ => Stub::ok(stream_with_text("recovered")),
    })
    .await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    assert_eq!(server.request_count(), 2, "two physical attempts");
    assert_eq!(
        step_numbers(&store, &session.id),
        vec![1],
        "two attempts are one logical step, not two"
    );
}

/// The step budget belongs to a turn. A second turn in the same session must
/// start again at step 1 — otherwise a long-lived session dies at the step
/// limit and can never be used again.
#[tokio::test]
async fn the_step_budget_resets_between_turns() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("notes.txt"), "hello").unwrap();
    let server = MockServer::start(|_, index| {
        // Every odd-numbered step of every turn asks for a tool, so each turn is
        // two steps long and a shared budget would run out on the third.
        if index % 2 == 0 {
            (200, stream_with_tool_call("read", &json!({"path": "notes.txt"})))
        } else {
            (200, stream_with_text("done"))
        }
    })
    .await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    for text in ["one", "two", "three"] {
        manager.prompt(&session.id, PromptInput::new(text)).await.unwrap();
        wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
    }

    assert_eq!(
        step_numbers(&store, &session.id),
        vec![1, 2, 1, 2, 1, 2],
        "each turn must get a fresh step budget"
    );
}

/// A step that fails mid-stream is retried into the *same* assistant message.
/// The transcript must show one answer, not the failed attempt's half-streamed
/// text followed by the successful attempt's copy of it.
#[tokio::test]
async fn a_retried_step_does_not_double_the_transcript() {
    let dir = tempfile::tempdir().unwrap();
    let answer = "the model will say this twice if the retry is careless";
    let server = MockServer::start(|_, index| match index {
        0 => Stub::dropped(stream_with_text(answer)),
        _ => Stub::ok(stream_with_text(answer)),
    })
    .await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let texts: Vec<String> = store
        .messages_with_parts(&session.id, 100)
        .unwrap()
        .iter()
        .filter(|entry| entry.message.role == picogent_store::Role::Assistant)
        .flat_map(|entry| entry.parts.iter())
        .filter_map(|part| part.text.clone())
        .collect();
    assert_eq!(
        texts,
        vec![answer.to_string()],
        "a retry must replace the failed attempt, not append to it"
    );
}

/// Step numbers in the order they were logged.
fn step_numbers(store: &picogent_store::Store, session_id: &str) -> Vec<i64> {
    store
        .events_after(session_id, 0, 1000)
        .unwrap()
        .events
        .iter()
        .filter(|event| event.kind == "session.step.started")
        .filter_map(|event| {
            serde_json::from_str::<Value>(&event.payload)
                .ok()
                .and_then(|payload| payload.get("step").and_then(|step| step.as_i64()))
        })
        .collect()
}

/// A shutdown is not a completion. The claim must survive so recovery has
/// something to find.
#[tokio::test]
async fn a_shutdown_preserves_the_execution_claim() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("hi"))).await;
    let release = server.hold(0);
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    server.wait_for_request(0).await;
    assert!(store.has_execution_claim(&session.id).unwrap());

    // The actor only drains commands between turns, so this has to reach the
    // running turn through a shared flag rather than the command queue.
    manager.shutdown().await;
    release.notify_one();
    wait_for_event(&bus, &session.id, "session.execution.interrupted").await;

    assert!(
        store.has_execution_claim(&session.id).unwrap(),
        "a shutdown must leave the claim for recovery"
    );
    let page = store.events_after(&session.id, 0, 1000).unwrap();
    let interrupted =
        page.events.iter().find(|event| event.kind == "session.execution.interrupted").unwrap();
    let payload: Value = serde_json::from_str(&interrupted.payload).unwrap();
    assert_eq!(payload["cause"], "shutdown");
}

/// An open session with nothing running is idle. The old check treated "an
/// actor exists" as busy, and an actor waits for commands forever — so every
/// open session looked permanently busy and `await_idle` could never succeed.
#[tokio::test]
async fn an_idle_session_reports_itself_idle() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("hi"))).await;
    let db = dir.path().join("picogent.db");
    let (manager, _bus, _store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    assert!(!manager.is_running(&session.id), "a fresh session is not running");

    tokio::time::timeout(Duration::from_secs(5), manager.await_idle(&session.id))
        .await
        .expect("await_idle must resolve for an idle session")
        .unwrap();
}

/// And it must block while a turn runs, then resolve when it ends — without
/// polling for it.
#[tokio::test]
async fn awaiting_idle_blocks_for_the_turn_then_resolves() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("done"))).await;
    let release = server.hold(0);
    let db = dir.path().join("picogent.db");
    let (manager, bus, _store) = durable_manager(config_for(&server.url), &db, dir.path());
    let manager = Arc::new(manager);

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    server.wait_for_request(0).await;

    let waiter = {
        let manager = Arc::clone(&manager);
        let id = session.id.clone();
        tokio::spawn(async move {
            tokio::time::timeout(Duration::from_secs(10), manager.await_idle(&id))
                .await
                .expect("await_idle must resolve once the turn ends")
        })
    };

    // The turn is genuinely in flight; the signal must not claim otherwise,
    // and a waiter must not be told the session is idle while it is busy.
    assert!(manager.is_running(&session.id), "the turn is mid-flight");
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!waiter.is_finished(), "await_idle must not return mid-turn");

    release.notify_one();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
    waiter.await.unwrap().unwrap();
    assert!(!manager.is_running(&session.id));
}

/// A process that died mid-turn leaves a claim behind. Recovery must find it,
/// reopen the session, and discharge the claim.
#[tokio::test]
async fn an_interrupted_session_is_reopened() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("hi"))).await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    // Exactly what a crash mid-turn leaves: the execution opened, nothing
    // closed it.
    bus.publish(
        picogent_engine::bus::kind::SESSION_EXECUTION_STARTED,
        Some(&session.id),
        json!({}),
    );
    assert!(store.has_execution_claim(&session.id).unwrap());

    let recovered = manager.recover().await.unwrap();
    assert_eq!(recovered.len(), 1);
    assert!(recovered[0].resumed, "a single interruption is recoverable");
    assert!(
        recovered[0].reason.contains("not replayed"),
        "recovery must not claim to have redone the interrupted call: {}",
        recovered[0].reason
    );
    assert!(
        !store.has_execution_claim(&session.id).unwrap(),
        "recovery must discharge the claim, or every later startup re-recovers it"
    );
    assert_eq!(
        store
            .count_events_of_kind(
                &session.id,
                picogent_engine::bus::kind::SESSION_EXECUTION_RECOVERED
            )
            .unwrap(),
        1
    );
}

/// A session that dies mid-turn every time it is touched must eventually be
/// given up on, or it is reopened forever — one doomed execution per startup.
#[tokio::test]
async fn recovery_eventually_gives_up_on_a_poisoned_session() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|_, _| (200, stream_with_text("hi"))).await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    let kind = picogent_engine::bus::kind::SESSION_EXECUTION_STARTED;
    let recovered_kind = picogent_engine::bus::kind::SESSION_EXECUTION_RECOVERED;

    for _ in 0..picogent_engine::session::MAX_RECOVERIES {
        bus.publish(kind, Some(&session.id), json!({}));
        let outcome = manager.recover().await.unwrap();
        assert!(outcome[0].resumed);
    }

    // One more interruption, and recovery has spent its budget.
    bus.publish(kind, Some(&session.id), json!({}));
    let outcome = manager.recover().await.unwrap();
    assert!(!outcome[0].resumed, "recovery must stop after its bound");
    assert!(
        !store.has_execution_claim(&session.id).unwrap(),
        "a session given up on must not stay wedged with a claim"
    );
    assert_eq!(
        store.count_events_of_kind(&session.id, recovered_kind).unwrap(),
        picogent_engine::session::MAX_RECOVERIES,
        "recovery must not keep reopening it"
    );
    // The decision is on the record, not just in memory.
    assert_eq!(
        store
            .count_events_of_kind(&session.id, picogent_engine::bus::kind::SESSION_EXECUTION_FAILED)
            .unwrap(),
        1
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
    manager.prompt(&session.id, PromptInput::new("hi")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;

    let page = manager.replay(&session.id, 0).unwrap();
    let seqs: Vec<i64> = page.events.iter().map(|event| event.seq).collect();
    for (index, seq) in seqs.iter().enumerate() {
        assert_eq!(*seq, index as i64 + 1, "sequence gap at position {index}: {seqs:?}");
    }
    assert_eq!(manager.replay_cursor(&session.id).unwrap(), *seqs.last().unwrap_or(&0));
}

/// Seeding helper: a text message plus its text part.
fn seed_message(
    store: &picogent_store::Store,
    session_id: &str,
    id: &str,
    role: picogent_store::Role,
    created_at: i64,
    text: &str,
    marker: bool,
) {
    let message = picogent_store::Message {
        id: id.to_string(),
        session_id: session_id.to_string(),
        role,
        created_at,
        completed_at: Some(created_at),
        agent_id: None,
        model_ref: None,
        finish: None,
        error: None,
        tokens: Default::default(),
        cost: 0.0,
    };
    store.insert_message(&message).unwrap();
    let mut part = picogent_store::Part {
        id: format!("part_{id}"),
        message_id: id.to_string(),
        session_id: session_id.to_string(),
        ordinal: 0,
        kind: picogent_store::PartKind::Text,
        text: Some(text.to_string()),
        tool_call_id: None,
        tool_name: None,
        tool_input: None,
        tool_output: None,
        tool_error: None,
        tool_status: None,
        tool_metadata: None,
        created_at,
        completed_at: Some(created_at),
    };
    if marker {
        part.tool_metadata = Some(json!({"compaction": true}));
    }
    store.insert_part(&part).unwrap();
}

/// The request must not carry the history a compaction marker already summarizes.
///
/// This is the wiring, not the window. `compact::window()` had a passing unit
/// test and was still never applied: the page was read twice, the windowed copy
/// fed the compaction *decision* and the request was built from the raw page, so
/// the model kept receiving everything the summary stood for. Asserting on the
/// real request body is the only thing that distinguishes "the window works"
/// from "the window is called somewhere".
#[tokio::test]
async fn a_compacted_transcript_is_not_sent_whole() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|request, _| {
        let sent = request["messages"].to_string();
        assert!(!sent.contains("ancient"), "history the summary replaced was sent again: {sent}");
        assert!(sent.contains("THE-SUMMARY"), "the summary itself was dropped: {sent}");
        assert!(sent.contains("recent-two"), "the retained tail was dropped: {sent}");
        (200, stream_with_text("ok"))
    })
    .await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    let t = 1_700_000_000_000;
    for (index, role) in
        [picogent_store::Role::User, picogent_store::Role::Assistant, picogent_store::Role::User]
            .into_iter()
            .enumerate()
    {
        seed_message(
            &store,
            &session.id,
            &format!("msg_old_{index}"),
            role,
            t + index as i64,
            "ancient history",
            false,
        );
    }
    seed_message(
        &store,
        &session.id,
        "msg_marker",
        picogent_store::Role::System,
        t + 100,
        "THE-SUMMARY",
        true,
    );
    seed_message(
        &store,
        &session.id,
        "msg_new_0",
        picogent_store::Role::User,
        t + 200,
        "recent-one",
        false,
    );
    seed_message(
        &store,
        &session.id,
        "msg_new_1",
        picogent_store::Role::Assistant,
        t + 201,
        "recent-two",
        false,
    );

    manager.prompt(&session.id, PromptInput::new("carry on")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
}

/// `instructions: [...]` was parsed, had a dedicated implementation in
/// `instructions::from_config`, and had no callers anywhere in `src/`.
///
/// So the setting validated and serialised and did nothing: someone adding
/// `"instructions": ["docs/HOUSE_STYLE.md"]` got no error and no effect. This
/// asserts on the request the mock server actually received, because a unit
/// test of `from_config` would pass whether or not it is ever called.
#[tokio::test]
async fn a_configured_instruction_file_reaches_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let style = dir.path().join("HOUSE_STYLE.md");
    std::fs::write(&style, "HOUSE-STYLE-MARKER: never use tabs.").unwrap();

    let server = MockServer::start(|request, _| {
        let sent = request["system"].to_string();
        assert!(
            sent.contains("HOUSE-STYLE-MARKER"),
            "the configured instruction file never reached the model: {sent}"
        );
        (200, stream_with_text("ok"))
    })
    .await;
    let db = dir.path().join("picogent.db");
    let mut config = config_for(&server.url);
    config.instructions = vec![style.to_string_lossy().to_string()];
    let (manager, bus, _store) = durable_manager(config, &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
}

/// `username` was parsed and never read.
///
/// Now it reaches the model through the environment section. Asserted on the
/// request the mock server received, because a unit test of `environment_section`
/// would pass whether or not the runner ever builds one.
#[tokio::test]
async fn a_configured_username_reaches_the_model() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|request, _| {
        let sent = request["system"].to_string();
        assert!(sent.contains("The user is: sam"), "the username never reached the model: {sent}");
        (200, stream_with_text("ok"))
    })
    .await;
    let db = dir.path().join("picogent.db");
    let mut config = config_for(&server.url);
    config.username = Some("sam".to_string());
    let (manager, bus, _store) = durable_manager(config, &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
}

/// With no `username` configured, no such line is invented.
///
/// "The user is nobody" is worse than the line being absent: it reads as a fact
/// about a person rather than as missing information.
#[tokio::test]
async fn an_unset_username_invents_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let server = MockServer::start(|request, _| {
        let sent = request["system"].to_string();
        assert!(!sent.contains("The user is"), "a username was fabricated: {sent}");
        (200, stream_with_text("ok"))
    })
    .await;
    let db = dir.path().join("picogent.db");
    let (manager, bus, _store) = durable_manager(config_for(&server.url), &db, dir.path());

    let session = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("hello")).await.unwrap();
    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
}

// An agent's tool switches, enforced

/// DEFECT (fixed) — a tool an agent disabled is refused, not just hidden.
///
/// `agent.tools` filtered `Registry::definitions`, `Registry::guidance` and
/// `skill::applies_to`: what the model was *told*. Nothing checked it on the way
/// in, and `run_tool` resolves by name against a registry the flag never touched
/// — so a model that called a disabled tool anyway got it executed.
///
/// Two things make this a test rather than a demonstration:
///
/// * `Mode::Bypass`, so permissions do not refuse the shell first. Under the
///   usual `DenyAll` a shell call is denied either way, and the agent's switch
///   would look like it worked when in fact a different gate caught it.
/// * A model that calls the tool it was not offered, because a model that
///   cooperates proves nothing about what happens when it does not.
#[tokio::test]
async fn a_tool_disabled_for_the_agent_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    // The observable is a file on disk. With permissions bypassed, the agent's
    // switch is the only thing that can stop this.
    let marker = dir.path().join("ran-anyway.txt");
    let command = format!("echo nope > {}", marker.display());
    let server = MockServer::start(move |request, index| match index {
        0 => {
            // The tool is not advertised -- that part already worked.
            let names: Vec<&str> = request["tools"]
                .as_array()
                .unwrap()
                .iter()
                .filter_map(|t| t["name"].as_str())
                .collect();
            assert!(
                !names.contains(&"shell"),
                "shell should not be offered to an agent that disabled it: {names:?}"
            );
            // ...and the model calls it anyway.
            (200, stream_with_tool_call("shell", &json!({"command": command.clone()})))
        }
        _ => (200, stream_with_text("done")),
    })
    .await;

    let mut config = config_for(&server.url);
    // An agent that may read but may not shell.
    let mut tools = std::collections::HashMap::new();
    tools.insert("shell".to_string(), false);
    config.agent.insert(
        "reader".to_string(),
        picogent_engine::config::AgentConfig { tools, ..Default::default() },
    );
    // The configuration under test, checked here rather than inside the mock
    // server: the server's handler runs in its own task, so a failed assertion
    // in there panics that task and the test still reports success.
    let loaded =
        picogent_engine::agent::load(&config, &picogent_engine::identity::Identity::anonymous());
    let reader =
        picogent_engine::agent::get(&loaded, "reader").expect("the configured agent is missing");
    assert_eq!(
        reader.tools.get("shell"),
        Some(&false),
        "the agent under test does not actually disable shell: {:?}",
        reader.tools
    );

    let (manager, bus, _store) = manager_with_permissions(config, dir.path(), Mode::Bypass);

    let options = CreateOptions { agent: Some("reader".to_string()), ..Default::default() };
    let session = manager.create(options).await.unwrap();
    manager.prompt(&session.id, PromptInput::new("do the thing")).await.unwrap();

    wait_for_event(&bus, &session.id, "session.execution.succeeded").await;
    assert!(
        !marker.exists(),
        "the shell ran despite being disabled for the agent: {}",
        marker.display()
    );

    let history = manager_history(&manager, &session.id).await;
    let error = history
        .iter()
        .flat_map(|entry| entry.parts.iter())
        .find(|part| part.tool_name.as_deref() == Some("shell"))
        .expect("the tool call should still be recorded, as refused");
    assert_eq!(
        error.tool_status,
        Some(picogent_store::ToolStatus::Error),
        "a refused tool must be an error, not a silent success"
    );
    let reason = error.tool_error.as_deref().unwrap_or_default();
    assert!(
        reason.contains("not available to this agent"),
        "the model has to be told why, or it will simply try again: {reason}"
    );
    assert!(
        !reason.contains("permission"),
        "the refusal must name the agent's configuration, not blame the \
         permission the user never refused: {reason}"
    );
}

/// The gate is about *this* agent, so a different agent in the same process
/// still gets the tool.
///
/// Without this, "refused" could be satisfied by taking `shell` out of the shared
/// registry — which would break every other agent in the process, and would make
/// this test pass for the wrong reason.
///
/// Asserted on what each agent is *offered*, not on whether a command ran: the
/// harness runs with `Mode::DenyAll`, so a shell call from the default agent is
/// refused by the permission check before it reaches anything this change
/// touches, and a test asserting a file appeared would be testing permissions.
#[tokio::test]
async fn the_gate_is_per_agent_not_per_process() {
    let dir = tempfile::tempdir().unwrap();
    let offered: std::sync::Arc<std::sync::Mutex<Vec<Vec<String>>>> =
        std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let record = std::sync::Arc::clone(&offered);
    let server = MockServer::start(move |request, _| {
        let names: Vec<String> = request["tools"]
            .as_array()
            .map(|tools| {
                tools.iter().filter_map(|t| t["name"].as_str().map(str::to_string)).collect()
            })
            .unwrap_or_default();
        record.lock().unwrap().push(names);
        (200, stream_with_text("ok"))
    })
    .await;

    let mut config = config_for(&server.url);
    let mut tools = std::collections::HashMap::new();
    tools.insert("shell".to_string(), false);
    config.agent.insert(
        "reader".to_string(),
        picogent_engine::config::AgentConfig { tools, ..Default::default() },
    );
    let (manager, bus, _store) = manager(config, dir.path());

    // The restricted agent first, so its offer is recorded before anything else.
    let restricted = manager
        .create(CreateOptions { agent: Some("reader".to_string()), ..Default::default() })
        .await
        .unwrap();
    manager.prompt(&restricted.id, PromptInput::new("go")).await.unwrap();
    wait_for_event(&bus, &restricted.id, "session.execution.succeeded").await;

    // Then the default agent, which has every tool enabled.
    let open = manager.create(CreateOptions::default()).await.unwrap();
    manager.prompt(&open.id, PromptInput::new("go")).await.unwrap();
    wait_for_event(&bus, &open.id, "session.execution.succeeded").await;

    let offers = offered.lock().unwrap().clone();
    let first = offers.first().expect("the restricted agent's offer");
    let second = offers.last().expect("the default agent's offer");
    assert!(
        !first.contains(&"shell".to_string()),
        "the reader should not be offered shell: {first:?}"
    );
    assert!(second.contains(&"shell".to_string()), "the default agent lost shell: {second:?}");
}
