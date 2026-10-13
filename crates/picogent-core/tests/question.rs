//! The `question` tool, end to end.
//!
//! The unit tests prove the channel works and the validation is right. This
//! file proves the thing that actually matters: that a model can call `question`
//! inside a real turn, the turn waits, an answer arrives, and the *next* request
//! to the model carries the answer — so the agent continues on it rather than
//! asking again or carrying on as though it had been told something.

use std::sync::Arc;
use std::time::Duration;

use picogent_core::bus::{kind, Bus};
use picogent_core::interaction::{Interaction, Outcome};
use picogent_core::permission::{Mode, Permissions};
use picogent_core::provider::registry::Registry;
use picogent_core::session::{CreateOptions, PromptInput, SessionManager};
use picogent_core::tool::ToolRegistry;
use picogent_core::{Catalog, Config};
use picogent_store::Store;
use serde_json::{json, Value};
use tokio::sync::Mutex;

// ---------------------------------------------------------------------------
// A mock Anthropic-compatible server that asks, then answers.
// ---------------------------------------------------------------------------

fn sse(events: &[(&str, Value)]) -> String {
    let mut out = String::new();
    for (name, data) in events {
        out.push_str(&format!("event: {name}\ndata: {data}\n\n"));
    }
    out
}

/// A plain text answer, for the step that finishes the turn.
fn says(text: &str) -> String {
    sse(&[
        ("message_start", json!({"type": "message_start", "message": {"usage": {"input_tokens": 30, "output_tokens": 0}}})),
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

/// A step that calls `question` and nothing else.
fn asks(question: &str) -> String {
    // Built with `json!` and serialised rather than interpolated into a string
    // literal: a question containing a quote or a brace would otherwise reach
    // the mock as invalid JSON and the test would fail for the wrong reason.
    let input = json!({
        "questions": [{
            "question": question,
            "options": [
                { "label": "postgres (Recommended)" },
                { "label": "sqlite" }
            ]
        }]
    })
    .to_string();

    sse(&[
        ("message_start", json!({"type": "message_start", "message": {"usage": {"input_tokens": 30, "output_tokens": 0}}})),
        (
            "content_block_start",
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "toolu_q", "name": "question", "input": {}}}),
        ),
        (
            "content_block_delta",
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": input}}),
        ),
        (
            "message_delta",
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 8}}),
        ),
        ("message_stop", json!({"type": "message_stop"})),
    ])
}

struct Mock {
    url: String,
    bodies: Arc<Mutex<Vec<String>>>,
}

impl Mock {
    /// Answers the first step with `first`, and every later step with `then`.
    async fn start(first: String, then: &'static str) -> Mock {
        let bodies = Arc::new(Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let sink = Arc::clone(&bodies);
        let first_cell = Arc::new(Mutex::new(Some(first)));
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                let sink = Arc::clone(&sink);
                let first_cell = Arc::clone(&first_cell);
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buffer: Vec<u8> = Vec::new();
                    let mut chunk = [0u8; 8192];
                    // Read the whole request before answering. Replying after
                    // the headers alone resets the connection and surfaces as a
                    // transport failure that looks nothing like the mock's bug.
                    let body = loop {
                        let Ok(read) = socket.read(&mut chunk).await else { return };
                        if read == 0 {
                            return;
                        }
                        buffer.extend_from_slice(&chunk[..read]);
                        let text = String::from_utf8_lossy(&buffer).to_string();
                        let Some(head_end) = text.find("\r\n\r\n") else { continue };
                        let length = text[..head_end]
                            .lines()
                            .find(|line| line.to_ascii_lowercase().starts_with("content-length:"))
                            .and_then(|line| line.split(':').nth(1))
                            .and_then(|value| value.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        let start = head_end + 4;
                        if buffer.len() >= start + length {
                            break String::from_utf8_lossy(&buffer[start..start + length]).to_string();
                        }
                    };

                    sink.lock().await.push(body);
                    let payload = match first_cell.lock().await.take() {
                        Some(first) => first,
                        None => says(then),
                    };
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    socket.write_all(response.as_bytes()).await.ok();
                    socket.flush().await.ok();
                });
            }
        });
        Mock { url, bodies }
    }

    async fn requests(&self) -> Vec<String> {
        self.bodies.lock().await.clone()
    }
}

struct Harness {
    manager: SessionManager,
    bus: Bus,
    store: Arc<Store>,
    chat: Arc<Interaction>,
}

fn harness(url: &str) -> Harness {
    let mut config = Config::default();
    // A named provider rather than a `provider/model@url` suffix: the Anthropic
    // dialect requires an auth header, and a bare base_url does not add one.
    config.model = Some("mock/test-model".to_string());
    config.provider.insert(
        "mock".to_string(),
        picogent_core::config::ProviderConfig {
            api: Some("anthropic".to_string()),
            base_url: Some(url.to_string()),
            ..Default::default()
        },
    );
    let config = Arc::new(config);
    let store = Arc::new(Store::memory().unwrap());
    let bus = Bus::with_store(1024, Arc::clone(&store));
    // AutoAccept, so a permission prompt is not what these tests exercise.
    let permissions = Arc::new(Permissions::new(
        &config,
        "prj_q",
        "/w",
        Mode::AutoAccept,
        bus.clone(),
        Arc::clone(&store),
    ));
    let manager = SessionManager::new(
        Arc::clone(&config),
        Arc::clone(&store),
        bus.clone(),
        Arc::new(Registry::build(&config, &Catalog::bundled())),
        Arc::new(ToolRegistry::builtin()),
        permissions,
        std::path::PathBuf::from("/w"),
        std::path::PathBuf::from("/w"),
    );
    let chat = Arc::clone(&manager.interaction);
    chat.set_answerable(true);
    Harness { manager, bus, store, chat }
}

/// Runs one turn, answering every question with `reply`, and waits for it to end.
///
/// `prompt` only enqueues — the actor runs the turn — so waiting is done on the
/// bus rather than on the future. Subscribing *before* prompting matters: a
/// broadcast receiver sees only events published after it exists, so a turn that
/// finished first would be one this helper silently missed.
async fn turn(
    harness: &Harness,
    session: &str,
    text: &str,
    reply: impl Fn(&str) -> Outcome,
) -> Vec<Value> {
    let mut events = harness.bus.subscribe();
    harness
        .manager
        .prompt(session, PromptInput::new(text))
        .await
        .expect("the prompt should be admitted");

    let mut asked = Vec::new();
    for _ in 0..600 {
        match tokio::time::timeout(Duration::from_millis(100), events.recv()).await {
            Ok(Ok(event)) if event.session_id.as_deref() == Some(session) => {
                if event.kind == kind::QUESTION_ASKED {
                    let id = event.data["id"].as_str().unwrap_or_default().to_string();
                    asked.push(event.data.clone());
                    harness.chat.answer(&id, reply(&id)).await;
                } else if event.kind == kind::SESSION_EXECUTION_SUCCEEDED {
                    return asked;
                } else if event.kind == kind::SESSION_EXECUTION_FAILED {
                    panic!("the turn failed: {}", event.data["error"]);
                }
            }
            Ok(Ok(_)) | Ok(Err(_)) | Err(_) => {}
        }
    }
    panic!("timed out waiting for the turn to finish");
}

fn text_of(store: &Store, session: &str) -> String {
    store
        .transcript(session, None, 500)
        .unwrap()
        .into_iter()
        .map(|entry| {
            entry
                .parts
                .iter()
                .filter_map(|part| part.text.clone())
                .collect::<Vec<_>>()
                .join("")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------------------
// The loop
// ---------------------------------------------------------------------------

/// The whole point: the model asks, the turn waits, the answer comes back, and
/// the model continues on it.
#[tokio::test]
async fn a_turn_continues_on_the_answer_to_a_question() {
    let mock = Mock::start(asks("Which database should this use?"), "using postgres as you said").await;
    let harness = harness(&mock.url);
    let session = harness.manager.create(CreateOptions::default()).await.expect("create").id;

    turn(&harness, &session, "set up persistence", |_| {
        Outcome::Answered(vec!["postgres (Recommended)".to_string()])
    })
    .await;

    // The answer reached the model: the second request carries it.
    let requests = mock.requests().await;
    assert_eq!(requests.len(), 2, "the turn should have taken two steps:\n{:#?}", requests);
    assert!(
        requests[1].contains("postgres (Recommended)"),
        "the second request does not carry the answer:\n{}",
        requests[1]
    );

    // And the turn finished on the model's own words.
    assert!(
        text_of(&harness.store, &session).contains("using postgres as you said"),
        "the turn did not continue"
    );
}

/// Both options the model offered must reach the front end, and the recommended
/// one must stay identifiable — a form that lost the options is a form the user
/// cannot use the recommendation for.
#[tokio::test]
async fn the_question_carries_its_options_and_the_recommendation() {
    let mock = Mock::start(asks("Which database?"), "done").await;
    let harness = harness(&mock.url);
    let session = harness.manager.create(CreateOptions::default()).await.expect("create").id;

    let asked = turn(&harness, &session, "db?", |_| Outcome::Cancelled).await;
    assert_eq!(asked.len(), 1, "expected exactly one question");

    let questions = asked[0]["questions"].as_array().expect("questions array");
    assert_eq!(questions.len(), 1);
    assert_eq!(questions[0]["question"], "Which database?");
    let options = questions[0]["options"].as_array().expect("options array");
    assert_eq!(options.len(), 2);
    assert_eq!(options[0]["label"], "postgres (Recommended)");
    assert_eq!(options[1]["label"], "sqlite");
}

/// A dismissal is not a refusal, and the model is told so.
///
/// The reference tunnels cancellation specifically so the model never reads "the
/// user declined to answer" — a decision they never made — as though they had
/// refused. Same rule here.
#[tokio::test]
async fn dismissing_a_question_tells_the_model_it_was_not_refused() {
    let mock = Mock::start(asks("Which database?"), "carrying on").await;
    let harness = harness(&mock.url);
    let session = harness.manager.create(CreateOptions::default()).await.expect("create").id;

    turn(&harness, &session, "db?", |_| Outcome::Cancelled).await;

    let requests = mock.requests().await;
    assert_eq!(requests.len(), 2, "{:#?}", requests);
    let second = &requests[1];
    assert!(
        second.contains("did not refuse") || second.contains("without answering"),
        "a dismissal was not reported as such:\n{second}"
    );
    assert!(
        !second.contains("permission denied"),
        "a dismissal was reported as a refusal:\n{second}"
    );
}

/// Stopping the turn while the form is up must end the turn.
///
/// A test written for something else found this: the pending sender sits behind
/// an `Arc`, so the waiter had no way out and `Esc` would do nothing for as
/// long as the form was on screen.
#[tokio::test]
async fn interrupting_a_pending_question_ends_the_turn() {
    let mock = Mock::start(asks("Which database?"), "never reached").await;
    let harness = harness(&mock.url);
    let session = harness.manager.create(CreateOptions::default()).await.expect("create").id;

    let mut events = harness.bus.subscribe();
    harness
        .manager
        .prompt(&session, PromptInput::new("db?"))
        .await
        .expect("the prompt should be admitted");

    // Wait until the question is genuinely up, then stop the turn.
    tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            if let Ok(event) = events.recv().await {
                if event.kind == kind::QUESTION_ASKED {
                    break;
                }
            }
        }
    })
    .await
    .expect("the question was never asked");
    assert_eq!(harness.chat.list().await.len(), 1, "nothing is waiting to be answered");

    // Stop the turn the way `Esc` does.
    harness
        .manager
        .interrupt(&session)
        .await
        .expect("interrupt should be accepted");

    // The turn must end on its own, unanswered.
    let ended = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            match events.recv().await {
                Ok(event)
                    if event.session_id.as_deref() == Some(session.as_str())
                        && matches!(
                            event.kind.as_str(),
                            k if k == kind::SESSION_EXECUTION_SUCCEEDED
                                || k == kind::SESSION_EXECUTION_FAILED
                                || k == kind::SESSION_EXECUTION_INTERRUPTED
                        ) =>
                {
                    return true
                }
                Ok(_) => {}
                Err(_) => return false,
            }
        }
    })
    .await;

    assert!(
        matches!(ended, Ok(true)),
        "a turn waiting on a question could not be stopped: {ended:?}"
    );
    assert!(
        harness.chat.list().await.is_empty(),
        "the stopped question was left waiting"
    );
}

/// A question nobody can answer must not hang the turn, and must say so.
///
/// This is the `picogent run` case: no front end. The answer has to be that
/// nobody was asked — not silence, and not an invented answer.
#[tokio::test]
async fn a_headless_run_reports_that_nobody_was_there() {
    let mock = Mock::start(asks("Which database?"), "moving on").await;
    let harness = harness(&mock.url);
    let session = harness.manager.create(CreateOptions::default()).await.expect("create").id;

    // Nobody answers this time: the front end is absent, which is what `picogent
    // run` looks like.
    harness.chat.set_answerable(false);

    let mut events = harness.bus.subscribe();
    harness
        .manager
        .prompt(&session, PromptInput::new("db?"))
        .await
        .expect("the prompt should be admitted");

    // The turn must finish even though nothing can answer.
    let finished = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            match events.recv().await {
                Ok(event)
                    if event.session_id.as_deref() == Some(session.as_str())
                        && matches!(
                            event.kind.as_str(),
                            k if k == kind::SESSION_EXECUTION_SUCCEEDED
                                || k == kind::SESSION_EXECUTION_FAILED
                        ) =>
                {
                    return true;
                }
                Ok(_) => {}
                Err(_) => return false,
            }
        }
    })
    .await;

    assert!(
        matches!(finished, Ok(true)),
        "a headless run hung on a question nobody could answer"
    );

    // And the model is told the question went unanswered, so it does not invent
    // an answer and carry on as though it had been given one.
    let requests = mock.requests().await;
    assert_eq!(requests.len(), 2, "the turn should still have taken two steps:\n{:#?}", requests);
    assert!(
        requests[1].contains("Do not assume"),
        "the model was not told the question went unanswered:\n{}",
        requests[1]
    );
    assert!(
        !requests[1].contains("postgres (Recommended)") || requests[1].contains("Do not assume"),
        "an unanswered question was reported as an answer:\n{}",
        requests[1]
    );
}

/// The tool is in the registry, and asking is not gated by a permission.
///
/// Both matter: a tool nobody is offered cannot be used, and one behind a
/// permission prompt puts "may I ask you something?" in front of every question.
#[test]
fn the_tool_is_offered_and_ungated() {
    let registry = ToolRegistry::builtin();
    let tool = registry.get("question").expect("`question` is not in the builtin registry");
    assert!(
        !tool.requires_permission(),
        "`question` is gated by a permission prompt"
    );
    assert!(!tool.description().is_empty(), "the model has nothing to read");
    let schema = tool.schema();
    assert_eq!(schema["properties"]["questions"]["minItems"], 1);
}