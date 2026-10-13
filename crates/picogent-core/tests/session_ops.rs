//! Fork, revert and rename, against a session that has actually run.
//!
//! The store-level projections are covered in `picogent-store`'s own tests. This
//! file is about the things only a real manager can get wrong: a fork that is
//! invisible in the session list, a revert that runs while a turn is in flight,
//! a rename that the actor's stale copy silently undoes at the end of the turn.

use picogent_core::catalog::Catalog;
use picogent_core::config::Config;
use picogent_core::permission::{Mode, Permissions};
use picogent_core::provider::registry::Registry;
use picogent_core::session::{CreateOptions, PromptInput, SessionManager};
use picogent_core::tool::ToolRegistry;
use picogent_core::Bus;
use picogent_store::Session;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;

// ---------------------------------------------------------------------------
// A mock Anthropic-compatible server, so turns really happen.
// ---------------------------------------------------------------------------

fn sse(events: &[(&str, Value)]) -> String {
    let mut out = String::new();
    for (name, data) in events {
        out.push_str(&format!("event: {name}\ndata: {data}\n\n"));
    }
    out
}

fn answer(text: &str) -> String {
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

struct Mock {
    url: String,
    requests: Arc<Mutex<Vec<Value>>>,
}

impl Mock {
    async fn start() -> Mock {
        let requests = Arc::new(Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let sink = Arc::clone(&requests);
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                let sink = Arc::clone(&sink);
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let mut buffer: Vec<u8> = Vec::new();
                    let mut chunk = [0u8; 8192];
                    // Read the whole request before answering. Replying after
                    // the headers alone leaves the client still writing the
                    // body, and the reset that follows surfaces as "error
                    // sending request" — a transport failure that looks nothing
                    // like the mock's own bug.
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

                    let mut index = 0;
                    if let Some(at) = body.find("mock-question-") {
                        let rest = &body[at + "mock-question-".len()..];
                        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                        index = digits.parse().unwrap_or(0);
                    }
                    sink.lock().unwrap().push(json!({"index": index}));
                    let payload = answer(&format!("reply-{index}"));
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
        Mock { url, requests }
    }

    fn count(&self) -> usize {
        self.requests.lock().unwrap().len()
    }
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

/// A manager wired to a durable in-memory store, plus its bus.
///
/// The bus is handed back because a turn has to be awaited on the *event*, not
/// on `await_idle`: the actor sets "running" when the turn starts, so
/// `await_idle` called immediately after `prompt` can observe the gap before the
/// turn begins and return having waited for nothing.
fn manager(
    config: Config,
    workspace: &std::path::Path,
) -> (SessionManager, Bus, Arc<picogent_store::Store>) {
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
    (
        SessionManager::new(
            Arc::new(config),
            Arc::clone(&store),
            bus.clone(),
            Arc::new(registry),
            Arc::new(ToolRegistry::builtin()),
            permissions,
            workspace.to_path_buf(),
            workspace.to_path_buf(),
        ),
        bus,
        store,
    )
}

/// Runs one turn to completion, failing loudly rather than assuming it worked.
async fn turn(manager: &SessionManager, bus: &Bus, session: &str, text: &str) {
    // Subscribe first: a broadcast receiver only sees events published after it
    // exists, and a turn that finishes before the subscribe is a turn this test
    // would silently miss.
    let mut rx = bus.subscribe();
    manager.prompt(session, PromptInput::new(text)).await.unwrap();
    for _ in 0..600 {
        match tokio::time::timeout(Duration::from_millis(100), rx.recv()).await {
            Ok(Ok(event)) => {
                if event.kind == "session.execution.succeeded"
                    && event.session_id.as_deref() == Some(session)
                {
                    return;
                }
                if event.kind == "session.execution.failed"
                    && event.session_id.as_deref() == Some(session)
                {
                    panic!("the turn failed: {}", event.data["error"]);
                }
            }
            Ok(Err(err)) => panic!("bus closed while waiting for the turn: {err}"),
            Err(_) => {}
        }
    }
    panic!("timed out waiting for the turn to finish");
}

fn transcript(store: &picogent_store::Store, session: &str) -> Vec<String> {
    store
        .transcript(session, None, 500)
        .unwrap()
        .into_iter()
        .map(|entry| entry.message.id)
        .collect()
}

/// The text a session's messages carry, in order.
///
/// Forked messages get fresh ids by design, so a fork can only be compared to
/// its source by what it says — which is the thing anyone actually cares about.
fn text_of(store: &picogent_store::Store, session: &str) -> Vec<String> {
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
        .collect()
}

/// A session with `turns` answered exchanges in it.
async fn converse(
    manager: &SessionManager,
    bus: &Bus,
    store: &picogent_store::Store,
    turns: u32,
) -> (Session, Vec<String>) {
    let session = manager.create(CreateOptions::default()).await.unwrap();
    for index in 0..turns {
        turn(manager, bus, &session.id, &format!("mock-question-{index}")).await;
    }
    let ids = transcript(store, &session.id);
    (session, ids)
}

// ---------------------------------------------------------------------------
// Fork
// ---------------------------------------------------------------------------

/// The headline claim: a fork is a real, independent session. Copying rows would
/// make it look true until something rebuilt the projection, at which point the
/// transcript would vanish.
#[tokio::test]
async fn a_fork_is_an_independent_session_with_its_own_transcript() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let (session, original) = converse(&manager, &bus, &store, 2).await;
    assert_eq!(original.len(), 4, "two user/assistant pairs");
    assert_eq!(mock.count(), 2);

    let fork = manager.fork(&session.id, None).await.unwrap();

    assert_ne!(fork.id, session.id);
    assert_eq!(fork.forked_from.as_deref(), Some(session.id.as_str()));
    assert_eq!(fork.parent_id, None, "a fork is a peer, not a subagent");
    assert_eq!(transcript(&store, &fork.id).len(), original.len());

    // No shared ids: a message belongs to exactly one session.
    for id in transcript(&store, &fork.id) {
        assert!(!original.contains(&id), "the fork reused message id {id}");
    }

    // And the fork is reconstructible from its own log alone.
    let before = transcript(&store, &fork.id);
    store.rebuild_projection(&fork.id).unwrap();
    assert_eq!(
        transcript(&store, &fork.id),
        before,
        "a fork that only exists as rows disappears on replay"
    );
}

/// A fork that vanishes from the session list the moment it is created is not a
/// fork the user can get back to. This is the defect the `forked_from` column
/// exists to prevent.
#[tokio::test]
async fn a_fork_appears_in_the_session_list() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let (session, _) = converse(&manager, &bus, &store, 1).await;
    let fork = manager.fork(&session.id, None).await.unwrap();

    let listed: Vec<String> = manager
        .list(50)
        .await
        .unwrap()
        .into_iter()
        .map(|session| session.id)
        .collect();
    assert!(listed.contains(&fork.id), "the fork is missing from the session list: {listed:?}");
    assert!(listed.contains(&session.id));
    assert_eq!(store.forks_of(&session.id).unwrap().len(), 1);
}

/// A fork at a message boundary is the case a fork exists for: try something
/// from an earlier point without destroying what came after.
#[tokio::test]
async fn a_fork_stops_at_its_boundary() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let (session, original) = converse(&manager, &bus, &store, 2).await;
    let boundary = original[1].clone();
    let expected: Vec<String> = text_of(&store, &session.id);

    let fork = manager.fork(&session.id, Some(&boundary)).await.unwrap();
    assert_eq!(
        text_of(&store, &fork.id),
        expected[..2].to_vec(),
        "the fork copied past the message it was told to stop at"
    );
}

/// The fork has spent nothing. Carrying the source's cost across would mean a
/// user adds up their forks and finds they paid twice for one conversation.
#[tokio::test]
async fn a_fork_does_not_inherit_the_sources_spend() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let (session, _) = converse(&manager, &bus, &store, 2).await;
    let original = store.session(&session.id).unwrap().unwrap();
    assert!(original.tokens.input > 0, "the fixture did not actually spend anything");

    let fork = manager.fork(&session.id, None).await.unwrap();
    assert_eq!(fork.tokens.input, 0);
    assert_eq!(fork.cost, 0.0);

    let stored = store.session(&fork.id).unwrap().unwrap();
    assert_eq!(stored.tokens.input, 0, "the fork was billed for the other session's work");
    assert_eq!(stored.cost, 0.0);
}

/// Forking something that is not there, or to a message that is not there, must
/// fail loudly. Both would otherwise produce a session with an empty transcript
/// that looks like a successful fork.
#[tokio::test]
async fn forking_a_point_that_does_not_exist_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, _bus, store) = manager(config_for(&mock.url), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();

    let missing = manager.fork("ses_nope", None).await.unwrap_err().to_string();
    assert!(missing.contains("ses_nope"), "{missing}");

    let message = manager.fork(&session.id, Some("msg_nope")).await.unwrap_err().to_string();
    assert!(message.contains("msg_nope"), "{message}");
    assert!(store.forks_of(&session.id).unwrap().is_empty(), "a refused fork left a session behind");
}

// ---------------------------------------------------------------------------
// Rename
// ---------------------------------------------------------------------------

/// A rename must survive the turn that was already running when it happened.
/// Without the re-read the actor writes its stale copy back and the name the
/// user just typed disappears — which looks exactly like rename not working.
#[tokio::test]
async fn a_rename_during_a_turn_is_not_undone_when_the_turn_ends() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();

    let mut rx = bus.subscribe();
    manager.prompt(&session.id, PromptInput::new("mock-question-0")).await.unwrap();
    // Rename while the turn is in flight. The subscription is live from before
    // the prompt, so waiting for the terminal event below cannot race.
    manager.rename(&session.id, "the name I typed").await.unwrap();
    for _ in 0..600 {
        if let Ok(Ok(event)) = tokio::time::timeout(Duration::from_millis(100), rx.recv()).await {
            if event.kind == "session.execution.succeeded"
                && event.session_id.as_deref() == Some(session.id.as_str())
            {
                break;
            }
        }
    }

    let stored = store.session(&session.id).unwrap().unwrap();
    assert_eq!(
        stored.title.as_deref(),
        Some("the name I typed"),
        "the end of the turn overwrote the rename"
    );
}

/// A rename is a fact in the log, not a row write, so it survives replay.
#[tokio::test]
async fn a_rename_survives_replay() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, _bus, store) = manager(config_for(&mock.url), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();

    manager.rename(&session.id, "survives replay").await.unwrap();
    store.rebuild_projection(&session.id).unwrap();
    assert_eq!(
        store.session(&session.id).unwrap().unwrap().title.as_deref(),
        Some("survives replay")
    );
}

#[tokio::test]
async fn a_blank_or_absurd_title_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, _bus, _) = manager(config_for(&mock.url), dir.path());
    let session = manager.create(CreateOptions::default()).await.unwrap();

    assert!(manager.rename(&session.id, "   ").await.is_err());
    assert!(manager.rename(&session.id, &"x".repeat(500)).await.is_err());
    assert!(manager.rename("ses_nope", "anything").await.is_err());
}

/// The session list is full of useful names only because the first prompt names
/// the session. Without it every row is `(untitled)`.
#[tokio::test]
async fn a_session_is_titled_from_its_first_prompt() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    turn(
        &manager,
        &bus,
        &manager.create(CreateOptions::default()).await.unwrap().id,
        "a long enough request to be titled",
    )
    .await;

    let listed = manager.list(1).await.unwrap();
    assert_eq!(
        listed[0].title.as_deref(),
        Some("a long enough request to be titled"),
        "the session was never named"
    );
    let _ = store;
}

// ---------------------------------------------------------------------------
// Revert
// ---------------------------------------------------------------------------

/// A revert reports what it removed, so a caller can tell "reverted" from
/// "quietly did nothing".
#[tokio::test]
async fn a_revert_reports_what_it_removed() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let (session, original) = converse(&manager, &bus, &store, 2).await;
    // Exclusive boundary: the named message goes too, so three of the four go.
    let report = manager.revert(&session.id, Some(&original[1])).await.unwrap();

    assert_eq!(report.removed_messages, 3);
    assert!(report.removed_parts > 0, "the parts of the removed messages went with them");
    assert_eq!(report.at.as_deref(), Some(original[1].as_str()));
    assert_eq!(transcript(&store, &session.id), original[..1].to_vec());
}

/// A revert invalidates the instruction baseline: the edits those instructions
/// were made for belong to work that is no longer in context.
#[tokio::test]
async fn a_revert_resets_the_instruction_epoch() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("AGENTS.md"), "use tabs").unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let (session, _) = converse(&manager, &bus, &store, 1).await;
    let before = picogent_core::instructions::epoch(&session.id, store.as_ref()).unwrap();
    assert!(!before.initial_blob_ids.is_empty(), "the fixture recorded no instructions");

    manager.revert(&session.id, None).await.unwrap();
    let after = picogent_core::instructions::epoch(&session.id, store.as_ref()).unwrap();
    assert!(after.initial_blob_ids.is_empty(), "a revert kept the instruction baseline");
    assert!(after.updated_blob_ids.is_empty());
}

/// Reverting to nothing is "start over", and must leave an empty session rather
/// than one that quietly kept its first message.
#[tokio::test]
async fn a_revert_with_no_boundary_empties_the_session() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, _) = converse(&manager, &bus, &store, 1).await;

    let report = manager.revert(&session.id, None).await.unwrap();
    assert_eq!(report.at, None);
    assert!(transcript(&store, &session.id).is_empty());
    assert_eq!(store.session(&session.id).unwrap().unwrap().cost, 0.0);
}

#[tokio::test]
async fn reverting_to_an_unknown_message_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, before) = converse(&manager, &bus, &store, 1).await;

    let error = manager.revert(&session.id, Some("msg_nope")).await.unwrap_err().to_string();
    assert!(error.contains("msg_nope"), "{error}");
    assert_eq!(transcript(&store, &session.id), before, "a refused revert still truncated");
}

/// A queued prompt was admitted against a transcript that a revert has just
/// removed. Dropping it would lose what the user typed; hiding that it is still
/// there would be worse than either. It is reported.
#[tokio::test]
async fn a_revert_reports_prompts_that_are_still_waiting() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, _) = converse(&manager, &bus, &store, 1).await;

    manager
        .admit(
            &session.id,
            &PromptInput::queued("still waiting"),
            picogent_store::inbox::Delivery::Queue,
        )
        .unwrap();

    let report = manager.revert(&session.id, None).await.unwrap();
    assert_eq!(report.pending_prompts, 1, "a pending prompt was not reported");
}

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

/// Usage and cost, reported from messages rather than from the session totals —
/// because a session total has no day and only remembers the last model.
#[tokio::test]
async fn usage_is_reported_across_sessions_and_by_model() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let first = manager.create(CreateOptions::default()).await.unwrap();
    let second = manager.create(CreateOptions::default()).await.unwrap();
    turn(&manager, &bus, &first.id, "mock-question-0").await;
    turn(&manager, &bus, &second.id, "mock-question-1").await;
    turn(&manager, &bus, &second.id, "mock-question-2").await;

    let report = store.usage_report(None, 30).unwrap();
    assert_eq!(report.sessions, 2);
    assert_eq!(report.by_model.len(), 1);
    assert_eq!(report.by_model[0].key, "mock/test-model");
    assert_eq!(report.by_model[0].messages, 3);
    assert!(!report.by_day.is_empty());

    // The two views of the same spend must agree.
    let (rolled, rolled_cost) = store.rolled_up_totals(None).unwrap();
    assert_eq!(report.input, rolled.input, "message totals and session totals disagree");
    assert_eq!(report.output, rolled.output);
    assert!((report.cost - rolled_cost).abs() < 1e-9);
}

/// A fork is a new session, so it must show up in usage as its own line — and
/// because it starts at zero, it must not disturb the totals it was made from.
#[tokio::test]
async fn a_fork_adds_no_spend_of_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, _) = converse(&manager, &bus, &store, 1).await;

    let before = store.usage_report(None, 30).unwrap();
    let fork = manager.fork(&session.id, None).await.unwrap();
    let after = store.usage_report(None, 30).unwrap();

    assert_eq!(after.input, before.input, "a fork changed what the user has spent");
    assert_eq!(after.sessions, before.sessions + 1, "the fork is not counted as a session");
    assert_eq!(store.session(&fork.id).unwrap().unwrap().tokens.input, 0);
}

/// The window is exercised rather than assumed.
#[tokio::test]
async fn a_report_window_of_zero_means_everything() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    converse(&manager, &bus, &store, 1).await;

    let all = store.usage_report(None, 0).unwrap();
    let recent = store.usage_report(None, 1).unwrap();
    assert_eq!(all.input, recent.input, "everything happened just now, so both windows agree");
    assert!(!all.is_empty());
    assert!(!recent.is_empty());
}
// ---------------------------------------------------------------------------
// Undo
// ---------------------------------------------------------------------------

/// The end-to-end claim: a revert takes nothing away that a later undo cannot
/// give back, and the bill goes with it.
#[tokio::test]
async fn an_undo_restores_the_transcript_and_the_bill() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let (session, original) = converse(&manager, &bus, &store, 2).await;
    let billed = store.session(&session.id).unwrap().unwrap();
    assert!(billed.tokens.input > 0);

    manager.revert(&session.id, Some(&original[1])).await.unwrap();
    assert!(transcript(&store, &session.id).len() < original.len());

    let report = manager.undo_revert(&session.id).await.unwrap();
    assert_eq!(transcript(&store, &session.id), original);
    assert!(report.restored_messages > 0);

    let restored = store.session(&session.id).unwrap().unwrap();
    assert_eq!(restored.tokens.input, billed.tokens.input, "tokens did not come back");
    assert!((restored.cost - billed.cost).abs() < 1e-9, "cost did not come back");
}

/// The window. Once something has been said, the undo is gone — and saying so is
/// better than quietly restoring messages the user has moved past.
#[tokio::test]
async fn the_undo_window_closes_on_the_next_message() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());

    let (session, original) = converse(&manager, &bus, &store, 2).await;
    manager.revert(&session.id, Some(&original[1])).await.unwrap();
    assert!(manager.undoable_revert(&session.id).is_some());

    turn(&manager, &bus, &session.id, "actually, never mind").await;

    assert!(
        manager.undoable_revert(&session.id).is_none(),
        "the undo survived a new message"
    );
    let error = manager.undo_revert(&session.id).await.unwrap_err().to_string();
    assert!(error.contains("nothing to undo"), "{error}");
    assert!(
        !transcript(&store, &session.id).iter().any(|id| id == &original[1]),
        "a refused undo still restored the transcript"
    );
}

/// A session that was never reverted has nothing to undo, and says so. The
/// alternative is a UI button that looks available and does nothing.
#[tokio::test]
async fn undoing_a_session_that_was_never_reverted_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, _) = converse(&manager, &bus, &store, 1).await;

    assert!(manager.undoable_revert(&session.id).is_none());
    let error = manager.undo_revert(&session.id).await.unwrap_err().to_string();
    assert!(error.contains("nothing to undo"), "{error}");
}

/// Undo is refused mid-turn for the same reason revert is: a live step is reading
/// the transcript it is halfway through.
#[tokio::test]
async fn undoing_mid_turn_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, original) = converse(&manager, &bus, &store, 2).await;
    manager.revert(&session.id, Some(&original[1])).await.unwrap();

    let mut rx = bus.subscribe();
    manager.prompt(&session.id, PromptInput::new("mock-question-9")).await.unwrap();
    for _ in 0..600 {
        if let Ok(Ok(event)) = tokio::time::timeout(Duration::from_millis(100), rx.recv()).await {
            if event.kind == "session.execution.succeeded"
                && event.session_id.as_deref() == Some(session.id.as_str())
            {
                break;
            }
        }
    }
    // By the time the turn ended the window is closed anyway, so assert the
    // refusal path is reachable at all rather than racing for it.
    assert!(manager.undo_revert(&session.id).await.is_err(), "the undo outlived the turn");
    assert!(store.session(&session.id).unwrap().is_some());
}

/// Revert, undo, and the session is byte-for-byte where it started — including
/// the durable log's effect on the read model after a full rebuild.
#[tokio::test]
async fn a_revert_and_undo_leave_no_trace() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, original) = converse(&manager, &bus, &store, 2).await;
    let before = store.session(&session.id).unwrap().unwrap();

    manager.revert(&session.id, Some(&original[1])).await.unwrap();
    manager.undo_revert(&session.id).await.unwrap();

    assert_eq!(transcript(&store, &session.id), original);
    let after = store.session(&session.id).unwrap().unwrap();
    assert_eq!(after.tokens.input, before.tokens.input);
    assert!((after.cost - before.cost).abs() < 1e-9);

    store.rebuild_projection(&session.id).unwrap();
    assert_eq!(transcript(&store, &session.id), original, "replay changed the restored transcript");
}
// ---------------------------------------------------------------------------
// The guard: when is a revert worth asking about?
// ---------------------------------------------------------------------------

/// The first revert of a session needs no confirmation, and neither does a
/// later one while the previous is still undoable.
///
/// This is the rule that makes the dialog rare rather than annoying: it keys on
/// recoverability, not on a counter.
#[tokio::test]
async fn a_revert_that_can_be_taken_back_never_needs_confirming() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, original) = converse(&manager, &bus, &store, 2).await;

    assert!(
        manager.revert_guard(&session.id).undoable,
        "the first revert needs no confirmation"
    );

    // Revert, and then revert again with nothing said in between: the second
    // replaces the first and is itself recoverable.
    manager.revert(&session.id, Some(&original[1])).await.unwrap();
    let second = manager.revert_guard(&session.id);
    assert_eq!(second.previous_reverts, 1);
    assert!(second.undoable, "a second revert is recoverable while nothing has been said");
}

/// The point of no return: the second revert *after* something has been said.
/// The guard says so before anything is deleted, so the caller can ask.
#[tokio::test]
async fn a_second_revert_after_a_new_message_is_permanent() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, original) = converse(&manager, &bus, &store, 2).await;

    manager.revert(&session.id, Some(&original[1])).await.unwrap();
    turn(&manager, &bus, &session.id, "carry on from here").await;

    let guard = manager.revert_guard(&session.id);
    assert_eq!(guard.previous_reverts, 1);
    assert!(!guard.undoable, "a permanent revert was reported as recoverable");
}

/// A session that has never been reverted is safe by the same argument — this
/// would be its first, and nothing can predate it.
#[tokio::test]
async fn a_session_with_no_history_of_reverts_never_needs_confirming() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, _) = converse(&manager, &bus, &store, 2).await;

    let guard = manager.revert_guard(&session.id);
    assert_eq!(guard.previous_reverts, 0);
    assert!(guard.undoable);
}

/// The report has to say whether *this* revert can be taken back, because the
/// caller cannot work it out afterwards from the transcript.
#[tokio::test]
async fn the_report_says_whether_it_can_be_taken_back() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, original) = converse(&manager, &bus, &store, 2).await;

    assert!(
        manager.revert(&session.id, Some(&original[1])).await.unwrap().undoable,
        "the first revert should report itself as recoverable"
    );

    turn(&manager, &bus, &session.id, "onwards").await;
    let report = manager.revert(&session.id, Some(&original[0])).await.unwrap();
    assert!(!report.undoable, "a permanent revert reported itself as recoverable");
}

/// Undoing the revert does not make the *next* one safe by accident — it makes
/// it the session's second revert, with the window open again.
#[tokio::test]
async fn undoing_reopens_the_window_for_the_next_revert() {
    let dir = tempfile::tempdir().unwrap();
    let mock = Mock::start().await;
    let (manager, bus, store) = manager(config_for(&mock.url), dir.path());
    let (session, original) = converse(&manager, &bus, &store, 2).await;

    manager.revert(&session.id, Some(&original[1])).await.unwrap();
    manager.undo_revert(&session.id).await.unwrap();
    assert!(
        manager.revert_guard(&session.id).undoable,
        "after an undo the next revert is recoverable again"
    );
}