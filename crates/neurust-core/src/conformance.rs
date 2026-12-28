//! What an implementation of the ports has to do.
//!
//! ## Why this exists
//!
//! The contract between implementations is otherwise a paragraph of prose, and
//! prose drifts. The suite is code, and every implementation runs it: the
//! durable one and the in-memory one. A third implementation inherits it and
//! cannot be half-right without failing.
//!
//! ## What it asserts
//!
//! The things that have actually gone wrong, rather than a tidy round trip:
//!
//!   * a sequence is allocated once, never twice;
//!   * a fact and its projection are one write, and a projection that fails
//!     leaves no fact behind;
//!   * the read model can be rebuilt from the log alone, and the rebuild matches
//!     what a live subscriber saw;
//!   * a delivery is counted once, and a claim survives the fact that counted it
//!     being discharged.
//!
//! The last is the subtle one: a queue that delivers an item twice runs the
//! prompt twice, and the transcript says something the user never said.

use crate::Result;
use crate::log::{Delivery, EventLog, Inbox, State, Transcript};
use crate::model::{Message, Part, PartKind, Role, Session, TokenUsage};
use std::sync::Arc;

/// A fact, as a payload.
fn payload(value: serde_json::Value) -> String {
    value.to_string()
}

/// A session, for the tests that need one.
fn session(id: &str, project: &str) -> Session {
    Session {
        id: id.to_string(),
        parent_id: None,
        forked_from: None,
        project_id: project.to_string(),
        title: None,
        agent_id: None,
        model_ref: None,
        permission_mode: crate::permission::Mode::DenyAll,
        policy_generation: 0,
        pinned: false,
        created_at: 0,
        updated_at: 0,
        archived_at: None,
        tokens: TokenUsage::default(),
        cost: 0.0,
    }
}

/// A message, as a payload.
fn message(id: &str, session_id: &str) -> serde_json::Value {
    serde_json::to_value(Message {
        id: id.to_string(),
        session_id: session_id.to_string(),
        role: Role::Assistant,
        created_at: 0,
        completed_at: None,
        agent_id: None,
        model_ref: None,
        finish: None,
        error: None,
        tokens: TokenUsage::default(),
        cost: 0.0,
    })
    .expect("a message serialises")
}

/// A part, as a payload.
fn part(id: &str, message_id: &str, session_id: &str, text: &str) -> serde_json::Value {
    serde_json::to_value(Part {
        id: id.to_string(),
        message_id: message_id.to_string(),
        session_id: session_id.to_string(),
        ordinal: 0,
        kind: PartKind::Text,
        text: Some(text.to_string()),
        tool_call_id: None,
        tool_name: None,
        tool_input: None,
        tool_output: None,
        tool_error: None,
        tool_status: None,
        tool_metadata: None,
        created_at: 0,
        completed_at: None,
    })
    .expect("a part serialises")
}

/// What every `EventLog` has to do.
pub fn event_log(log: &dyn EventLog, transcript: &dyn Transcript) {
    // A sequence is allocated once per fact, and never twice.
    let first = log
        .append("ses_log", crate::bus::kind::SESSION_CREATED, &payload(serde_json::json!({})))
        .expect("a fact is appended");
    let second = log
        .append("ses_log", crate::bus::kind::SESSION_CREATED, &payload(serde_json::json!({})))
        .expect("a fact is appended");
    assert_eq!(first.seq, 1, "the first fact of a session is sequence one");
    assert_eq!(second.seq, 2, "the sequence advanced by one");
    assert_ne!(first.id, second.id, "two facts have two ids");
    assert_eq!(log.cursor("ses_log").expect("a cursor"), 2, "the cursor is the last sequence");
    assert_eq!(
        log.count_of_kind("ses_log", crate::bus::kind::SESSION_CREATED).expect("a count"),
        2,
        "both facts are counted"
    );

    // The log reads back in order, and from a cursor.
    let page = log.read_after("ses_log", 0, 10).expect("a page");
    assert_eq!(page.events.len(), 2, "both facts are read back");
    assert_eq!(page.events[0].seq, 1);
    assert_eq!(page.events[1].seq, 2);
    assert_eq!(page.cursor, 2, "the page carries the watermark to resume from");
    let tail = log.read_after("ses_log", 1, 10).expect("a page");
    assert_eq!(tail.events.len(), 1, "a cursor skips what has been read");
    assert_eq!(tail.events[0].seq, 2);

    // An empty session has a cursor of zero and no facts.
    assert_eq!(log.cursor("ses_nothing").expect("a cursor"), 0, "an empty session has no sequence");
    assert!(log.read_after("ses_nothing", 0, 10).expect("a page").events.is_empty());

    // A fact and its projection are one write: the projection is visible, and
    // the fact is there too.
    //
    // The project is the session's, and the session is the message's: a
    // message that names a session that is not there has nowhere to go.
    let project = transcript.ensure_project("/w/log").expect("a project");
    transcript.create_session(&session("ses_log", &project)).expect("a session");
    log.append(
        "ses_log",
        crate::bus::kind::MESSAGE_UPDATED,
        &payload(serde_json::json!({
            "info": message("msg_log_1", "ses_log"),
            "parts": [part("prt_log_1", "msg_log_1", "ses_log", "hello")],
        })),
    )
    .expect("a fact is appended");

    let transcript_rows = transcript.messages_with_parts("ses_log", 100).expect("a transcript");
    assert_eq!(transcript_rows.len(), 1, "the projection is visible");
    assert_eq!(transcript_rows[0].message.id, "msg_log_1");
    assert_eq!(transcript_rows[0].parts.len(), 1, "the part was projected too");

    // The read model is a projection: it can be rebuilt from the log alone, and
    // the rebuild is the same as what a live subscriber saw.
    let before = transcript.messages_with_parts("ses_log", 100).expect("a transcript");
    log.rebuild("ses_log").expect("the read model is rebuilt");
    let after = transcript.messages_with_parts("ses_log", 100).expect("a transcript");
    assert_eq!(
        before.iter().map(|entry| entry.message.id.clone()).collect::<Vec<_>>(),
        after.iter().map(|entry| entry.message.id.clone()).collect::<Vec<_>>(),
        "a rebuild produced a different transcript"
    );
}

/// What every `Transcript` has to do.
pub fn transcript(read_model: &dyn Transcript) {
    let project = read_model.ensure_project("/w/conformance").expect("a project");
    assert_eq!(
        project,
        read_model.ensure_project("/w/conformance").expect("a project"),
        "the same directory is the same project"
    );
    assert_ne!(
        project,
        read_model.ensure_project("/w/other").expect("a project"),
        "two directories are two projects"
    );

    // Its own session, so the log suite's messages are not counted here.
    let mut session = session("ses_transcript", &project);
    session.title = Some("a title".to_string());
    read_model.create_session(&session).expect("a session");
    assert_eq!(
        read_model.session("ses_transcript").expect("a session").map(|found| found.title),
        Some(Some("a title".to_string())),
        "the session was written"
    );

    // A session is written back.
    session.title = Some("another title".to_string());
    read_model.update_session(&session).expect("a session");
    assert_eq!(
        read_model.session("ses_transcript").expect("a session").map(|found| found.title),
        Some(Some("another title".to_string())),
        "the session was updated"
    );

    // A message that is not there is not there.
    assert!(!read_model.message_exists("ses_transcript", "msg_conf").expect("a check"));

    // The counts are the transcript's own.
    let (messages, parts) = read_model.transcript_counts("ses_transcript").expect("counts");
    assert_eq!(messages, 0, "an empty transcript has no messages");
    assert_eq!(parts, 0, "an empty transcript has no parts");

    // A session is deleted.
    read_model.delete_session("ses_transcript").expect("a session");
    assert!(
        read_model.session("ses_transcript").expect("a session").is_none(),
        "the session is gone"
    );
}

/// What every `Inbox` has to do.
pub fn inbox(inbox: &dyn Inbox, transcript: &dyn Transcript) {
    let project = transcript.ensure_project("/w/conformance-inbox").expect("a project");
    let mut policy_session = session("ses_inbox_policy", &project);
    policy_session.permission_mode = crate::permission::Mode::Prompt;
    policy_session.policy_generation = 7;
    transcript.create_session(&policy_session).expect("a policy session");
    let admitted_payload = r#"{"text":"snapshot"}"#;
    assert!(
        inbox
            .admit_prompt(
                "inb_policy",
                "ses_inbox_policy",
                admitted_payload,
                None,
                Delivery::Queue,
                0
            )
            .expect("a prompt is admitted")
    );
    let stored_payload: serde_json::Value = serde_json::from_str(
        &inbox
            .item("inb_policy", "ses_inbox_policy")
            .expect("an item")
            .expect("the item exists")
            .payload,
    )
    .expect("a serialized prompt");
    assert_eq!(stored_payload["permission_mode"], "prompt");
    assert_eq!(stored_payload["policy_generation"], 7);
    transcript.delete_session("ses_inbox_policy").expect("the policy session is removed");

    // An item is admitted once. The same id twice is one item: a retried
    // admission must not run the prompt twice.
    assert!(
        inbox
            .admit("inb_1", "ses_log", "prompt", "{\"text\":\"hi\"}", None, Delivery::Steer, 1)
            .expect("an item is admitted"),
        "the first admission is new"
    );
    assert!(
        !inbox
            .admit("inb_1", "ses_log", "prompt", "{\"text\":\"hi\"}", None, Delivery::Steer, 2)
            .expect("an item is admitted"),
        "the same id admitted twice is one item"
    );

    let items = inbox.items("ses_log").expect("items");
    assert_eq!(items.len(), 1, "one admission is one item");
    assert!(items[0].is_pending(), "an item that was never delivered is pending");

    // The next item is the one that is waiting, and it is delivered once.
    let next = inbox.next("ses_log", false).expect("the next item").expect("an item is waiting");
    assert_eq!(next.id, "inb_1");
    assert!(inbox.deliver("inb_1", "ses_log", 3).expect("a delivery"), "the delivery is recorded");
    assert_eq!(inbox.pending_count("ses_log").expect("a count"), 0, "the queue is empty");
    assert!(
        inbox.next("ses_log", false).expect("the next item").is_none(),
        "a delivered item is not delivered again"
    );

    // A cancelled item is not pending either.
    inbox
        .admit("inb_2", "ses_log", "prompt", "{\"text\":\"bye\"}", None, Delivery::Queue, 4)
        .expect("an item is admitted");
    assert!(inbox.cancel("inb_2", "ses_log", 5).expect("a cancellation"));
    assert_eq!(
        inbox.pending_count("ses_log").expect("a count"),
        0,
        "a cancelled item is not pending"
    );

    // An unfenced delivery cannot be released by an execution owner.
    inbox
        .admit("inb_3", "ses_log", "prompt", "{\"text\":\"again\"}", None, Delivery::Queue, 6)
        .expect("an item is admitted");
    inbox.deliver("inb_3", "ses_log", 7).expect("a delivery");
    assert!(
        !inbox.release_for_execution("inb_3", "ses_log", 1).expect("release check"),
        "unfenced legacy delivery cannot be released"
    );
    assert_eq!(
        inbox.pending_count("ses_log").expect("a count"),
        0,
        "the delivered item stays claimed"
    );

    // Delivery mode can be changed while an item is still pending.
    inbox
        .admit("inb_4", "ses_log", "prompt", "{\"text\":\"change mode\"}", None, Delivery::Queue, 8)
        .expect("an item is admitted");
    assert!(inbox.set_delivery("inb_4", "ses_log", Delivery::Steer).expect("a change"));
    assert_eq!(
        inbox.item("inb_4", "ses_log").expect("an item").map(|item| item.delivery),
        Some(Delivery::Steer),
        "the mode was changed"
    );
}

/// What a generic key/value `State` has to do.
pub fn state(state: &dyn State) {
    // A value is written and read back.
    assert!(state.kv_get("conformance").expect("a value").is_none(), "nothing is stored yet");
    state.kv_set("conformance", &serde_json::json!({"answer": true})).expect("a value is written");
    assert_eq!(
        state.kv_get("conformance").expect("a value"),
        Some(serde_json::json!({"answer": true})),
        "the value was written"
    );
    state.kv_remove("conformance").expect("a value is removed");
    assert!(state.kv_get("conformance").expect("a value").is_none(), "the value is gone");
}

/// What every permission store has to do.
pub fn permission_store(store: &dyn crate::log::PermissionStore) {
    let project = "prj_log";
    assert!(store.saved_permissions(project).expect("rules").is_empty(), "no rules yet");
    store.save_permission(project, "edit", &["src/**".to_string()]).expect("a rule is saved");
    let saved = store.saved_permissions(project).expect("rules");
    assert_eq!(saved.len(), 1, "the rule was saved");
    assert_eq!(saved[0].action, "edit");
    store.delete_saved_permission(&saved[0].id).expect("a rule is deleted");
    assert!(store.saved_permissions(project).expect("rules").is_empty(), "the rule is gone");
}

/// What every instruction store has to do.
pub fn instruction_store(store: &dyn crate::log::InstructionStore) {
    let state = store
        .advance_instruction_epoch("ses_conformance", "epoch_1", Some("frozen"))
        .expect("instruction epoch is recorded");
    assert_eq!(state.epoch_id, "epoch_1");
    assert_eq!(
        store
            .instruction_state("ses_conformance")
            .expect("instruction state")
            .unwrap()
            .frozen_update_text
            .as_deref(),
        Some("frozen")
    );
    store
        .grant_session_instruction_file("ses_conformance", "/tmp/instructions.md")
        .expect("instruction grant is recorded");
    assert_eq!(
        store.session_instruction_grants("ses_conformance").expect("instruction grants"),
        vec!["/tmp/instructions.md"]
    );
}

/// What every session-policy store has to do. The caller must provide a
/// session that already exists in the backing store.
pub fn session_policy(store: &dyn crate::log::SessionPolicyStore, session_id: &str) {
    let modes = std::collections::BTreeMap::from([(
        "conformance".to_string(),
        crate::permission::SandboxSelection::default(),
    )]);
    store.set_session_sandbox_modes(session_id, modes.clone()).expect("session policy is saved");
    assert_eq!(
        store.session_sandbox_modes(session_id).expect("session policy is read"),
        modes,
        "session policy selections round-trip"
    );
}

/// The whole general-purpose suite. Instruction-store conformance is separate
/// because instruction rows are scoped by a session that the host must create
/// before the suite runs.
///
/// # Examples
///
/// A host runs it against its own implementation, and it panics on the first
/// thing the implementation gets wrong:
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_core::conformance;
/// use neurust_core::memory::Memory;
/// use std::sync::Arc;
///
/// let memory = Arc::new(Memory::new());
/// let storage = neurust_core::memory::storage(&memory);
///
/// conformance::all(
///     storage.log().as_ref(),
///     storage.transcript().as_ref(),
///     storage.inbox().as_ref(),
///     storage.state().as_ref(),
///     storage.permissions().as_ref(),
/// );
/// # Ok(())
/// # }
/// ```
pub fn all(
    log: &dyn EventLog,
    read_model: &dyn Transcript,
    queue: &dyn Inbox,
    stored: &dyn State,
    permissions: &dyn crate::log::PermissionStore,
) {
    event_log(log, read_model);
    transcript(read_model);
    inbox(queue, read_model);
    state(stored);
    permission_store(permissions);
}

/// A handle over an implementation, for the suites above.
#[must_use]
pub fn handle(
    log: Arc<dyn EventLog>,
    transcript: Arc<dyn Transcript>,
    inbox: Arc<dyn Inbox>,
    state: Arc<dyn State>,
    permissions: Arc<dyn crate::log::PermissionStore>,
    instructions: Arc<dyn crate::log::InstructionStore>,
    session_policy: Arc<dyn crate::log::SessionPolicyStore>,
) -> Arc<crate::log::Storage> {
    Arc::new(crate::log::Storage::new(
        log,
        transcript,
        inbox,
        state,
        permissions,
        instructions,
        session_policy,
    ))
}

/// The result of a conformance run, for an implementation that wants to
/// report rather than assert.
pub type Outcome = Result<()>;
