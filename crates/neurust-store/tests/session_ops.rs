//! Projections added for session operations: revert, rename, auto-title.
//!
//! These go through `append_event_and_project` rather than writing rows, because
//! the thing being tested is that the *log* produces the read model. A test that
//! inserts rows and then projects nothing proves nothing about replay.

use neurust_store::store::now_ms;
use neurust_store::{Message, Part, PartKind, Role, Store, TokenUsage};

fn store() -> Store {
    let store = Store::memory().unwrap();
    store
        .exec(|connection| {
            connection.execute("INSERT INTO project (id, directory, created_at) VALUES ('prj_1', '/w', 0)", [])?;
            connection.execute(
                "INSERT INTO session (id, project_id, created_at, updated_at) VALUES ('ses_1', 'prj_1', 0, 0)",
                [],
            )?;
            Ok(())
        })
        .unwrap();
    store
}

/// Publishes a turn: the user message with its text part, then the assistant
/// message, then the step that spent the tokens.
///
/// Timestamps are real, offset by the turn index. Synthetic timestamps like
/// `1000` would order correctly and then fall outside every usage window, which
/// makes a report quietly empty, exactly the kind of fixture that hides a bug.
fn publish_turn(store: &Store, index: u32, prompt: &str, answer: &str, input: u64, cost: f64) {
    let at = now_ms() + index as i64;
    let user_id = format!("msg_u{index}");
    let user = Message {
        id: user_id.clone(),
        session_id: "ses_1".to_string(),
        role: Role::User,
        created_at: at,
        completed_at: Some(at),
        agent_id: None,
        model_ref: None,
        finish: None,
        error: None,
        tokens: TokenUsage::default(),
        cost: 0.0,
    };
    store
        .append_event_and_project(
            "ses_1",
            "message.updated",
            &serde_json::json!({"info": user}).to_string(),
        )
        .unwrap();
    let part = Part {
        id: format!("prt_u{index}"),
        message_id: user_id,
        session_id: "ses_1".to_string(),
        ordinal: 0,
        kind: PartKind::Text,
        text: Some(prompt.to_string()),
        tool_call_id: None,
        tool_name: None,
        tool_input: None,
        tool_output: None,
        tool_error: None,
        tool_status: None,
        tool_metadata: None,
        created_at: at,
        completed_at: Some(at),
    };
    store
        .append_event_and_project(
            "ses_1",
            "message.part.updated",
            &serde_json::to_string(&part).unwrap(),
        )
        .unwrap();

    let assistant_id = format!("msg_a{index}");
    let assistant = Message {
        id: assistant_id.clone(),
        session_id: "ses_1".to_string(),
        role: Role::Assistant,
        created_at: at + 1,
        completed_at: None,
        agent_id: Some("build".to_string()),
        model_ref: Some("anthropic/claude-sonnet-4-6".to_string()),
        finish: None,
        error: None,
        tokens: TokenUsage::default(),
        cost: 0.0,
    };
    store
        .append_event_and_project(
            "ses_1",
            "message.updated",
            &serde_json::json!({"info": assistant}).to_string(),
        )
        .unwrap();
    let answer_part = Part {
        id: format!("prt_a{index}"),
        message_id: assistant_id.clone(),
        session_id: "ses_1".to_string(),
        ordinal: 0,
        kind: PartKind::Text,
        text: Some(answer.to_string()),
        tool_call_id: None,
        tool_name: None,
        tool_input: None,
        tool_output: None,
        tool_error: None,
        tool_status: None,
        tool_metadata: None,
        created_at: at + 1,
        completed_at: Some(at + 1),
    };
    store
        .append_event_and_project(
            "ses_1",
            "message.part.updated",
            &serde_json::to_string(&answer_part).unwrap(),
        )
        .unwrap();
    store
        .append_event_and_project(
            "ses_1",
            "session.step.ended",
            &serde_json::json!({
                "assistantMessageID": assistant_id,
                "sessionID": "ses_1",
                "finish": "stop",
                "cost": cost,
                "tokens": {"input": input, "output": input * 2, "reasoning": index + 1, "cacheRead": 1},
            })
            .to_string(),
        )
        .unwrap();
}

fn message_ids(store: &Store) -> Vec<String> {
    store
        .transcript("ses_1", None, 100)
        .unwrap()
        .into_iter()
        .map(|entry| entry.message.id)
        .collect()
}

fn title(store: &Store) -> Option<String> {
    store.session("ses_1").unwrap().unwrap().title
}

#[test]
fn full_rebuild_does_not_accumulate_usage_or_touch_other_sessions() {
    let store = store();
    store
        .exec(|connection| {
            connection.execute(
                "INSERT INTO session (id, project_id, created_at, updated_at, tokens_input, cost)
                 VALUES ('ses_2', 'prj_1', 0, 0, 73, 0.75)",
                [],
            )?;
            Ok(())
        })
        .unwrap();
    publish_turn(&store, 0, "one", "first", 10, 0.25);
    publish_turn(&store, 1, "two", "second", 20, 0.50);
    let ids = message_ids(&store);
    let verify = || {
        let session = store.session("ses_1").unwrap().unwrap();
        assert_eq!(session.tokens.input, 30);
        assert_eq!(session.tokens.output, 60);
        assert_eq!(session.tokens.reasoning, 3);
        assert_eq!(session.tokens.cache_read, 2);
        assert!((session.cost - 0.75).abs() < 1e-9);
        assert_eq!(message_ids(&store), ids);
        let other = store.session("ses_2").unwrap().unwrap();
        assert_eq!(other.tokens.input, 73);
        assert!((other.cost - 0.75).abs() < 1e-9);
    };
    verify();
    for _ in 0..2 {
        store.rebuild_projection("ses_1").unwrap();
        verify();
    }
}

/// The named message goes too.
///
/// "Revert to here" reads as *keep everything up to here*, but that inclusive
/// boundary is wrong for this action: you point at a message because you want it
/// gone, and a row that survives the action you took it in is a row you cannot
/// trust.
#[test]
fn a_revert_deletes_the_named_message_and_everything_after_it() {
    let store = store();
    for index in 0..3 {
        publish_turn(&store, index, "what now", "an answer", 10, 0.5);
    }
    assert_eq!(
        message_ids(&store),
        vec!["msg_u0", "msg_a0", "msg_u1", "msg_a1", "msg_u2", "msg_a2"]
    );

    store
        .append_event_and_project(
            "ses_1",
            "session.reverted",
            &serde_json::json!({"at": "msg_u1"}).to_string(),
        )
        .unwrap();

    assert_eq!(message_ids(&store), vec!["msg_u0", "msg_a0"]);
    // Parts go with their message: a tool result whose message is gone is a
    // dangling detail that still renders.
    let parts = store.parts("msg_u1");
    assert!(parts.unwrap().is_empty(), "the removed message's parts survived");
}

/// The removed messages carried money. A session that still reports the cost of
/// a transcript it no longer has is a bill nobody can reconcile.
#[test]
fn a_revert_recomputes_the_bill() {
    let store = store();
    for index in 0..3 {
        publish_turn(&store, index, "what now", "an answer", 10, 0.5);
    }
    let before = store.session("ses_1").unwrap().unwrap();
    assert_eq!(before.tokens.input, 30);
    assert!((before.cost - 1.5).abs() < 1e-9);

    store
        .append_event_and_project(
            "ses_1",
            "session.reverted",
            &serde_json::json!({"at": "msg_u1"}).to_string(),
        )
        .unwrap();

    let after = store.session("ses_1").unwrap().unwrap();
    // Two whole turns are gone, so only the first is billed.
    assert_eq!(after.tokens.input, 10, "the removed step is still being billed for");
    assert!((after.cost - 0.5).abs() < 1e-9, "cost did not follow the transcript");

    // And the two views of the same truth agree again.
    let report = store.usage_report(Some("prj_1"), 30).unwrap();
    let (rolled, rolled_cost) = store.rolled_up_totals(Some("prj_1")).unwrap();
    assert_eq!(
        report.input, rolled.input,
        "message totals and session totals disagree after a revert"
    );
    assert!((report.cost - rolled_cost).abs() < 1e-9);
}

/// Reverting to nothing is a real operation, start over, and must leave a
/// session that is empty rather than one that kept its first message.
#[test]
fn a_revert_with_no_boundary_empties_the_transcript() {
    let store = store();
    publish_turn(&store, 0, "first", "answer", 10, 0.5);

    store
        .append_event_and_project(
            "ses_1",
            "session.reverted",
            &serde_json::json!({"at": null}).to_string(),
        )
        .unwrap();

    assert!(message_ids(&store).is_empty());
    let session = store.session("ses_1").unwrap().unwrap();
    assert_eq!(session.tokens.input, 0);
    assert_eq!(session.cost, 0.0);
}

/// The log is authoritative. A revert that only worked on the live read model
/// would leave a rebuild with the messages back, which is how a "reverted"
/// conversation reappears after a crash.
#[test]
fn a_revert_survives_a_projection_rebuild() {
    let store = store();
    for index in 0..3 {
        publish_turn(&store, index, "what now", "an answer", 10, 0.5);
    }
    // Everything from the second answer onward goes, leaving one turn.
    store
        .append_event_and_project(
            "ses_1",
            "session.reverted",
            &serde_json::json!({"at": "msg_a1"}).to_string(),
        )
        .unwrap();
    let live = message_ids(&store);

    store.rebuild_projection("ses_1").unwrap();
    assert_eq!(message_ids(&store), live, "replay produced a different transcript");
    // The boundary is `msg_a1`, so `msg_u1`, which comes *before* it,
    // survives. Reverting to an assistant message leaves the user's question
    // that prompted it in place, which is the point of aiming there.
    assert_eq!(live, vec!["msg_u0", "msg_a0", "msg_u1"]);
    // Ten, not twenty. The replay adds both steps' usage back and then the revert
    // recomputes from what survives, so the total is a function of the transcript
    // rather than of how the numbers got there. That is why the live and rebuilt
    // figures agree even though the rebuild walked a different path.
    assert_eq!(store.session("ses_1").unwrap().unwrap().tokens.input, 10);
}

/// A revert to a message that is not there must not be read as "revert to
/// nothing". Deleting a conversation because of a typo in an id is the worst
/// outcome available, so the projection declines instead.
#[test]
fn a_revert_to_an_unknown_message_changes_nothing() {
    let store = store();
    publish_turn(&store, 0, "first", "answer", 10, 0.5);
    let before = message_ids(&store);

    store
        .append_event_and_project(
            "ses_1",
            "session.reverted",
            &serde_json::json!({"at": "msg_does_not_exist"}).to_string(),
        )
        .unwrap();

    assert_eq!(message_ids(&store), before);
    assert_eq!(store.session("ses_1").unwrap().unwrap().tokens.input, 10);
}

/// Messages created in the same millisecond must order deterministically, or a
/// revert sometimes removes one message too many.
#[test]
fn a_revert_uses_a_total_order() {
    let store = store();
    // Two messages at the identical timestamp, inserted out of id order.
    for (id, prompt) in [("msg_b", "second"), ("msg_a", "first")] {
        let message = Message {
            id: id.to_string(),
            session_id: "ses_1".to_string(),
            role: Role::User,
            created_at: 5_000,
            completed_at: Some(5_000),
            agent_id: None,
            model_ref: None,
            finish: None,
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        store
            .append_event_and_project(
                "ses_1",
                "message.updated",
                &serde_json::json!({"info": message}).to_string(),
            )
            .unwrap();
        let _ = prompt;
    }
    assert_eq!(message_ids(&store), vec!["msg_a", "msg_b"], "same-millisecond order must be by id");

    store
        .append_event_and_project(
            "ses_1",
            "session.reverted",
            &serde_json::json!({"at": "msg_a"}).to_string(),
        )
        .unwrap();
    // `msg_a` is removed *as well as* everything after it. An off-by-one that
    // keeps it would leave the exact message the user pointed at on screen.
    assert!(message_ids(&store).is_empty(), "{:?}", message_ids(&store));
}

/// A rename is a fact, so it is a logged event, and the read model follows.
#[test]
fn a_rename_is_persisted_by_the_event_alone() {
    let store = store();
    store
        .append_event_and_project(
            "ses_1",
            "session.updated",
            &serde_json::json!({"id": "ses_1", "title": "Investigate the flaky test"}).to_string(),
        )
        .unwrap();

    assert_eq!(title(&store).as_deref(), Some("Investigate the flaky test"));
    store.rebuild_projection("ses_1").unwrap();
    assert_eq!(title(&store).as_deref(), Some("Investigate the flaky test"));
}

/// A rename must not disturb what the session has spent. The rename payload is
/// a whole `Session` in some callers; if the projection copied its token
/// counters it would overwrite the running totals with a stale snapshot.
#[test]
fn a_rename_leaves_the_bill_alone() {
    let store = store();
    publish_turn(&store, 0, "what now", "an answer", 10, 0.5);
    let session = store.session("ses_1").unwrap().unwrap();

    store
        .append_event_and_project(
            "ses_1",
            "session.updated",
            &serde_json::json!({
                "id": "ses_1",
                "title": "renamed",
                "tokens": {"input": 0, "output": 0},
                "cost": 0.0,
            })
            .to_string(),
        )
        .unwrap();

    let after = store.session("ses_1").unwrap().unwrap();
    assert_eq!(after.tokens.input, session.tokens.input, "a rename reset the token count");
    assert!((after.cost - session.cost).abs() < 1e-9, "a rename reset the cost");
    assert_eq!(after.title.as_deref(), Some("renamed"));
}

/// A session list full of `(untitled)` is a session list nobody can use. The
/// title is derived from what the user actually said, and it is derived, so
/// replay produces the same one.
#[test]
fn an_untitled_session_is_named_after_its_first_prompt() {
    let store = store();
    publish_turn(&store, 0, "  why does the sandbox test skip?", "because docker", 10, 0.5);
    assert_eq!(title(&store).as_deref(), Some("why does the sandbox test skip?"));

    store.rebuild_projection("ses_1").unwrap();
    assert_eq!(
        title(&store).as_deref(),
        Some("why does the sandbox test skip?"),
        "replay produced a different title"
    );
}

/// The first prompt names the session, not the fifth. Deriving from the *latest*
/// message would rename a session every time the user asked a follow-up.
#[test]
fn only_the_first_prompt_names_the_session() {
    let store = store();
    publish_turn(&store, 0, "first question", "answer", 10, 0.5);
    publish_turn(&store, 1, "a completely different question", "answer", 10, 0.5);
    assert_eq!(title(&store).as_deref(), Some("first question"));
}

/// A title the user chose must survive. Auto-titling that overwrites a rename is
/// worse than no auto-titling at all.
#[test]
fn auto_titling_never_overwrites_a_chosen_title() {
    let store = store();
    store
        .append_event_and_project(
            "ses_1",
            "session.updated",
            &serde_json::json!({"id": "ses_1", "title": "my own name"}).to_string(),
        )
        .unwrap();
    publish_turn(&store, 0, "why is this failing", "answer", 10, 0.5);
    assert_eq!(title(&store).as_deref(), Some("my own name"));
}

/// An assistant message is not a prompt. Titleing a session from what the model
/// said would be nonsense on arrival.
#[test]
fn an_assistant_first_message_does_not_name_the_session() {
    let store = store();
    let message = Message {
        id: "msg_a0".to_string(),
        session_id: "ses_1".to_string(),
        role: Role::Assistant,
        created_at: 2_000,
        completed_at: Some(2_000),
        agent_id: None,
        model_ref: None,
        finish: Some("stop".to_string()),
        error: None,
        tokens: TokenUsage::default(),
        cost: 0.0,
    };
    store
        .append_event_and_project(
            "ses_1",
            "message.updated",
            &serde_json::json!({"info": message}).to_string(),
        )
        .unwrap();
    let part = Part {
        id: "prt_a0".to_string(),
        message_id: "msg_a0".to_string(),
        session_id: "ses_1".to_string(),
        ordinal: 0,
        kind: PartKind::Text,
        text: Some("here is my answer".to_string()),
        tool_call_id: None,
        tool_name: None,
        tool_input: None,
        tool_output: None,
        tool_error: None,
        tool_status: None,
        tool_metadata: None,
        created_at: 2_000,
        completed_at: Some(2_000),
    };
    store
        .append_event_and_project(
            "ses_1",
            "message.part.updated",
            &serde_json::to_string(&part).unwrap(),
        )
        .unwrap();
    assert_eq!(title(&store), None);
}

/// Titles come from pasting a URL or a diff as often as from a sentence. These
/// are the shapes that must not become the session's name.
#[test]
fn a_title_is_one_line_and_stops_at_the_length_limit() {
    let derive = neurust_store::project::derive_title;

    assert_eq!(derive("hello\nworld").as_deref(), Some("hello"), "only the first line");
    assert_eq!(derive("   \n\n  "), None, "nothing to say is not a title");
    assert_eq!(derive("```rust\nfn main() {}\n```").as_deref(), Some("fn main() {}"));
    assert_eq!(derive("# Fix the build").as_deref(), Some("Fix the build"));
    assert_eq!(derive("- a bullet point").as_deref(), Some("a bullet point"));
    assert_eq!(derive("what is this?").as_deref(), Some("what is this?"), "a trailing ? is kept");
    assert_eq!(
        derive("it works now.").as_deref(),
        Some("it works now"),
        "trailing punctuation is dropped"
    );

    let long = "word ".repeat(40);
    let title = derive(&long).expect("a long prompt still has a title");
    assert!(title.chars().count() <= 60, "title was {} chars", title.chars().count());
    assert!(!title.ends_with(' '), "a truncated title must not trail a space");
    assert!(long.starts_with(title.trim()), "a truncated title is a prefix of the input");
}

/// The boundary check is what stops a fork of "the last 400 messages" being
/// mistaken for a fork of the session.
#[test]
fn a_transcript_prefix_stops_at_its_boundary() {
    let store = store();
    for index in 0..3 {
        publish_turn(&store, index, "what now", "an answer", 10, 0.5);
    }
    let prefix = store.transcript("ses_1", Some("msg_u1"), 100).unwrap();
    assert_eq!(
        prefix.iter().map(|entry| entry.message.id.clone()).collect::<Vec<_>>(),
        vec!["msg_u0", "msg_a0", "msg_u1"]
    );
    assert_eq!(store.transcript("ses_1", None, 100).unwrap().len(), 6);
}

/// The `limit` is the *tail* for context building but a hard bound for a fork,
/// so a fork of a long session is a fork of a known prefix rather than a silent
/// truncation.
#[test]
fn a_transcript_prefix_respects_its_limit() {
    let store = store();
    for index in 0..5 {
        publish_turn(&store, index, "what now", "an answer", 10, 0.5);
    }
    assert_eq!(store.transcript("ses_1", None, 10).unwrap().len(), 10);
    assert_eq!(store.transcript("ses_1", None, 4).unwrap().len(), 4);
}

/// A boundary that is not in the transcript is an error, not a guess.
#[test]
fn an_unknown_boundary_is_an_error_not_a_guess() {
    let store = store();
    publish_turn(&store, 0, "what now", "an answer", 10, 0.5);
    let error = store.transcript("ses_1", Some("msg_nope"), 100).unwrap_err();
    assert!(
        error.to_string().contains("msg_nope"),
        "the error should name what was missing: {error}"
    );
    // And it must not have disturbed anything on the way to failing.
    assert_eq!(store.transcript("ses_1", None, 100).unwrap().len(), 2);
}

/// `now_ms` is imported for the fixtures above; keep the dependency honest.
#[test]
fn the_fixture_clock_is_wired() {
    assert!(now_ms() > 0);
}
