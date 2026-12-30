//! Undoing a revert.
//!
//! The feature rests on one claim: a revert did not destroy anything; it only
//! moved the read model, so the log can put it back. If that is true, undo is
//! replay, not a backup-and-restore problem.
//!
//! And on one rule: the window closes as soon as anything new is said. Splicing
//! the old exchange onto a new conversation would read as something the user
//! said after the fact.

use neurust_store::store::now_ms;
use neurust_store::{Message, Part, PartKind, Role, Store, TokenUsage};
use serde_json::json;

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

fn ids(store: &Store) -> Vec<String> {
    store.transcript("ses_1", None, 100).unwrap().into_iter().map(|e| e.message.id).collect()
}

#[test]
fn retry_discards_only_the_open_assistant_attempt_in_memory_and_sqlite() {
    use neurust_core::bus::kind;
    use neurust_core::log::{EventLog, Transcript};
    use neurust_core::memory::Memory;

    fn check(db: &(impl EventLog + Transcript)) {
        let append = |kind: &str, payload: serde_json::Value| {
            db.append("ses_1", kind, &payload.to_string()).unwrap();
        };
        for (id, role, completed) in
            [("a", "user", None), ("b", "assistant", Some(2)), ("c", "assistant", None)]
        {
            append(
                kind::MESSAGE_UPDATED,
                json!({
                    "info": {"id": id, "session_id": "ses_1", "role": role,
                             "created_at": 1, "completed_at": completed},
                    "parts": [{"id": format!("text_{id}"), "message_id": id, "session_id": "ses_1",
                               "ordinal": 0, "kind": "text", "text": "original", "created_at": 1}]
                }),
            );
        }
        let part = |id: &str, kind: &str, ordinal: u32| {
            json!({"id": id, "message_id": "c", "session_id": "ses_1", "ordinal": ordinal,
                   "kind": kind, "created_at": 1})
        };
        append(kind::MESSAGE_PART_UPDATED, part("thought", "reasoning", 1));
        let mut old = part("tool_old", "tool", 2);
        old["tool_call_id"] = json!("old");
        old["tool_status"] = json!("pending");
        append(kind::MESSAGE_PART_UPDATED, old);
        append(kind::RETRY_SCHEDULED, json!({}));
        assert_eq!(db.transcript_counts("ses_1").unwrap(), (3, 5));
        for id in ["a", "b", "c", "c"] {
            append(kind::RETRY_SCHEDULED, json!({"assistantMessageID": id}));
        }
        assert_eq!(db.transcript_counts("ses_1").unwrap(), (3, 2));
        let mut new = part("tool_new", "tool", 2);
        new["tool_call_id"] = json!("new");
        new["tool_output"] = json!("success");
        new["tool_status"] = json!("completed");
        append(kind::MESSAGE_PART_UPDATED, new);
        let verify = || {
            let rows = db.messages_with_parts("ses_1", 10).unwrap();
            assert_eq!(rows.len(), 3);
            for row in &rows[..2] {
                assert_eq!(row.parts[0].text.as_deref(), Some("original"));
            }
            assert_eq!(rows[2].parts.len(), 1);
            assert_eq!(rows[2].parts[0].tool_call_id.as_deref(), Some("new"));
            assert_eq!(rows[2].parts[0].tool_output.as_deref(), Some("success"));
        };
        verify();
        let before = db.cursor("ses_1").unwrap();
        db.rebuild("ses_1").unwrap();
        assert_eq!(db.cursor("ses_1").unwrap(), before);
        verify();
    }
    check(&Memory::new());
    check(&store());
}

/// One user prompt and one answered assistant step.
fn turn(store: &Store, index: u32) {
    let at = now_ms() + index as i64;
    for (suffix, role, offset) in [("u", Role::User, 0), ("a", Role::Assistant, 1)] {
        let id = format!("msg_{suffix}{index}");
        let message = Message {
            id: id.clone(),
            session_id: "ses_1".to_string(),
            role,
            created_at: at + offset,
            completed_at: Some(at + offset),
            agent_id: None,
            model_ref: Some("anthropic/claude-sonnet-4-6".to_string()),
            finish: if role == Role::Assistant { Some("stop".to_string()) } else { None },
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        store
            .append_event_and_project(
                "ses_1",
                "message.updated",
                &json!({"info": message}).to_string(),
            )
            .unwrap();
        let part = Part {
            id: format!("prt_{suffix}{index}"),
            message_id: id.clone(),
            session_id: "ses_1".to_string(),
            ordinal: 0,
            kind: PartKind::Text,
            text: Some(format!("turn {index}")),
            tool_call_id: None,
            tool_name: None,
            tool_input: None,
            tool_output: None,
            tool_error: None,
            tool_status: None,
            tool_metadata: None,
            created_at: at + offset,
            completed_at: Some(at + offset),
        };
        store
            .append_event_and_project(
                "ses_1",
                "message.part.updated",
                &serde_json::to_string(&part).unwrap(),
            )
            .unwrap();
        if role == Role::Assistant {
            store
                .append_event_and_project(
                    "ses_1",
                    "session.step.ended",
                    &json!({
                        "assistantMessageID": id,
                        "sessionID": "ses_1",
                        "finish": "stop",
                        "cost": 0.25,
                        "tokens": {"input": 100, "output": 50, "reasoning": 0, "cacheRead": 10},
                    })
                    .to_string(),
                )
                .unwrap();
        }
    }
}

fn revert(store: &Store, at: Option<&str>) {
    let payload = json!({
        "at": at,
        "removedMessages": 2,
        "removedParts": 2,
        "pendingPrompts": 0,
    });
    store.append_event_and_project("ses_1", "session.reverted", &payload.to_string()).unwrap();
}

fn undo(store: &Store) {
    let undoable = store.undoable_revert("ses_1").unwrap().expect("an undoable revert");
    let payload = json!({"undoing": undoable.seq, "from": undoable.from});
    store.append_event_and_project("ses_1", "session.revert.undone", &payload.to_string()).unwrap();
}

/// A session that was never reverted has nothing to undo. Trivial, but the
/// alternative is a UI offering an undo that silently does nothing.
#[test]
fn a_session_with_no_revert_has_nothing_to_undo() {
    let store = store();
    turn(&store, 0);
    assert!(store.undoable_revert("ses_1").unwrap().is_none());
    assert!(store.undoable_revert("ses_nothing").unwrap().is_none());
}

/// The headline claim: nothing was destroyed, so everything comes back,
/// messages, parts, *and* the money.
#[test]
fn an_undo_puts_the_messages_and_the_bill_back() {
    let store = store();
    for index in 0..3 {
        turn(&store, index);
    }
    let before = ids(&store);
    assert_eq!(before.len(), 6);
    let bill = store.session("ses_1").unwrap().unwrap();

    revert(&store, Some("msg_u1"));
    assert_eq!(ids(&store), vec!["msg_u0", "msg_a0"]);
    let truncated = store.session("ses_1").unwrap().unwrap();
    assert_eq!(truncated.tokens.input, 100, "the bill did not follow the revert");

    undo(&store);

    assert_eq!(ids(&store), before, "the undo did not restore the transcript");
    let restored = store.session("ses_1").unwrap().unwrap();
    assert_eq!(restored.tokens.input, bill.tokens.input, "tokens did not come back");
    assert_eq!(restored.tokens.cache_read, bill.tokens.cache_read);
    assert!((restored.cost - bill.cost).abs() < 1e-9, "cost did not come back");
}

#[test]
fn undo_scopes_reused_legacy_tool_ids_exactly_like_full_rebuild() {
    let store = store();
    // Model a legacy log, bypassing today's live collector and projector.
    // Both the inline and standalone forms carry the same old local part ID.
    for (id, output) in [("first", "alpha"), ("second", "beta")] {
        let info = json!({"id": id, "session_id": "ses_1", "role": "assistant", "created_at": 1});
        let part = json!({
            "id": "prt_0", "message_id": id, "session_id": "ses_1", "ordinal": 2,
            "kind": "tool", "tool_name": "lookup", "tool_call_id": "gemini_0",
            "tool_status": "completed", "tool_output": output, "created_at": 1
        });
        if id == "first" {
            store
                .append_event(
                    "ses_1",
                    "message.updated",
                    &json!({"info": info, "parts": [part]}).to_string(),
                )
                .unwrap();
        } else {
            store
                .append_event("ses_1", "message.updated", &json!({"info": info}).to_string())
                .unwrap();
            store.append_event("ses_1", "message.part.updated", &part.to_string()).unwrap();
        }
    }
    let check = || {
        let mut keys = Vec::new();
        for (id, output) in [("first", "alpha"), ("second", "beta")] {
            let parts = store.parts(id).unwrap();
            assert_eq!(parts.len(), 1);
            assert_eq!(parts[0].tool_call_id.as_deref(), Some("gemini_0"));
            assert_eq!(parts[0].tool_output.as_deref(), Some(output));
            keys.push(parts[0].id.clone());
        }
        assert_ne!(keys[0], keys[1]);
        keys
    };
    store.rebuild_projection("ses_1").unwrap();
    let rebuilt = check();
    revert(&store, None);
    undo(&store);
    assert_eq!(check(), rebuilt);
    store.rebuild_projection("ses_1").unwrap();
    assert_eq!(check(), rebuilt);
}

#[test]
fn undo_replays_each_execution_claim_with_its_own_event_sequence() {
    let store = store();
    turn(&store, 0);

    for _ in 0..2 {
        let started =
            store.append_event_and_project("ses_1", "session.execution.started", "{}").unwrap();
        store
            .append_event_and_project(
                "ses_1",
                "session.execution.succeeded",
                &json!({"execution_id": started.seq}).to_string(),
            )
            .unwrap();
    }

    revert(&store, None);
    undo(&store);

    assert_eq!(ids(&store).len(), 2);
    assert!(!store.has_execution_claim("ses_1").unwrap());
}

/// The parts too. A restored message with no text renders as an empty bubble,
/// which looks like data loss even though the text is still in the log.
#[test]
fn an_undo_restores_the_parts_too() {
    let store = store();
    turn(&store, 0);
    revert(&store, Some("msg_u0"));
    assert!(store.parts("msg_u0").unwrap().is_empty());

    undo(&store);
    let parts = store.parts("msg_u0").unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].text.as_deref(), Some("turn 0"));
}

/// The window closes when the user says something new. This is the rule the
/// whole feature hangs on, so it is tested from both sides: immediately after a
/// revert, and immediately after a new message.
#[test]
fn the_window_closes_when_a_new_message_arrives() {
    let store = store();
    for index in 0..2 {
        turn(&store, index);
    }
    revert(&store, Some("msg_u1"));
    assert!(store.undoable_revert("ses_1").unwrap().is_some(), "a fresh revert is not undoable");

    // The user writes into the conversation again.
    turn(&store, 9);
    assert!(
        store.undoable_revert("ses_1").unwrap().is_none(),
        "a revert stayed undoable after the user spoke again"
    );
}

/// Undoing twice must not undo twice. The second attempt finds the last event was
/// already an undo and says so.
#[test]
fn a_revert_can_only_be_undone_once() {
    let store = store();
    for index in 0..3 {
        turn(&store, index);
    }
    revert(&store, Some("msg_u1"));
    undo(&store);
    let restored = ids(&store);

    assert!(
        store.undoable_revert("ses_1").unwrap().is_none(),
        "an undone revert is still undoable"
    );

    // A second undo attempt would be a no-op; the caller is expected to have
    // checked. Asserting the guard rather than the damage it prevents.
    let undoable = store.undoable_revert("ses_1").unwrap();
    assert!(undoable.is_none());
    assert_eq!(ids(&store), restored);
}

#[test]
fn memory_and_sqlite_agree_on_revert_boundaries_parts_and_undo_windows() {
    use neurust_core::bus::kind;
    use neurust_core::log::{EventLog, Transcript};
    use neurust_core::memory::Memory;

    fn check(db: &(impl EventLog + Transcript)) {
        let append = |kind: &str, payload: serde_json::Value| {
            db.append("ses_1", kind, &payload.to_string()).unwrap().seq
        };
        let add = |id: &str| {
            let part = |n: u32| {
                json!({"id": format!("{id}_{n}"), "message_id": id, "session_id": "ses_1",
                       "ordinal": n, "kind": "text", "text": id, "created_at": 1})
            };
            append(
                kind::MESSAGE_UPDATED,
                json!({"info": {"id": id, "session_id": "ses_1", "role": "user", "created_at": 1},
                       "parts": [part(1), part(0)]}),
            );
        };
        let verify = |expected: &[&str]| {
            let rows = db.messages_with_parts("ses_1", 10).unwrap();
            assert_eq!(rows.len(), expected.len());
            for (row, &id) in rows.iter().zip(expected) {
                assert_eq!(row.message.id, id);
                assert_eq!(row.parts.len(), 2);
                assert_eq!(row.parts[0].id, format!("{id}_0"));
                assert_eq!(row.parts[1].id, format!("{id}_1"));
            }
        };
        for id in ["c", "a", "b"] {
            add(id);
        }
        verify(&["a", "b", "c"]);
        let seq = append(
            kind::SESSION_REVERTED,
            json!({"at": "b", "removedMessages": 2, "removedParts": 4}),
        );
        verify(&["a"]);
        let undoable = db.undoable_revert("ses_1").unwrap().unwrap();
        assert_eq!(undoable.seq, seq);
        assert_eq!(undoable.from.as_deref(), Some("b"));
        assert_eq!((undoable.removed_messages, undoable.removed_parts), (2, 4));
        append(kind::SESSION_REVERT_UNDONE, json!({"undoing": seq}));
        assert!(db.undoable_revert("ses_1").unwrap().is_none());
        verify(&["a", "b", "c"]);
        append(kind::SESSION_REVERTED, json!({"at": "c"}));
        let full = append(kind::SESSION_REVERTED, json!({"at": null}));
        verify(&[]);
        append(kind::SESSION_REVERT_UNDONE, json!({"undoing": full}));
        verify(&["a", "b"]);
        db.rebuild("ses_1").unwrap();
        verify(&["a", "b"]);
        append(kind::SESSION_REVERTED, json!({"at": "b"}));
        add("d");
        assert!(db.undoable_revert("ses_1").unwrap().is_none());
        verify(&["a", "d"]);
        // A reused message ID must not resurrect parts from the removed row.
        append(
            kind::MESSAGE_UPDATED,
            json!({"info": {"id": "b", "session_id": "ses_1", "role": "user", "created_at": 2}}),
        );
        assert_eq!(db.transcript_counts("ses_1").unwrap(), (3, 4));
    }
    check(&Memory::new());
    check(&store());
}

/// Two reverts in a row: undo takes back the most recent one, which leaves the
/// session where the *first* revert left it, not where it started.
#[test]
fn undoing_the_last_of_two_reverts_restores_to_the_first() {
    let store = store();
    for index in 0..3 {
        turn(&store, index);
    }
    revert(&store, Some("msg_a2"));
    assert_eq!(ids(&store), vec!["msg_u0", "msg_a0", "msg_u1", "msg_a1", "msg_u2"]);

    revert(&store, Some("msg_u2"));
    assert_eq!(ids(&store), vec!["msg_u0", "msg_a0", "msg_u1", "msg_a1"]);

    undo(&store);
    assert_eq!(
        ids(&store),
        vec!["msg_u0", "msg_a0", "msg_u1", "msg_a1", "msg_u2"],
        "undo restored further back than the revert it undid"
    );
}

/// An undo of a revert that emptied the session puts the whole conversation
/// back. "Start over" and "put it back" are the same pair.
#[test]
fn an_undo_of_a_full_emptying_restores_everything() {
    let store = store();
    for index in 0..3 {
        turn(&store, index);
    }
    let before = ids(&store);

    revert(&store, None);
    assert!(ids(&store).is_empty());
    assert_eq!(store.session("ses_1").unwrap().unwrap().cost, 0.0);

    undo(&store);
    assert_eq!(ids(&store), before);
    assert!((store.session("ses_1").unwrap().unwrap().cost - 0.75).abs() < 1e-9);
}

/// The log is authoritative, so an undo has to survive a full rebuild. An undo
/// that only worked on the live read model would put the messages back and then
/// lose them again on the next recovery.
#[test]
fn an_undo_survives_a_projection_rebuild() {
    let store = store();
    for index in 0..3 {
        turn(&store, index);
    }
    let before = ids(&store);
    revert(&store, Some("msg_u1"));
    undo(&store);

    store.rebuild_projection("ses_1").unwrap();
    assert_eq!(ids(&store), before, "replay undid the undo");
}

/// A rebuild walks the log from the start: revert, then undo, then whatever came
/// after. The undo's own replay has to produce the same answer the live path did,
/// or recovery silently rewrites history.
#[test]
fn a_rebuild_reproduces_the_undone_state() {
    let store = store();
    for index in 0..3 {
        turn(&store, index);
    }
    revert(&store, Some("msg_u1"));
    undo(&store);
    let live = ids(&store);

    store.rebuild_projection("ses_1").unwrap();
    assert_eq!(ids(&store), live);
    assert_eq!(store.session("ses_1").unwrap().unwrap().tokens.input, 300);
}

/// An undo payload naming no sequence replays nothing. Emptying the session
/// because a field was missing is the one failure mode worth refusing outright.
#[test]
fn an_undo_with_no_sequence_changes_nothing() {
    let store = store();
    turn(&store, 0);
    let before = ids(&store);
    store.append_event_and_project("ses_1", "session.revert.undone", "{}").unwrap();
    assert_eq!(ids(&store), before, "an undo with no sequence emptied the session");
}

/// The undoability record carries what the revert removed, so the confirmation
/// can say what is coming back rather than just "undo?".
#[test]
fn the_undoable_record_says_what_will_come_back() {
    let store = store();
    for index in 0..3 {
        turn(&store, index);
    }
    revert(&store, Some("msg_u1"));

    let undoable = store.undoable_revert("ses_1").unwrap().unwrap();
    assert_eq!(undoable.from.as_deref(), Some("msg_u1"));
    assert_eq!(undoable.removed_messages, 2);
    assert_eq!(undoable.removed_parts, 2);
    assert!(undoable.seq > 0, "the revert's sequence was not recorded");
}
