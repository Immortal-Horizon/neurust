//! Round-trip tests for the store's queries.

use neurust_store::{Message, Part, PartKind, Role, Session, Store, TokenUsage, ToolStatus};

fn now() -> i64 {
    neurust_store::store::now_ms()
}

fn store() -> Store {
    Store::memory().unwrap()
}

fn session(id: &str, project: &str) -> Session {
    Session {
        id: id.to_string(),
        parent_id: None,
        forked_from: None,
        project_id: project.to_string(),
        title: Some("Fix the build".to_string()),
        agent_id: Some("build".to_string()),
        model_ref: Some("anthropic/claude-sonnet-4-6".to_string()),
        permission_mode: neurust_core::permission::Mode::DenyAll,
        policy_generation: 0,
        pinned: false,
        created_at: now(),
        updated_at: now(),
        archived_at: None,
        tokens: TokenUsage::default(),
        cost: 0.0,
    }
}

fn message(id: &str, session_id: &str, role: Role) -> Message {
    Message {
        id: id.to_string(),
        session_id: session_id.to_string(),
        role,
        created_at: now(),
        completed_at: None,
        agent_id: None,
        model_ref: None,
        finish: None,
        error: None,
        tokens: TokenUsage::default(),
        cost: 0.0,
    }
}

fn text_part(id: &str, message_id: &str, ordinal: u32, text: &str) -> Part {
    Part {
        id: id.to_string(),
        message_id: message_id.to_string(),
        session_id: "ses_1".to_string(),
        ordinal,
        kind: PartKind::Text,
        text: Some(text.to_string()),
        tool_call_id: None,
        tool_name: None,
        tool_input: None,
        tool_output: None,
        tool_error: None,
        tool_status: None,
        tool_metadata: None,
        created_at: now(),
        completed_at: None,
    }
}

#[test]
fn projects_are_created_once() {
    let store = store();
    let first = store.ensure_project("/work").unwrap();
    let second = store.ensure_project("/work").unwrap();
    assert_eq!(first, second);
    assert!(first.starts_with("prj_"));
    let project = store.project(&first).unwrap().unwrap();
    assert_eq!(project.directory, "/work");
}

#[test]
fn sessions_round_trip_and_list_newest_first() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    let mut older = session("ses_1", &project);
    older.updated_at = now() - 1000;
    let newer = session("ses_2", &project);
    store.create_session(&older).unwrap();
    store.create_session(&newer).unwrap();

    let loaded = store.session("ses_2").unwrap().unwrap();
    assert_eq!(loaded.model_ref.as_deref(), Some("anthropic/claude-sonnet-4-6"));
    assert_eq!(loaded.agent_id.as_deref(), Some("build"));

    let list = store.sessions(&project, 10).unwrap();
    assert_eq!(list.len(), 2);
    assert_eq!(list[0].id, "ses_2");
}

#[test]
fn pinned_sessions_are_durable_and_sorted_before_recent_sessions() {
    let store = store();
    let project = store.ensure_project("/pinned").unwrap();
    let mut older = session("ses_pinned", &project);
    older.updated_at = now() - 1000;
    let newer = session("ses_recent", &project);
    store.create_session(&older).unwrap();
    store.create_session(&newer).unwrap();

    store.set_session_pinned("ses_pinned", true).unwrap();

    let pinned = store.session("ses_pinned").unwrap().unwrap();
    assert!(pinned.pinned);
    assert_eq!(pinned.updated_at, older.updated_at);
    let sessions = store.sessions(&project, 10).unwrap();
    assert_eq!(
        sessions.iter().map(|session| session.id.as_str()).collect::<Vec<_>>(),
        ["ses_pinned", "ses_recent"]
    );

    store.set_session_pinned("ses_pinned", false).unwrap();
    assert!(!store.session("ses_pinned").unwrap().unwrap().pinned);
    assert_eq!(store.sessions(&project, 10).unwrap()[0].id, "ses_recent");
}

#[test]
fn a_session_mode_change_is_durable_and_advances_its_generation() {
    let store = store();
    let project = store.ensure_project("/mode-test").unwrap();
    let mut session = session("ses_mode", &project);
    session.permission_mode = neurust_core::permission::Mode::Prompt;
    store.create_session(&session).unwrap();

    let generation =
        store.set_session_mode("ses_mode", neurust_core::permission::Mode::AutoAccept).unwrap();
    let stored = store.session("ses_mode").unwrap().unwrap();

    assert_eq!(generation, 1);
    assert_eq!(stored.permission_mode, neurust_core::permission::Mode::AutoAccept);
    assert_eq!(stored.policy_generation, generation);

    let unchanged =
        store.set_session_mode("ses_mode", neurust_core::permission::Mode::AutoAccept).unwrap();
    assert_eq!(unchanged, generation, "reselecting the current mode is not a policy change");
}

#[test]
fn the_session_policy_port_round_trips_sandbox_selections() {
    let store = store();
    let project = store.ensure_project("/session-policy-port").unwrap();
    store.create_session(&session("ses_policy", &project)).unwrap();

    let policy_store: &dyn neurust_core::log::SessionPolicyStore = &store;
    neurust_core::conformance::session_policy(policy_store, "ses_policy");
}

#[test]
fn sessions_carry_child_sessions_separately() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    let mut child = session("ses_child", &project);
    child.parent_id = Some("ses_1".to_string());
    store.create_session(&session("ses_1", &project)).unwrap();
    store.create_session(&child).unwrap();

    let list = store.sessions(&project, 10).unwrap();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].id, "ses_1");
}

/// Usage accumulates onto the session through the projector.
///
/// Driven by a real `session.step.ended` event rather than a store method,
/// because `add_session_usage` was a **second** writer to the very counters
/// that `update_session` was fixed to stop touching. It had no production
/// callers, so "exactly one writer" held only because the second one was
/// unreachable, which is how the original defect came back twice. The method is
/// gone; the invariant is now structural rather than a fact about reachability.
#[test]
fn usage_accumulates_on_sessions() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    store.create_session(&session("ses_1", &project)).unwrap();

    for (input, output, reasoning, cache_read, cost) in [(10, 5, 2, 4, 0.01), (1, 1, 0, 0, 0.005)] {
        let payload = serde_json::json!({
            "sessionID": "ses_1",
            "assistantMessageID": "msg_1",
            "finish": "stop",
            "cost": cost,
            "tokens": {
                "input": input,
                "output": output,
                "reasoning": reasoning,
                "cacheRead": cache_read,
                "cacheWrite": 0,
            },
        });
        store
            .append_event_and_project("ses_1", "session.step.ended", &payload.to_string())
            .unwrap();
    }

    let loaded = store.session("ses_1").unwrap().unwrap();
    assert_eq!(loaded.tokens.input, 11);
    assert_eq!(loaded.tokens.output, 6);
    assert_eq!(loaded.tokens.reasoning, 2);
    assert!((loaded.cost - 0.015).abs() < 1e-9);
}

#[test]
fn messages_and_parts_round_trip_in_order() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    store.create_session(&session("ses_1", &project)).unwrap();

    let user = message("msg_1", "ses_1", Role::User);
    let assistant = message("msg_2", "ses_1", Role::Assistant);
    store.insert_message(&user).unwrap();
    store.insert_message(&assistant).unwrap();

    store.insert_part(&text_part("prt_1", "msg_2", 0, "Hello")).unwrap();
    store
        .insert_part(&Part {
            id: "prt_2".to_string(),
            message_id: "msg_2".to_string(),
            session_id: "ses_1".to_string(),
            ordinal: 1,
            kind: PartKind::Tool,
            text: None,
            tool_call_id: Some("call_1".to_string()),
            tool_name: Some("read".to_string()),
            tool_input: Some("{\"path\":\"a.rs\"}".to_string()),
            tool_output: Some("file contents".to_string()),
            tool_error: None,
            tool_status: Some(ToolStatus::Completed),
            tool_metadata: Some(serde_json::json!({"lines": 3})),
            created_at: now(),
            completed_at: Some(now()),
        })
        .unwrap();

    let history = store.messages_with_parts("ses_1", 50).unwrap();
    assert_eq!(history.len(), 2);
    assert_eq!(history[1].parts.len(), 2);
    assert_eq!(history[1].parts[0].text.as_deref(), Some("Hello"));
    let tool = &history[1].parts[1];
    assert_eq!(tool.tool_status, Some(ToolStatus::Completed));
    assert_eq!(tool.tool_metadata.as_ref().unwrap()["lines"], 3);
    assert_eq!(tool.tool_input.as_deref(), Some("{\"path\":\"a.rs\"}"));
}

#[test]
fn transcript_pages_are_oldest_first_and_do_not_overlap() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    store.create_session(&session("ses_1", &project)).unwrap();
    for (id, created_at) in [("msg_1", 1), ("msg_2", 2), ("msg_3", 3)] {
        let mut item = message(id, "ses_1", Role::User);
        item.created_at = created_at;
        store.insert_message(&item).unwrap();
    }

    let first = store.messages_page_with_parts("ses_1", 0, 2).unwrap();
    let second = store.messages_page_with_parts("ses_1", 2, 2).unwrap();
    assert_eq!(
        first.iter().map(|entry| entry.message.id.as_str()).collect::<Vec<_>>(),
        ["msg_1", "msg_2"]
    );
    assert_eq!(second.iter().map(|entry| entry.message.id.as_str()).collect::<Vec<_>>(), ["msg_3"]);
}

#[test]
fn repeated_provider_call_ids_are_isolated_in_sqlite() {
    use neurust_core::{bus::Bus, session::stream::StreamCollector};
    use std::sync::Arc;

    let store = Arc::new(store());
    let bus = Bus::with_log(16, store.clone());
    let project = store.ensure_project("/repo").unwrap();
    for id in ["ses_1", "ses_2"] {
        store.create_session(&session(id, &project)).unwrap();
    }
    let cases =
        [("ses_1", "msg_a", "alpha"), ("ses_1", "msg_b", "beta"), ("ses_2", "msg_c", "gamma")];
    for (sid, mid, output) in cases {
        store.insert_message(&message(mid, sid, Role::Assistant)).unwrap();
        let mut collector = StreamCollector::new(mid.into(), sid.into(), bus.clone());
        collector.tool_start(0, "gemini_0".into(), "read".into());
        collector.tool_delta(0, "{}");
        collector.tool_end(0);
        let call = &collector.tool_calls()[0];
        let worker = collector.clone();
        worker.tool_started(call, 0);
        worker.finish_tool(call, 0, ToolStatus::Completed, Some(output.into()), None, None);
    }
    // Verify all owners after the last call, not just the most recent output.
    for (sid, mid, output) in cases {
        let parts = store.parts(mid).unwrap();
        assert_eq!(parts.len(), 1);
        let part = &parts[0];
        assert_eq!(part.session_id, sid);
        assert_eq!(part.message_id, mid);
        assert_eq!(part.tool_call_id.as_deref(), Some("gemini_0"));
        assert_eq!(part.tool_status, Some(ToolStatus::Completed));
        assert_eq!(part.tool_output.as_deref(), Some(output));
    }
}

#[test]
fn parts_are_upserted_by_id() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    store.create_session(&session("ses_1", &project)).unwrap();
    store.insert_message(&message("msg_1", "ses_1", Role::Assistant)).unwrap();

    let mut part = text_part("prt_1", "msg_1", 0, "Hello");
    part.tool_status = None;
    store.insert_part(&part).unwrap();

    part.text = Some("Hello world".to_string());
    part.completed_at = Some(now());
    store.insert_part(&part).unwrap();

    let parts = store.parts("msg_1").unwrap();
    assert_eq!(parts.len(), 1);
    assert_eq!(parts[0].text.as_deref(), Some("Hello world"));
    assert!(parts[0].completed_at.is_some());
}

#[test]
fn part_id_cannot_update_another_message_or_session() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    store.create_session(&session("ses_1", &project)).unwrap();
    store.create_session(&session("ses_2", &project)).unwrap();
    store.insert_message(&message("msg_1", "ses_1", Role::Assistant)).unwrap();
    store.insert_message(&message("msg_2", "ses_2", Role::Assistant)).unwrap();

    let original = text_part("prt_shared", "msg_1", 0, "private to session one");
    store.insert_part(&original).unwrap();

    let conflicting = text_part("prt_shared", "msg_2", 0, "session two data");
    assert!(store.insert_part(&conflicting).is_err());

    let first = store.parts("msg_1").unwrap();
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].session_id, "ses_1");
    assert_eq!(first[0].text.as_deref(), Some("private to session one"));
    assert!(store.parts("msg_2").unwrap().is_empty());
}

#[test]
fn saved_permissions_deduplicate() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    store.save_permission(&project, "edit", &["*.rs".to_string(), "*.md".to_string()]).unwrap();
    store.save_permission(&project, "edit", &["*.rs".to_string()]).unwrap();

    let saved = store.saved_permissions(&project).unwrap();
    assert_eq!(saved.len(), 2);
    assert!(saved.iter().any(|rule| rule.resource == "*.rs"));

    store.delete_saved_permission(&saved[0].id).unwrap();
    assert_eq!(store.saved_permissions(&project).unwrap().len(), 1);
}

#[test]
fn kv_values_round_trip_json() {
    let store = store();
    store.kv_set("theme", &serde_json::json!({"name": "nord", "dark": true})).unwrap();
    let value = store.kv_get("theme").unwrap().unwrap();
    assert_eq!(value["name"], "nord");
    store.kv_remove("theme").unwrap();
    assert!(store.kv_get("theme").unwrap().is_none());
}

#[test]
fn deleting_a_session_cascades_to_messages_and_parts() {
    let store = store();
    let project = store.ensure_project("/repo").unwrap();
    store.create_session(&session("ses_1", &project)).unwrap();
    store.insert_message(&message("msg_1", "ses_1", Role::User)).unwrap();
    store.insert_part(&text_part("prt_1", "msg_1", 0, "hi")).unwrap();

    store.delete_session("ses_1").unwrap();
    assert!(store.session("ses_1").unwrap().is_none());
    assert!(store.message("msg_1").unwrap().is_none());
    assert!(store.part("prt_1").unwrap().is_none());
}
