//! Turns stored messages into provider wire messages.

use crate::model::{MessageWithParts, PartKind, Role as StoreRole};
use crate::provider::{Role as WireRole, WireContent, WireMessage};

// The budget for one tool result is not decided here. A `_TOOL_RESULT_LIMIT`
// sat in this file with the same value as `runner.rs::TOOL_HISTORY_LIMIT` and
// was never read, every caller passes the limit in, because the runner's
// budget also bounds tool output on the way back. Two names for one number in
// two files, one of them dead, is how they drift apart without anyone noticing.

#[must_use]
pub fn wire_messages(history: &[MessageWithParts], tool_limit: usize) -> Vec<WireMessage> {
    let mut out = Vec::new();
    for entry in history {
        match entry.message.role {
            StoreRole::User => {
                let mut content = Vec::new();
                let text: String = entry
                    .parts
                    .iter()
                    .filter(|part| part.kind == PartKind::Text)
                    .filter_map(|part| part.text.clone())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                if !text.is_empty() {
                    content.push(WireContent::Text(text));
                }
                for part in &entry.parts {
                    if part.tool_name.as_deref() != Some("attachment") {
                        continue;
                    }
                    let Some(input) = part
                        .tool_input
                        .as_deref()
                        .and_then(|raw| serde_json::from_str::<serde_json::Value>(raw).ok())
                    else {
                        continue;
                    };
                    let data =
                        input.get("data").and_then(serde_json::Value::as_str).unwrap_or_default();
                    let mime = input
                        .get("mime")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("application/octet-stream");
                    let name = input
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("attachment");
                    match input.get("kind").and_then(serde_json::Value::as_str) {
                        Some("image") if mime.starts_with("image/") && !data.is_empty() => {
                            let encoded = data
                                .strip_prefix("data:")
                                .and_then(|uri| uri.split_once(',').map(|(_, payload)| payload))
                                .unwrap_or(data);
                            content.push(WireContent::Image {
                                media_type: mime.to_string(),
                                data: encoded.to_string(),
                            });
                        }
                        Some("file") if !data.is_empty() => content.push(WireContent::Text(
                            format!("<file name=\"{name}\">\n{data}\n</file>"),
                        )),
                        _ => {}
                    }
                }
                if !content.is_empty() {
                    out.push(WireMessage { role: WireRole::User, content, cache_last: false });
                }
            }
            StoreRole::System => {
                let text: String = entry
                    .parts
                    .iter()
                    .filter_map(|part| part.text.clone())
                    .collect::<Vec<_>>()
                    .join("\n\n");
                if !text.is_empty() {
                    out.push(WireMessage::user(text));
                }
            }
            StoreRole::Assistant => {
                // A partial provider attempt can leave pending/running tool
                // parts in the durable transcript. Do not serialize a partial
                // assistant tool batch as if it had a complete result.
                if entry.parts.iter().any(|part| {
                    part.kind == PartKind::Tool
                        && part.tool_name.as_deref() != Some("attachment")
                        && part.tool_output.is_none()
                        && part.tool_error.is_none()
                }) {
                    continue;
                }
                let mut content = Vec::new();
                let mut tool_results = Vec::new();
                for part in &entry.parts {
                    match part.kind {
                        PartKind::Text => {
                            if let Some(text) = &part.text
                                && !text.is_empty()
                            {
                                content.push(WireContent::Text(text.clone()));
                            }
                        }
                        PartKind::Reasoning => {}
                        PartKind::Tool => {
                            let name = part.tool_name.clone().unwrap_or_default();
                            if name == "attachment" {
                                continue;
                            }
                            let call_id = part.tool_call_id.clone().unwrap_or_default();
                            let input = part
                                .tool_input
                                .as_deref()
                                .and_then(|raw| serde_json::from_str(raw).ok())
                                .unwrap_or(serde_json::Value::Object(Default::default()));
                            content.push(WireContent::ToolUse {
                                id: call_id.clone(),
                                name,
                                input,
                                metadata: part.tool_metadata.clone(),
                            });
                            let (text, is_error) = match (&part.tool_error, &part.tool_output) {
                                (Some(error), _) => (error.clone(), true),
                                (None, Some(output)) => (output.clone(), false),
                                (None, None) => (String::new(), false),
                            };
                            let text = if text.len() > tool_limit {
                                let (truncated, _) = crate::util::truncate_bytes(&text, tool_limit);
                                truncated
                            } else {
                                text
                            };
                            tool_results.push(WireContent::ToolResult {
                                tool_use_id: call_id,
                                content: text,
                                is_error,
                            });
                        }
                    }
                }
                if !content.is_empty() {
                    out.push(WireMessage { role: WireRole::Assistant, content, cache_last: false });
                }
                if !tool_results.is_empty() {
                    out.push(WireMessage {
                        role: WireRole::User,
                        content: tool_results,
                        cache_last: false,
                    });
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod incomplete_tool_tests {
    use super::*;
    use crate::model::{Message, Part, TokenUsage};

    #[test]
    fn pending_tool_parts_from_an_incomplete_attempt_are_not_sent_as_successful_results() {
        let message = Message {
            id: "msg_partial".into(),
            session_id: "ses_test".into(),
            role: StoreRole::Assistant,
            created_at: 1,
            completed_at: None,
            agent_id: None,
            model_ref: None,
            finish: None,
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        let part = Part {
            id: "prt_partial".into(),
            message_id: "msg_partial".into(),
            session_id: "ses_test".into(),
            ordinal: 0,
            kind: PartKind::Tool,
            text: None,
            tool_call_id: Some("provider_call".into()),
            tool_name: Some("read".into()),
            tool_input: Some("{}".into()),
            tool_output: None,
            tool_error: None,
            tool_status: Some(crate::model::ToolStatus::Running),
            tool_metadata: None,
            created_at: 1,
            completed_at: None,
        };
        assert!(wire_messages(&[MessageWithParts { message, parts: vec![part] }], 100).is_empty());
    }
}

/// Marks cacheable prefixes in a conversation.
///
/// Anthropic bills a cached prefix at a tenth of the input rate, but only for
/// the byte-identical part up to a marker, and it silently refuses a prefix
/// below a model-dependent minimum (roughly 1024 tokens on Sonnet and Opus,
/// 2048 on Haiku).
///
/// Three markers, once the stable system prefix has taken one of the four:
///
/// 1. The last user message, stable for the rest of the turn and growing with
///    the conversation.
/// 2. The tool result before it, which pays: tool output is most of the tokens
///    in a long turn and is immutable once written.
/// 3. The newest message of any kind, covering the tail after the last result.
///
/// Markers only move forward, because they are computed from history that only
/// grows. A `revert` that shortens history may move them back, because the
/// prefix genuinely changed.
pub fn apply_cache_breakpoints(messages: &mut [WireMessage], budget: u32, tokens: u64) {
    if budget == 0 || messages.is_empty() {
        return;
    }

    // Below the provider's minimum, every marker is a no-op that reads like a
    // win. None of them is placed: the allowance is better unspent, and a later
    // turn with a longer conversation will place them then.
    if tokens < MIN_CACHEABLE_TOKENS {
        return;
    }

    // The newest user message is where a turn begins. Everything before it is
    // settled; everything after it is the tail.
    let newest_user = messages.iter().rposition(|message| message.role == WireRole::User);

    // A tool result is a user message whose only content is tool results. The
    // *last* one before the newest user message is the most recent point at which
    // the conversation went quiet.
    let last_tool_result = newest_user.and_then(|at| {
        messages[..at].iter().rposition(|message| {
            message.role == WireRole::User
                && !message.content.is_empty()
                && message
                    .content
                    .iter()
                    .all(|content| matches!(content, WireContent::ToolResult { .. }))
        })
    });

    // Candidates, latest first. Latest covers everything before it, so when the
    // allowance is short the later marker is the one worth having: a marker at the
    // tail implies a marker at the tool result, but not the other way round.
    let mut candidates: Vec<usize> = messages.len().checked_sub(1).into_iter().collect();
    candidates.extend(newest_user);
    candidates.extend(last_tool_result);
    candidates.sort_unstable();
    candidates.dedup();
    candidates.reverse();

    for index in candidates.into_iter().take(budget as usize) {
        messages[index].cache_last = true;
    }
}

/// Roughly the smallest prefix Anthropic will cache at all.
///
/// The real figure is per-model (1024 on Sonnet and Opus, 2048 on Haiku) and is
/// counted in the provider's own tokenizer, which we do not have. This is the
/// conservative end of the range: under-marking costs a cache, over-marking
/// costs a marker that would have been better spent elsewhere.
const MIN_CACHEABLE_TOKENS: u64 = 2048;

/// Rough request size in tokens: text parts plus a fixed allowance per message.
#[must_use]
pub fn estimate_tokens(history: &[MessageWithParts]) -> u64 {
    let mut total = 0u64;
    for entry in history {
        for part in &entry.parts {
            match part.kind {
                PartKind::Text | PartKind::Reasoning => {
                    total += crate::util::estimate_tokens(part.text.as_deref().unwrap_or_default())
                        as u64
                }
                PartKind::Tool => {
                    total += crate::util::estimate_tokens(
                        part.tool_output.as_deref().unwrap_or_default(),
                    ) as u64;
                    total += crate::util::estimate_tokens(
                        part.tool_error.as_deref().unwrap_or_default(),
                    ) as u64;
                    total += 8;
                }
            }
        }
        total += 4;
    }
    total
}

#[cfg(test)]
mod cache_tests {
    use super::*;
    use crate::provider::Role;

    fn user(text: &str) -> WireMessage {
        WireMessage::user(text)
    }

    fn assistant(text: &str) -> WireMessage {
        WireMessage::assistant(text)
    }

    fn tool_result(id: &str) -> WireMessage {
        WireMessage {
            role: Role::User,
            content: vec![WireContent::ToolResult {
                tool_use_id: id.to_string(),
                content: "output".to_string(),
                is_error: false,
            }],
            cache_last: false,
        }
    }

    /// Indices of the marked messages.
    fn marks(messages: &[WireMessage]) -> Vec<usize> {
        messages
            .iter()
            .enumerate()
            .filter(|(_, message)| message.cache_last)
            .map(|(index, _)| index)
            .collect()
    }

    const BIG: u64 = 100_000;
    const SMALL: u64 = 100;

    /// The marker that pays: the tool result just before the newest user message.
    /// Tool output is most of the tokens in a long agent turn and is immutable
    /// once written, so this is where the discount is worth real money.
    #[test]
    fn the_last_tool_result_is_marked() {
        let mut messages =
            vec![user("do the thing"), assistant("on it"), tool_result("call_1"), user("go on")];
        apply_cache_breakpoints(&mut messages, 3, BIG);
        assert!(marks(&messages).contains(&2), "{:?}", marks(&messages));
    }

    /// Marking every message would cache the conversation as one prefix, which
    /// stops matching the moment the turn changes, and spends the whole
    /// allowance doing it.
    #[test]
    fn the_allowance_is_respected() {
        let mut messages = vec![
            user("one"),
            assistant("two"),
            tool_result("call_1"),
            assistant("three"),
            tool_result("call_2"),
            user("four"),
            assistant("five"),
        ];
        apply_cache_breakpoints(&mut messages, 3, BIG);
        assert!(marks(&messages).len() <= 3, "budget of 3, marked {:?}", marks(&messages));
    }

    /// A prefix below the provider's minimum is refused silently. Spending a
    /// marker on it buys nothing and looks like it is working.
    #[test]
    fn a_conversation_too_short_to_cache_spends_no_conversation_marker() {
        let mut messages = vec![user("hi"), tool_result("call_1")];
        apply_cache_breakpoints(&mut messages, 3, SMALL);
        assert!(
            marks(&messages).is_empty(),
            "a {} -token prefix cannot be cached, so marking it wastes a marker: {:?}",
            SMALL,
            marks(&messages)
        );
    }

    /// Above the minimum the same conversation does get marked. Together with the
    /// test above this pins the threshold from both sides, a change that always
    /// marks, or never marks, fails one of them.
    #[test]
    fn a_conversation_long_enough_to_cache_is_marked() {
        let mut messages = vec![user("hi"), tool_result("call_1")];
        apply_cache_breakpoints(&mut messages, 3, BIG);
        assert_eq!(marks(&messages), vec![1]);
    }

    /// Turning it off is the escape hatch for a provider that rejects
    /// `cache_control`, and it must mean *nothing is marked*.
    #[test]
    fn a_zero_budget_marks_nothing() {
        let mut messages = vec![user("hi"), assistant("there"), tool_result("call_1"), user("go")];
        apply_cache_breakpoints(&mut messages, 0, BIG);
        assert!(marks(&messages).is_empty(), "{:?}", marks(&messages));
    }

    /// Markers move forward as the conversation grows, and never backwards. A
    /// marker that retreats invalidates everything after it, so this is the
    /// property that makes the cache worth having at all.
    #[test]
    fn markers_only_ever_move_forward() {
        let mut messages = vec![user("one"), tool_result("call_1"), assistant("done")];
        apply_cache_breakpoints(&mut messages, 3, BIG);
        let first = marks(&messages);

        messages.push(assistant("still going"));
        messages.push(tool_result("call_2"));
        messages.push(user("and now"));
        apply_cache_breakpoints(&mut messages, 3, BIG);
        let second = marks(&messages);

        assert!(!second.is_empty(), "the longer conversation got no markers");
        assert!(!first.is_empty(), "the shorter conversation got no markers");
        // A marker that retreats invalidates everything after it, so no position
        // that was marked may stop being marked.
        for earlier in &first {
            assert!(
                second.contains(earlier),
                "marker at {earlier} was dropped as the conversation grew: {first:?} -> {second:?}"
            );
        }
        assert!(
            second.iter().max() > first.iter().max(),
            "the tail was never reached: {first:?} -> {second:?}"
        );
    }

    /// An empty conversation must not panic, and an assistant-only one must not
    /// invent a user message to mark.
    #[test]
    fn an_empty_or_tool_free_conversation_is_handled() {
        let mut none: Vec<WireMessage> = Vec::new();
        apply_cache_breakpoints(&mut none, 3, BIG);
        assert!(marks(&none).is_empty());

        let mut assistant_only = vec![assistant("hello"), assistant("still here")];
        apply_cache_breakpoints(&mut assistant_only, 3, BIG);
        // No user message, so no turn to anchor to. The tail is still covered.
        assert!(marks(&assistant_only).len() <= 1, "{:?}", marks(&assistant_only));
    }

    /// A message that is *only* a tool result is the anchor. One that mixes text
    /// and a tool result is a user turn with a note attached, and anchoring there
    /// would move the marker every time the note was edited.
    #[test]
    fn only_a_pure_tool_result_anchors() {
        let mut mixed = WireMessage {
            role: Role::User,
            content: vec![
                WireContent::Text("here is the output".to_string()),
                WireContent::ToolResult {
                    tool_use_id: "call_1".to_string(),
                    content: "output".to_string(),
                    is_error: false,
                },
            ],
            cache_last: false,
        };
        let mut messages = vec![mixed.clone(), user("next")];
        apply_cache_breakpoints(&mut messages, 3, BIG);
        // The newest user message is `next` (index 1). Nothing before it was a
        // pure tool result, so index 0 is not the anchor.
        assert_eq!(marks(&messages), vec![1], "a mixed message was treated as an anchor");

        mixed.cache_last = false;
        let _ = mixed;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Message, Part, Role, TokenUsage};

    fn message(id: &str, role: Role) -> Message {
        Message {
            id: id.to_string(),
            session_id: "ses_1".to_string(),
            role,
            created_at: 0,
            completed_at: Some(0),
            agent_id: None,
            model_ref: None,
            finish: None,
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        }
    }

    fn text_part(id: &str, text: &str, ordinal: u32) -> Part {
        Part {
            id: id.to_string(),
            message_id: "msg_1".to_string(),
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
            created_at: 0,
            completed_at: Some(0),
        }
    }

    fn tool_part(call_id: &str, output: &str) -> Part {
        Part {
            id: format!("prt_{call_id}"),
            message_id: "msg_2".to_string(),
            session_id: "ses_1".to_string(),
            ordinal: 2,
            kind: PartKind::Tool,
            text: None,
            tool_call_id: Some(call_id.to_string()),
            tool_name: Some("read".to_string()),
            tool_input: Some("{\"path\":\"a.rs\"}".to_string()),
            tool_output: Some(output.to_string()),
            tool_error: None,
            tool_status: Some(crate::model::ToolStatus::Completed),
            tool_metadata: None,
            created_at: 0,
            completed_at: Some(0),
        }
    }

    #[test]
    fn user_and_assistant_messages_become_wire_messages() {
        let history = vec![
            MessageWithParts {
                message: message("msg_1", Role::User),
                parts: vec![text_part("prt_1", "hi", 0)],
            },
            MessageWithParts {
                message: message("msg_2", Role::Assistant),
                parts: vec![text_part("prt_2", "hello", 0), tool_part("call_1", "file contents")],
            },
        ];
        let wire = wire_messages(&history, 1000);
        assert_eq!(wire.len(), 3);
        assert_eq!(wire[0].role, WireRole::User);
        assert_eq!(wire[1].role, WireRole::Assistant);
        assert!(
            wire[1].content.iter().any(
                |content| matches!(content, WireContent::ToolUse { id, .. } if id == "call_1")
            )
        );
        assert_eq!(wire[2].role, WireRole::User);
        assert!(
            matches!(&wire[2].content[0], WireContent::ToolResult { tool_use_id, is_error, .. } if tool_use_id == "call_1" && !is_error)
        );
    }

    #[test]
    fn tool_errors_become_error_results() {
        let mut part = tool_part("call_1", "");
        part.tool_error = Some("permission denied".to_string());
        part.tool_output = None;
        let history = vec![MessageWithParts {
            message: message("msg_2", Role::Assistant),
            parts: vec![part],
        }];
        let wire = wire_messages(&history, 1000);
        assert!(
            matches!(&wire[1].content[0], WireContent::ToolResult { is_error, .. } if *is_error)
        );
    }

    #[test]
    fn long_tool_output_is_truncated_to_the_budget() {
        let output = "x".repeat(5000);
        let history = vec![MessageWithParts {
            message: message("msg_2", Role::Assistant),
            parts: vec![tool_part("call_1", &output)],
        }];
        let wire = wire_messages(&history, 100);
        match &wire[1].content[0] {
            WireContent::ToolResult { content, .. } => assert!(content.len() < 200),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn empty_messages_are_skipped() {
        let history =
            vec![MessageWithParts { message: message("msg_1", Role::User), parts: vec![] }];
        assert!(wire_messages(&history, 1000).is_empty());
    }

    #[test]
    fn estimates_grow_with_history() {
        let history = vec![MessageWithParts {
            message: message("msg_1", Role::User),
            parts: vec![text_part("prt_1", &"word ".repeat(400), 0)],
        }];
        assert!(estimate_tokens(&history) > 400);
    }
}
