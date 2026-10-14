//! Turns stored messages into provider wire messages.

use crate::provider::{Role as WireRole, WireContent, WireMessage};
use picogent_store::{MessageWithParts, PartKind, Role as StoreRole};

// The budget for one tool result is not decided here. A `_TOOL_RESULT_LIMIT`
// sat in this file with the same value as `runner.rs::TOOL_HISTORY_LIMIT` and
// was never read — every caller passes the limit in, because the runner's
// budget also bounds tool output on the way back. Two names for one number in
// two files, one of them dead, is how they drift apart without anyone noticing.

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
                if !content.is_empty() {
                    out.push(WireMessage { role: WireRole::User, content });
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
                            content.push(WireContent::ToolUse { id: call_id.clone(), name, input });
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
                    out.push(WireMessage { role: WireRole::Assistant, content });
                }
                if !tool_results.is_empty() {
                    out.push(WireMessage { role: WireRole::User, content: tool_results });
                }
            }
        }
    }
    out
}

/// Rough request size in tokens: text parts plus a fixed allowance per message.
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
mod tests {
    use super::*;
    use picogent_store::{Message, Part, Role, TokenUsage};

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
            tool_status: Some(picogent_store::ToolStatus::Completed),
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
