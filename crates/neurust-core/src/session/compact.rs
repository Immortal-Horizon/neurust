//! Context-window management. When a request approaches the model's limit the
//! history is summarized into a durable marker message and the step restarts.

use super::runner::Outcome;
use super::{SessionActor, history};
use crate::bus::kind;
use crate::error::Result;
use crate::model::{Message, Part, PartKind, Role as StoreRole, TokenUsage};
use crate::provider::{
    ChatRequest, FinishReason, Role, StreamEvent, SystemBlock, WireContent, WireMessage,
};
use serde_json::json;
use std::fmt::Write;
use std::sync::Arc;

pub const COMPACTION_THRESHOLD: f64 = 0.82;
const COMPACTION_KEEP_RATIO: f64 = 0.28;
const SUMMARY_MIN_OUTPUT: usize = 200;
/// Room left for the response, subtracted from the ceiling.
pub const COMPACTION_OUTPUT_ALLOWANCE: u64 = 16_384;

const SUMMARY_PROMPT: &str = r#"Summarize the conversation so far so it can replace the earlier messages.

Write a single summary that covers:
- Objective: what the user asked for.
- Decisions: choices that were made and why.
- Work state: what has been completed, what is in progress, what is blocked.
- Files: paths that matter, with what changed in each.
- Next move: the single most useful next action.

Be concrete and keep file paths verbatim. Use markdown headings. Do not ask questions."#;

/// True when a step's history is close enough to the context limit to compact.
#[must_use]
pub fn should_compact(history: &[crate::model::MessageWithParts], context_limit: u64) -> bool {
    should_compact_with(&crate::config::LimitsConfig::default(), history, context_limit)
}

/// As [`should_compact`], with the configured threshold.
///
/// `0.82` was tuned for one context size. On a 1M-token model it compacts far
/// too late, and on a 32k one it fires almost immediately, both with no way for
/// the user to change it, which is what `limits.compaction_threshold` is for.
#[must_use]
pub fn should_compact_with(
    limits: &crate::config::LimitsConfig,
    history: &[crate::model::MessageWithParts],
    context_limit: u64,
) -> bool {
    if history.len() < 6 {
        return false;
    }
    if history.last().map(|entry| entry.message.role).is_some_and(|role| role == StoreRole::System)
    {
        // The last message is already a summary; do not compact in a loop.
        return false;
    }
    let estimated = history::estimate_tokens(history);
    let resolved = limits.resolved();
    // `saturating_sub`, not `-`: the bundled catalog contains models whose
    // context is smaller than the output allowance alone, and the arithmetic
    // underflowed - a panic in debug, and in release a ceiling near 1.8e19, so
    // `should_compact` never fired and the history grew without bound.
    let ceiling = ((context_limit as f64 * resolved.compaction_threshold) as u64)
        .saturating_sub(resolved.compaction_output_allowance);
    estimated > ceiling
}

/// The slice of history a request should actually carry.
///
/// Everything before the most recent compaction marker is represented by that
/// marker's summary, so sending it again spends context on something the model
/// has already been told. The stored transcript is untouched, the user can
/// still scroll back through everything, but the *request* is bounded.
///
/// This is what makes compaction do its job. The summary must replace the
/// history it stands for, not be appended as another message: appending adds to
/// the request instead of shrinking it, so the next turn hits the same limit.
#[must_use]
pub fn window(history: &[crate::model::MessageWithParts]) -> &[crate::model::MessageWithParts] {
    let Some(start) = history.iter().rposition(is_marker) else {
        return history;
    };
    &history[start..]
}

/// True when this message is a compaction marker.
fn is_marker(entry: &crate::model::MessageWithParts) -> bool {
    entry.parts.iter().any(|part| {
        part.tool_metadata
            .as_ref()
            .and_then(|metadata| metadata.get("compaction"))
            .and_then(serde_json::Value::as_bool)
            == Some(true)
    })
}

impl SessionActor<'_> {
    /// Summarizes the older history into a system message and returns Continue.
    pub(super) async fn compact(&mut self) -> Result<Outcome> {
        // The transcript is about to be replaced by a summary, so the
        // instruction text the model was reasoning against leaves its context.
        // Freezing it now and opening a new epoch keeps "the rules in effect"
        // from meaning two different things across the boundary.
        let frozen = crate::instructions::render(&self.runtime.project_instructions());
        if !frozen.trim().is_empty()
            && let Err(err) = crate::instructions::advance_epoch(
                &self.session.id,
                self.runtime.storage.instructions().as_ref(),
                frozen,
            )
        {
            // A record that could not be written must not stop the
            // compaction: the summary is the work that matters, and the
            // epoch is bookkeeping about it.
            tracing::warn!("could not advance the instruction epoch: {err}");
        }

        let session_id = self.session.id.clone();
        self.runtime.bus.publish(
            kind::COMPACTION_STARTED,
            Some(&session_id),
            json!({"reason": "auto"}),
        );

        let page = self.runtime.config().limits.resolved().history_page_size;
        let history = self.runtime.storage.transcript().messages_with_parts(&session_id, page)?;
        if history.len() < 4 {
            return Ok(Outcome::Done);
        }

        let keep_tokens = {
            let context_limit = self
                .runtime
                .providers()
                .catalog()
                .context_limit(&self.model.provider, &self.model.model)
                .unwrap_or(128_000);
            (context_limit as f64 * COMPACTION_KEEP_RATIO) as u64
        };
        let split = split_point(&history, keep_tokens);
        if split == 0 {
            return Ok(Outcome::Done);
        }
        let (older, recent) = history.split_at(split);
        let transcript = render_for_summary(older);

        // `small_model`, when set, does the summarizing: a mechanical job with no
        // tools and a fixed instruction, not worth frontier-model prices. Unset
        // falls back to the session model. A malformed reference is reported and
        // ignored rather than quietly summarizing on the wrong model.
        let summary_model = match self.runtime.config().small_model.as_deref() {
            Some(reference) => match crate::catalog::ModelRef::parse(reference) {
                Some(parsed) => parsed.model,
                None => {
                    tracing::warn!(
                        "small_model: `{reference}` is not `provider/model`; \
                         summarizing with {}",
                        self.model.model
                    );
                    self.model.model.clone()
                }
            },
            None => self.model.model.clone(),
        };

        let request = ChatRequest {
            model: summary_model,
            system: vec![SystemBlock { text: SUMMARY_PROMPT.to_string(), cache: false }],
            // Nothing to cache: this is one request with a transcript in it, and a marker
            // on the last message would only save the cost of the same request.
            messages: vec![WireMessage {
                role: Role::User,
                content: vec![WireContent::Text(transcript)],
                cache_last: false,
            }],
            tools: Vec::new(),
            tool_choice: crate::provider::ToolChoice::None,
            max_tokens: 8_192,
            temperature: None,
            top_p: None,
            reasoning: None,
            stream: false,
            metadata: Default::default(),
            extra_body: Default::default(),
            session_id: Some(session_id.clone()),
        };

        let summary = summarize(self.runtime, &self.model, request).await?;
        // Backdated to just before the oldest retained message, so the marker
        // *replaces* the history it summarizes rather than being appended after
        // it. That makes the window a contiguous slice starting at the marker,
        // `window()` is a slice, not a rebuilt list, and puts the summary in
        // the transcript where the conversation it replaces used to be.
        let now = crate::time::now_ms_i64();
        let marker_at = recent
            .first()
            .map(|entry| entry.message.created_at.saturating_sub(1).min(now))
            .unwrap_or(now);
        let marker = Message {
            id: crate::id::message(),
            session_id: session_id.clone(),
            role: StoreRole::System,
            created_at: marker_at,
            completed_at: Some(marker_at),
            agent_id: Some(self.agent_id.clone()),
            model_ref: Some(self.model.model.clone()),
            finish: None,
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        let part = Part {
            id: crate::id::part(),
            message_id: marker.id.clone(),
            session_id: session_id.clone(),
            ordinal: 0,
            kind: PartKind::Text,
            text: Some(summary.clone()),
            tool_call_id: None,
            tool_name: None,
            tool_input: None,
            tool_output: None,
            tool_error: None,
            tool_status: None,
            tool_metadata: Some(json!({"compaction": true})),
            created_at: marker_at,
            completed_at: Some(marker_at),
        };
        // `recent` is retained in full: the marker stands in for `older`, not for
        // the tail. Discarding it here would replace nothing.
        self.runtime.bus.publish(
            kind::COMPACTION_ENDED,
            Some(&session_id),
            json!({
                "messageID": marker.id,
                "tokens": summary.len() / 4,
                "summary": summary,
            }),
        );
        // One event carries the marker and its summary part; the projector
        // writes both.
        self.runtime.bus.publish(
            kind::MESSAGE_UPDATED,
            Some(&session_id),
            json!({"info": marker, "parts": [part]}),
        );

        Ok(Outcome::Continue)
    }
}

/// Index of the first message kept after the summary.
fn split_point(history: &[crate::model::MessageWithParts], keep_tokens: u64) -> usize {
    let mut running = 0u64;
    let mut split = history.len();
    for (index, entry) in history.iter().enumerate().rev() {
        let cost = history::estimate_tokens(std::slice::from_ref(entry));
        if running + cost > keep_tokens {
            split = index + 1;
            break;
        }
        running += cost;
    }
    split.min(history.len().saturating_sub(1))
}

fn render_for_summary(entries: &[crate::model::MessageWithParts]) -> String {
    let mut out = String::new();
    for entry in entries {
        match entry.message.role {
            StoreRole::User => {
                for part in &entry.parts {
                    if let Some(text) = &part.text {
                        write!(out, "\nUser: {}\n", text.trim()).ok();
                    }
                }
            }
            StoreRole::Assistant => {
                for part in &entry.parts {
                    match part.kind {
                        PartKind::Text => {
                            if let Some(text) = &part.text {
                                write!(out, "\nAssistant: {}\n", text.trim()).ok();
                            }
                        }
                        PartKind::Tool => {
                            let name = part.tool_name.clone().unwrap_or_default();
                            let output = part
                                .tool_output
                                .clone()
                                .or_else(|| part.tool_error.clone())
                                .unwrap_or_default();
                            write!(
                                out,
                                "\nTool {}: {}\n",
                                name,
                                crate::util::collapse_middle(&output, 10, 10)
                            )
                            .ok();
                        }
                        PartKind::Reasoning => {}
                    }
                }
            }
            StoreRole::System => {
                for part in &entry.parts {
                    if let Some(text) = &part.text {
                        write!(out, "\nEarlier summary: {}\n", text.trim()).ok();
                    }
                }
            }
        }
    }
    out
}

async fn summarize(
    runtime: &crate::session::SessionRuntime,
    model: &crate::catalog::ModelRef,
    request: ChatRequest,
) -> Result<String> {
    let summary = collect_summary(runtime.providers().stream(model, &request).await?).await?;
    if summary.trim().is_empty() {
        return Err(crate::Error::msg("compaction produced an empty summary"));
    }
    // A second attempt usually recovers when the model answers with filler.
    if summary.trim().len() < SUMMARY_MIN_OUTPUT {
        let mut retry = request.clone();
        retry.messages.push(WireMessage::user(
            "The summary is too short. Expand it using the required headings.",
        ));
        let extra = collect_summary(runtime.providers().stream(model, &retry).await?).await?;
        if extra.trim().len() > summary.trim().len() {
            return Ok(extra.trim().to_string());
        }
    }
    Ok(summary.trim().to_string())
}

async fn collect_summary(mut stream: crate::provider::ProviderStream) -> Result<String> {
    let mut summary = String::new();
    let mut finish = None;
    while let Some(event) = futures_util::StreamExt::next(&mut stream).await {
        match event? {
            StreamEvent::TextDelta(text) => summary.push_str(&text),
            StreamEvent::StepFinish { finish: stepped_finish, .. } => finish = stepped_finish,
            StreamEvent::ToolCallStart { .. }
            | StreamEvent::ToolCallDelta { .. }
            | StreamEvent::ToolCallEnd { .. } => {
                return Err(crate::Error::msg("compaction provider requested a tool call"));
            }
            StreamEvent::StepStart | StreamEvent::ReasoningDelta(_) => {}
        }
    }
    match finish {
        Some(FinishReason::Stop) => Ok(summary),
        Some(FinishReason::Length) => Err(crate::Error::msg("compaction response was truncated")),
        Some(FinishReason::ContentFilter) => {
            Err(crate::Error::msg("compaction response was filtered"))
        }
        Some(FinishReason::Error) => Err(crate::Error::msg("compaction provider reported failure")),
        Some(FinishReason::ToolCalls) => {
            Err(crate::Error::msg("compaction provider requested a tool call"))
        }
        Some(FinishReason::Other) => {
            Err(crate::Error::msg("compaction provider returned an unsupported finish reason"))
        }
        None => Err(crate::Error::msg("compaction stream ended without a terminal finish reason")),
    }
}

/// Arc is re-exported for callers building requests.
pub type SharedRef<T> = Arc<T>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::TokenUsage;

    fn message(id: &str, role: StoreRole, created_at: i64) -> Message {
        Message {
            id: id.to_string(),
            session_id: "ses_1".to_string(),
            role,
            created_at,
            completed_at: Some(created_at),
            agent_id: None,
            model_ref: None,
            finish: None,
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        }
    }

    fn entry(
        id: &str,
        role: StoreRole,
        created_at: i64,
        text: &str,
    ) -> crate::model::MessageWithParts {
        crate::model::MessageWithParts {
            message: message(id, role, created_at),
            parts: vec![Part {
                id: format!("prt_{id}"),
                message_id: id.to_string(),
                session_id: "ses_1".to_string(),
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
                created_at,
                completed_at: Some(created_at),
            }],
        }
    }

    fn marker(id: &str, created_at: i64) -> crate::model::MessageWithParts {
        let mut entry = entry(id, StoreRole::System, created_at, "## Summary\n…");
        entry.parts[0].tool_metadata = Some(json!({"compaction": true}));
        entry
    }

    /// The point of the whole mechanism: a compacted request drops the history
    /// the summary already stands for, rather than appending the summary and
    /// hitting the same context limit on the next turn.
    #[test]
    fn the_window_starts_at_the_most_recent_marker() {
        let history = vec![
            entry("m1", StoreRole::User, 1, "old one"),
            entry("m2", StoreRole::Assistant, 2, "old two"),
            marker("mk", 3),
            entry("m4", StoreRole::User, 4, "kept one"),
            entry("m5", StoreRole::Assistant, 5, "kept two"),
        ];
        let windowed = window(&history);
        let ids: Vec<&str> = windowed.iter().map(|e| e.message.id.as_str()).collect();
        assert_eq!(ids, ["mk", "m4", "m5"], "the summarized history is still being sent");
    }

    /// A transcript that has never been compacted is passed through whole.
    #[test]
    fn the_window_is_the_whole_history_when_nothing_was_compacted() {
        let history = vec![
            entry("m1", StoreRole::User, 1, "one"),
            entry("m2", StoreRole::Assistant, 2, "two"),
        ];
        assert_eq!(window(&history).len(), 2);
        assert!(window(&[]).is_empty());
    }

    /// A second compaction supersedes the first: the older marker is itself
    /// summarized, so the window must start at the newer one.
    #[test]
    fn the_newest_marker_wins() {
        let history = vec![
            marker("mk1", 1),
            entry("m2", StoreRole::User, 2, "between"),
            marker("mk2", 3),
            entry("m4", StoreRole::User, 4, "after"),
        ];
        let ids: Vec<&str> = window(&history).iter().map(|e| e.message.id.as_str()).collect();
        assert_eq!(ids, ["mk2", "m4"]);
    }

    /// A plain system message is not a marker, instruction text must not be
    /// mistaken for a compaction boundary.
    #[test]
    fn an_ordinary_system_message_is_not_a_boundary() {
        let history = vec![
            entry("m1", StoreRole::User, 1, "one"),
            entry("s1", StoreRole::System, 2, "project instructions"),
            entry("m3", StoreRole::User, 3, "two"),
        ];
        assert_eq!(window(&history).len(), 3);
    }

    /// `limits.compaction_threshold` decides when, so a user on a large-context model
    /// is not held to a threshold tuned for a different size.
    #[test]
    fn the_configured_threshold_decides_when_to_compact() {
        let long = "x".repeat(4_000);
        let history: Vec<crate::model::MessageWithParts> =
            (0..20).map(|i| entry(&format!("m{i}"), StoreRole::User, i, &long)).collect();
        // Between the two thresholds, so the choice is what decides.
        // 20 x 4000 chars is ~25k tokens, so 0.2 of 128k (25.6k, less the
        // output allowance) is genuinely close. A threshold above the ceiling the
        // transcript actually reaches is what "not yet" means here.
        let tuned = crate::config::LimitsConfig { compaction_threshold: 0.9, ..Default::default() };
        assert!(
            !should_compact_with(&tuned, &history, 128_000),
            "0.9 of a 128k context should not be reached by this transcript"
        );
        // And the same threshold on a small context fires immediately, which is
        // what makes the two a real pair rather than one assertion twice.
        assert!(
            should_compact_with(&tuned, &history, 32_000),
            "0.9 of a 32k context is reached by this transcript"
        );
    }

    /// Compaction that never reclaims context is worse than none, so the request
    /// after a compaction must actually be smaller than the one before it.
    #[test]
    fn compacting_shrinks_what_the_next_step_sends() {
        let long = "x".repeat(4_000);
        let mut history: Vec<crate::model::MessageWithParts> =
            (0..20).map(|i| entry(&format!("m{i}"), StoreRole::User, i, &long)).collect();
        let before = history::estimate_tokens(&history);
        assert!(should_compact(&history, 8_000), "this history should be over the ceiling");

        // What compaction does: a summary marker replaces everything before the
        // retained tail, dated to sit where that history used to be.
        history.insert(12, marker("mk", 12));
        let after = history::estimate_tokens(window(&history));
        assert!(after < before, "compaction did not shrink the request: {before} -> {after}");
        // And it does not compact again immediately, so it cannot loop.
        assert!(!should_compact(window(&history), 128_000));
    }

    /// The bundled catalog contains models whose whole context is smaller than
    /// the output allowance. The subtraction must saturate, or it panics in debug
    /// and wraps to a ceiling near 1.8e19 in release, so nothing ever compacts.
    #[test]
    fn a_context_smaller_than_the_output_allowance_does_not_underflow() {
        for limit in [1u64, 77, 150, 1_000, 16_383, 16_384] {
            let history = vec![
                entry("m1", StoreRole::User, 1, "one"),
                entry("m2", StoreRole::Assistant, 2, "two"),
                entry("m3", StoreRole::User, 3, "three"),
                entry("m4", StoreRole::Assistant, 4, "four"),
                entry("m5", StoreRole::User, 5, "five"),
                entry("m6", StoreRole::Assistant, 6, "six"),
            ];
            // The assertion is that this returns at all: in debug it panicked.
            let _ = should_compact(&history, limit);
        }
    }

    #[test]
    fn split_point_keeps_a_tail_and_leaves_something_to_summarize() {
        let history: Vec<crate::model::MessageWithParts> = (0..10)
            .map(|i| entry(&format!("m{i}"), StoreRole::User, i, &"y".repeat(200)))
            .collect();
        let split = split_point(&history, 400);
        assert!(split > 0, "there must be something to summarize");
        assert!(split < history.len(), "the retained tail must not be empty");
    }
}
