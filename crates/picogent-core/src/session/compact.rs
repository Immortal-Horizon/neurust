//! Context-window management. When a request approaches the model's limit the
//! history is summarized into a durable marker message and the step restarts.

use super::runner::Outcome;
use super::{SessionActor, history};
use crate::bus::kind;
use crate::error::Result;
use crate::provider::{
    ChatRequest, FinishReason, Role, StreamEvent, SystemBlock, Usage, WireContent, WireMessage,
};
use picogent_store::{Message, Part, PartKind, Role as StoreRole, TokenUsage};
use serde_json::json;
use std::sync::Arc;

pub const COMPACTION_THRESHOLD: f64 = 0.82;
const COMPACTION_KEEP_RATIO: f64 = 0.28;
const SUMMARY_MIN_OUTPUT: usize = 200;

const SUMMARY_PROMPT: &str = r#"Summarize the conversation so far so it can replace the earlier messages.

Write a single summary that covers:
- Objective: what the user asked for.
- Decisions: choices that were made and why.
- Work state: what has been completed, what is in progress, what is blocked.
- Files: paths that matter, with what changed in each.
- Next move: the single most useful next action.

Be concrete and keep file paths verbatim. Use markdown headings. Do not ask questions."#;

/// True when a step's history is close enough to the context limit to compact.
pub fn should_compact(history: &[picogent_store::MessageWithParts], context_limit: u64) -> bool {
    if history.len() < 6 {
        return false;
    }
    if history.last().map(|entry| entry.message.role).is_some_and(|role| role == StoreRole::System)
    {
        // The last message is already a summary; do not compact in a loop.
        return false;
    }
    let estimated = history::estimate_tokens(history);
    let output_allowance = 16_384u64;
    let ceiling = (context_limit as f64 * COMPACTION_THRESHOLD) as u64 - output_allowance;
    estimated > ceiling
}

impl SessionActor<'_> {
    /// Summarizes the older history into a system message and returns Continue.
    pub(super) async fn compact(&mut self) -> Result<Outcome> {
        // The transcript is about to be replaced by a summary, so the
        // instruction text the model was reasoning against leaves its context.
        // Freezing it now and opening a new epoch keeps "the rules in effect"
        // from meaning two different things across the boundary.
        let frozen = crate::instructions::render(&crate::instructions::discover(&self.runtime.cwd));
        if !frozen.trim().is_empty() {
            if let Err(err) =
                crate::instructions::advance_epoch(&self.session.id, &self.runtime.store, frozen)
            {
                // A record that could not be written must not stop the
                // compaction: the summary is the work that matters, and the
                // epoch is bookkeeping about it.
                tracing::warn!("could not advance the instruction epoch: {err}");
            }
        }

        // Phase 2 full: native plugin compaction hook applied with SessionCompaction editor analog.
        // Native strategies modify the active window before core rebuilds history.
        for strategy in self.runtime.plugins.native_strategies(&self.session.id) {
            strategy.apply(&self.session.id)?;
        }
        let session_id = self.session.id.clone();
        self.runtime.bus.publish(
            kind::COMPACTION_STARTED,
            Some(&session_id),
            json!({"reason": "auto"}),
        );

        let history = self.runtime.store.messages_with_parts(&session_id, 400)?;
        if history.len() < 4 {
            return Ok(Outcome::Done);
        }

        let keep_tokens = {
            let context_limit = self
                .runtime
                .providers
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

        let request = ChatRequest {
            model: self.model.model.clone(),
            system: vec![SystemBlock { text: SUMMARY_PROMPT.to_string(), cache: false }],
            messages: vec![WireMessage {
                role: Role::User,
                content: vec![WireContent::Text(transcript)],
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
        let now = picogent_store::store::now_ms();
        let marker = Message {
            id: crate::id::message(),
            session_id: session_id.clone(),
            role: StoreRole::System,
            created_at: now,
            completed_at: Some(now),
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
            created_at: now,
            completed_at: Some(now),
        };
        let _ = recent;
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
fn split_point(history: &[picogent_store::MessageWithParts], keep_tokens: u64) -> usize {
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

fn render_for_summary(entries: &[picogent_store::MessageWithParts]) -> String {
    let mut out = String::new();
    for entry in entries {
        match entry.message.role {
            StoreRole::User => {
                for part in &entry.parts {
                    if let Some(text) = &part.text {
                        out.push_str(&format!("\nUser: {}\n", text.trim()));
                    }
                }
            }
            StoreRole::Assistant => {
                for part in &entry.parts {
                    match part.kind {
                        PartKind::Text => {
                            if let Some(text) = &part.text {
                                out.push_str(&format!("\nAssistant: {}\n", text.trim()));
                            }
                        }
                        PartKind::Tool => {
                            let name = part.tool_name.clone().unwrap_or_default();
                            let output = part
                                .tool_output
                                .clone()
                                .or_else(|| part.tool_error.clone())
                                .unwrap_or_default();
                            out.push_str(&format!(
                                "\nTool {}: {}\n",
                                name,
                                crate::util::collapse_middle(&output, 10, 10)
                            ));
                        }
                        PartKind::Reasoning => {}
                    }
                }
            }
            StoreRole::System => {
                for part in &entry.parts {
                    if let Some(text) = &part.text {
                        out.push_str(&format!("\nEarlier summary: {}\n", text.trim()));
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
    let mut stream = runtime.providers.stream(model, &request).await?;
    let mut summary = String::new();
    let mut usage = Usage::default();
    let mut finish = None;
    while let Some(event) = futures_util::StreamExt::next(&mut stream).await {
        match event? {
            StreamEvent::TextDelta(text) => summary.push_str(&text),
            StreamEvent::ReasoningDelta(_) => {}
            StreamEvent::StepFinish { usage: stepped, finish: stepped_finish } => {
                if let Some(stepped) = stepped {
                    usage = stepped;
                }
                finish = stepped_finish;
            }
            _ => {}
        }
    }
    if summary.trim().is_empty() {
        return Err(crate::Error::msg("compaction produced an empty summary"));
    }
    // A second attempt usually recovers when the model answers with filler.
    if summary.trim().len() < SUMMARY_MIN_OUTPUT && finish == Some(FinishReason::Stop) {
        let mut retry = request.clone();
        retry.messages.push(WireMessage::user(
            "The summary is too short. Expand it using the required headings.",
        ));
        let mut stream = runtime.providers.stream(model, &retry).await?;
        let mut extra = String::new();
        while let Some(event) = futures_util::StreamExt::next(&mut stream).await {
            if let StreamEvent::TextDelta(text) = event? {
                extra.push_str(&text);
            }
        }
        if extra.trim().len() > summary.trim().len() {
            summary = extra;
        }
    }
    let _ = usage;
    Ok(summary.trim().to_string())
}

/// Arc is re-exported for callers building requests.
pub type SharedRef<T> = Arc<T>;
