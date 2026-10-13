//! Projection: turning durable events back into the read model.
//!
//! This is the inverse of the event log. The runner publishes facts; the
//! projector writes `message` and `part` rows from them. Both happen in one
//! transaction, so the read model can never disagree with the log.
//!
//! The payloads are already the rows we need — `message.updated` carries a
//! serialized `Message` under `info`, `message.part.updated` carries a
//! serialized `Part` — so projection is mechanical and needs no schema of its
//! own. Keeping it here rather than in `picogent-core` is deliberate: it has to
//! run inside the store's transaction, and it writes only tables the store owns.

use crate::model::{Message, Part, PartKind, TokenUsage};
use crate::store::now_ms;
use rusqlite::{params, Connection, OptionalExtension};

/// Applies one event to the read model.
///
/// `aggregate_id` is the session the event belongs to. Several projections need
/// it — a message carries its own `session_id`, but an execution claim does
/// not — and threading it through beats re-deriving it from a payload.
///
/// Unknown kinds are ignored on purpose: an event the projector does not
/// understand yet must not roll back a transaction, and the log stays
/// authoritative regardless.
pub fn project(
    connection: &Connection,
    aggregate_id: &str,
    kind: &str,
    payload: &str,
) -> rusqlite::Result<()> {
    let value: serde_json::Value = match serde_json::from_str(payload) {
        Ok(value) => value,
        // A malformed payload means the producer is broken; refusing to
        // project it is better than writing a half-row.
        Err(err) => {
            return Err(rusqlite::Error::ToSqlConversionFailure(Box::new(err)))
        }
    };

    match kind {
        "message.updated" => {
            if let Some(info) = value.get("info") {
                let message: Message = serde_json::from_value(info.clone()).map_err(json_err)?;
                upsert_message(connection, &message)?;
            }
            // Compaction publishes the marker message and its summary part
            // together.
            if let Some(parts) = value.get("parts").and_then(|parts| parts.as_array()) {
                for part in parts {
                    let part: Part = serde_json::from_value(part.clone()).map_err(json_err)?;
                    upsert_part(connection, &part)?;
                    title_from_first_prompt(connection, aggregate_id, &part)?;
                }
            }
            Ok(())
        }
        "message.part.updated" => {
            let part: Part = serde_json::from_value(value).map_err(json_err)?;
            upsert_part(connection, &part)?;
            title_from_first_prompt(connection, aggregate_id, &part)
        }
        "session.updated" => project_session_updated(connection, &value),
        "session.reverted" => project_reverted(connection, aggregate_id, &value),
        "session.revert.undone" => project_revert_undone(connection, aggregate_id, &value),
        "session.step.ended" => project_step_ended(connection, &value),
        "session.step.failed" => project_step_failed(connection, &value),
        "session.execution.started" => project_execution_started(connection, aggregate_id),
        "session.execution.succeeded" | "session.execution.failed" => {
            release_execution_claim(connection, aggregate_id)
        }
        // An interrupted execution is normally finished, so its claim is
        // released — except when the process was shut down mid-turn, where the
        // claim is the only evidence that something was in flight.
        "session.execution.interrupted" => {
            let shutdown = value.get("cause").and_then(|cause| cause.as_str()) == Some("shutdown");
            if shutdown {
                Ok(())
            } else {
                release_execution_claim(connection, aggregate_id)
            }
        }
        // Recovery has accounted for the interrupted execution; the claim has
        // done its job and would otherwise wedge the session forever.
        "session.execution.recovered" => release_execution_claim(connection, aggregate_id),
        _ => Ok(()),
    }
}

/// Renames and re-attributes a session: title, agent, model, archived state.
///
/// Only the session's *attributes* are touched. Never the usage counters —
/// those are owned by `session.step.ended`, and a rename that carried them
/// would overwrite the running totals with whatever the caller happened to be
/// holding.
///
/// Both key spellings are accepted because the payloads come from two places:
/// the runner publishes `{"agent": …}` / `{"model": …}` for a switch, and a
/// rename publishes the field the user typed.
fn project_session_updated(
    connection: &Connection,
    value: &serde_json::Value,
) -> rusqlite::Result<()> {
    let Some(id) = value
        .get("id")
        .or_else(|| value.get("sessionID"))
        .and_then(serde_json::Value::as_str)
    else {
        return Ok(());
    };
    let title = value.get("title").and_then(serde_json::Value::as_str);
    let agent = value
        .get("agent")
        .or_else(|| value.get("agent_id"))
        .and_then(serde_json::Value::as_str);
    let model = value
        .get("model")
        .or_else(|| value.get("model_ref"))
        .and_then(serde_json::Value::as_str);
    // `null` for archived means "not archived"; absent means "leave it alone".
    // Collapsing the two would make every rename un-archive a session.
    let archived = match value.get("archived_at") {
        Some(serde_json::Value::Null) => Some(None),
        Some(serde_json::Value::Number(number)) => Some(number.as_i64()),
        Some(serde_json::Value::Bool(flag)) => Some(if *flag { Some(now_ms()) } else { None }),
        _ => None,
    };

    if title.is_none() && agent.is_none() && model.is_none() && archived.is_none() {
        return Ok(());
    }
    connection.execute(
        "UPDATE session SET
             title = coalesce(?2, title),
             agent_id = coalesce(?3, agent_id),
             model_ref = coalesce(?4, model_ref),
             archived_at = coalesce(?5, archived_at),
             updated_at = ?6
         WHERE id = ?1",
        params![id, title, agent, model, archived, now_ms()],
    )?;
    Ok(())
}

/// Truncates a session's transcript from a message onward.
///
/// The boundary is the first message to **delete**, not the last to keep. "Revert
/// to this message" means this message goes too — you pointed at it because you
/// wanted it gone, and a row that survives the action you took it in is a row you
/// cannot trust.
///
/// Ordering uses `(created_at, id)` — the same total order the transcript is read
/// in — because messages created in the same millisecond are otherwise ordered
/// arbitrarily, and a revert that sometimes removes one message too few is worse
/// than one that never runs.
///
/// The session's usage counters are recomputed rather than decremented. The
/// removed messages carried cost, and a session that reports money it did not
/// spend is a number nobody can trust; recomputing from what survives makes the
/// transcript and its bill agree by construction.
fn project_reverted(
    connection: &Connection,
    aggregate_id: &str,
    value: &serde_json::Value,
) -> rusqlite::Result<()> {
    let boundary = value.get("at").and_then(serde_json::Value::as_str);
    let (created_at, id) = match boundary {
        // No boundary: empty the session.
        None => return clear_transcript(connection, aggregate_id),
        Some(at) => {
            let found = connection
                .query_row(
                    "SELECT created_at FROM message WHERE session_id = ?1 AND id = ?2",
                    params![aggregate_id, at],
                    |row| row.get::<_, i64>(0),
                )
                .optional()?;
            match found {
                Some(created_at) => (created_at, at.to_string()),
                // The named message is not there. Deleting nothing is the only
                // reading that does not discard a conversation over a typo; the
                // caller validates the boundary before it gets here.
                None => return Ok(()),
            }
        }
    };

    // Parts first: the cascade would do it, but `clear_projection` is explicit
    // too, and correctness here should not depend on a pragma.
    connection.execute(
        "DELETE FROM part WHERE session_id = ?1 AND message_id IN (
             SELECT id FROM message WHERE session_id = ?1
               AND (created_at > ?2 OR (created_at = ?2 AND id >= ?3))
         )",
        params![aggregate_id, created_at, id],
    )?;
    connection.execute(
        "DELETE FROM message WHERE session_id = ?1
           AND (created_at > ?2 OR (created_at = ?2 AND id >= ?3))",
        params![aggregate_id, created_at, id],
    )?;
    recompute_session_usage(connection, aggregate_id)?;
    Ok(())
}

/// Puts a truncated transcript back.
///
/// Nothing was destroyed — the durable log still holds every message, because
/// `session.reverted` only moved the read model. So undoing it is not "restore
/// from a backup"; it is *rebuild the projection from the log, stopping just
/// before the revert*. That is why the payload carries the revert's sequence
/// number rather than a list of message ids: the prefix is already recorded, and
/// a second copy of it is a second thing that can disagree.
///
/// The usage counters are zeroed first. `session.step.ended` adds to the session
/// rather than assigning, so replaying over a total that was never reduced would
/// double-count everything that comes back.
fn project_revert_undone(
    connection: &Connection,
    aggregate_id: &str,
    value: &serde_json::Value,
) -> rusqlite::Result<()> {
    // The sequence number of the revert being undone. Zero would mean "replay
    // nothing", and is refused rather than silently emptying the session.
    let undoing = value
        .get("undoing")
        .and_then(serde_json::Value::as_i64)
        .unwrap_or_default();
    if undoing <= 0 {
        return Ok(());
    }
    crate::project::clear_projection(connection, aggregate_id)?;
    zero_session_usage(connection, aggregate_id)?;

    // Replaying the prefix can reach an earlier `session.revert.undone`, which
    // replays a strictly shorter prefix. Terminates; bounded by how many reverts
    // have been undone, which is a handful.
    let mut statement = connection.prepare(
        "SELECT type, payload FROM event WHERE aggregate_id = ?1 AND seq < ?2 ORDER BY seq ASC",
    )?;
    let rows = statement.query_map(params![aggregate_id, undoing], |row| {
        Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
    })?;
    let mut applied = 0usize;
    for row in rows {
        let (kind, payload) = row?;
        project(connection, aggregate_id, &kind, &payload)?;
        applied += 1;
    }
    tracing::trace!("undid a revert for {aggregate_id}: {applied} event(s) replayed");
    Ok(())
}

/// Empties a session's transcript without touching its usage.
///
/// Only valid when there is nothing left to bill for; callers that remove part
/// of a session recompute the totals from what survives.
fn clear_transcript(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    crate::project::clear_projection(connection, session_id)?;
    zero_session_usage(connection, session_id)
}

fn zero_session_usage(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    connection.execute(
        "UPDATE session SET tokens_input = 0, tokens_output = 0, tokens_reasoning = 0,
             tokens_cache_read = 0, cost = 0
         WHERE id = ?1",
        [session_id],
    )?;
    Ok(())
}

/// Replaces a session's rolled-up usage with the sum of its surviving
/// assistant messages.
///
/// The two aggregates are written together by `session.step.ended`, so this is
/// normally a no-op — it exists because a revert is the one operation that
/// removes the inputs to one of them and not the other.
fn recompute_session_usage(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    connection.execute(
        "UPDATE session SET
             tokens_input = coalesce((SELECT sum(tokens_input)  FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
             tokens_output = coalesce((SELECT sum(tokens_output) FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
             tokens_reasoning = coalesce((SELECT sum(tokens_reasoning) FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
             tokens_cache_read = coalesce((SELECT sum(tokens_cache_read) FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
             cost = coalesce((SELECT sum(cost) FROM message WHERE session_id = ?1 AND role = 'assistant'), 0.0),
             updated_at = ?2
         WHERE id = ?1",
        params![session_id, now_ms()],
    )?;
    Ok(())
}

/// Names an untitled session after the first thing the user said.
///
/// A projection, not a one-shot write, so replay produces the same title and a
/// session whose title was cleared gets it back. Two guards make it safe to
/// derive rather than to assign: it only considers the first user text, and it
/// only fires while the title is `NULL` — so a title the user chose is never
/// overwritten by the third message.
fn title_from_first_prompt(
    connection: &Connection,
    session_id: &str,
    part: &Part,
) -> rusqlite::Result<()> {
    if part.kind != PartKind::Text {
        return Ok(());
    }
    let Some(text) = part.text.as_deref() else { return Ok(()) };
    let Some(title) = derive_title(text) else { return Ok(()) };

    let untitled: i64 = connection.query_row(
        "SELECT 1 FROM session WHERE id = ?1 AND title IS NULL",
        [session_id],
        |row| row.get(0),
    ).optional()?.map(|_: i64| 1).unwrap_or(0);
    if untitled == 0 {
        return Ok(());
    }
    let is_user: i64 = connection
        .query_row(
            "SELECT 1 FROM message WHERE id = ?1 AND session_id = ?2 AND role = 'user'",
            params![part.message_id, session_id],
            |row| row.get(0),
        )
        .optional()?
        .map(|_: i64| 1)
        .unwrap_or(0);
    if is_user == 0 {
        return Ok(());
    }

    connection.execute(
        "UPDATE session SET title = ?2, updated_at = ?3 WHERE id = ?1 AND title IS NULL",
        params![session_id, title, now_ms()],
    )?;
    Ok(())
}

/// Longest title kept, in characters. Long enough to identify a request,
/// short enough to fit a session list column.
const MAX_TITLE: usize = 60;

/// A one-line title from a prompt.
///
/// Returns `None` for text with nothing to say — whitespace only, or only
/// punctuation. A session called "(untitled)" that stays "(untitled)" is
/// better than one called "```".
pub fn derive_title(text: &str) -> Option<String> {
    let line = text
        .lines()
        .map(str::trim)
        // A pasted snippet starts with its fence, and "```rust" is not a title.
        // Skipping the fence rather than stripping it also skips the language
        // tag, which names the syntax rather than the work.
        .find(|line| !line.is_empty() && !line.starts_with("```"))?;
    // Strip the markdown decoration that prefixes a quoted line, so the title is
    // the request rather than its fencing.
    let cleaned = line.trim_start_matches(['#', '>', '-', '*', '`', ' ']);
    let mut title = String::new();
    for word in cleaned.split_whitespace() {
        if !title.is_empty() && title.chars().count() + 1 + word.chars().count() > MAX_TITLE {
            break;
        }
        if !title.is_empty() {
            title.push(' ');
        }
        title.push_str(word);
    }
    let title = title.trim_end_matches(['.', ',', ';', ':']).to_string();
    if title.is_empty() {
        None
    } else {
        Some(title)
    }
}

/// Claims the session for this execution.
fn project_execution_started(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    connection.execute(
        "INSERT INTO execution_claim (session_id, claimed_at, attempt) VALUES (?1, ?2, 1)
         ON CONFLICT(session_id) DO UPDATE SET claimed_at = ?2, attempt = attempt + 1",
        params![session_id, now_ms()],
    )?;
    Ok(())
}

fn release_execution_claim(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    connection.execute("DELETE FROM execution_claim WHERE session_id = ?1", [session_id])?;
    Ok(())
}

fn json_err(err: serde_json::Error) -> rusqlite::Error {
    rusqlite::Error::ToSqlConversionFailure(Box::new(err))
}

/// Records the terminal state of an assistant message and rolls the step's
/// usage into its session.
///
/// The payload must carry `sessionID`: usage is rolled up per session and the
/// session is not derivable from the message id.
fn project_step_ended(connection: &Connection, value: &serde_json::Value) -> rusqlite::Result<()> {
    let Some(message_id) = value.get("assistantMessageID").and_then(|v| v.as_str()) else {
        return Ok(());
    };
    let finish = value.get("finish").and_then(|v| v.as_str()).unwrap_or("stop");
    let cost = value.get("cost").and_then(|v| v.as_f64()).unwrap_or(0.0);
    let usage = read_usage(value.get("tokens"));

    connection.execute(
        "UPDATE message SET completed_at = ?2, finish = ?3, cost = ?4,
             tokens_input = ?5, tokens_output = ?6, tokens_reasoning = ?7, tokens_cache_read = ?8
         WHERE id = ?1",
        params![
            message_id,
            now_ms(),
            finish,
            cost,
            usage.input,
            usage.output,
            usage.reasoning,
            usage.cache_read,
        ],
    )?;

    let Some(session_id) = value.get("sessionID").and_then(|v| v.as_str()) else {
        // Without the session the message is still updated; only the roll-up
        // is skipped. Guessing here would corrupt another session's counters.
        return Ok(());
    };
    connection.execute(
        "UPDATE session SET updated_at = ?2, cost = cost + ?3,
             tokens_input = tokens_input + ?4, tokens_output = tokens_output + ?5,
             tokens_reasoning = tokens_reasoning + ?6, tokens_cache_read = tokens_cache_read + ?7
         WHERE id = ?1",
        params![
            session_id,
            now_ms(),
            cost,
            usage.input,
            usage.output,
            usage.reasoning,
            usage.cache_read,
        ],
    )?;
    Ok(())
}

fn project_step_failed(connection: &Connection, value: &serde_json::Value) -> rusqlite::Result<()> {
    let Some(message_id) = value.get("assistantMessageID").and_then(|v| v.as_str()) else {
        return Ok(());
    };
    let error = value.get("error").and_then(|v| v.as_str()).unwrap_or("step failed");
    connection.execute(
        "UPDATE message SET completed_at = ?2, error = ?3 WHERE id = ?1",
        params![message_id, now_ms(), error],
    )?;
    Ok(())
}

fn read_usage(value: Option<&serde_json::Value>) -> TokenUsage {
    let Some(value) = value else { return TokenUsage::default() };
    TokenUsage {
        input: value.get("input").and_then(|v| v.as_u64()).unwrap_or(0),
        output: value.get("output").and_then(|v| v.as_u64()).unwrap_or(0),
        reasoning: value.get("reasoning").and_then(|v| v.as_u64()).unwrap_or(0),
        cache_read: value.get("cacheRead").and_then(|v| v.as_u64()).unwrap_or(0),
        cache_write: value.get("cacheWrite").and_then(|v| v.as_u64()).unwrap_or(0),
    }
}

/// Inserts a message, or updates it if it already exists.
pub fn upsert_message(connection: &Connection, message: &Message) -> rusqlite::Result<()> {
    connection.execute(
        "INSERT INTO message (id, session_id, role, created_at, completed_at, agent_id, model_ref, finish, error, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, cost)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)
         ON CONFLICT(id) DO UPDATE SET
             completed_at = excluded.completed_at, agent_id = excluded.agent_id,
             model_ref = excluded.model_ref, finish = excluded.finish, error = excluded.error,
             tokens_input = excluded.tokens_input, tokens_output = excluded.tokens_output,
             tokens_reasoning = excluded.tokens_reasoning,
             tokens_cache_read = excluded.tokens_cache_read, cost = excluded.cost",
        params![
            message.id,
            message.session_id,
            role_text(message.role),
            message.created_at,
            message.completed_at,
            message.agent_id,
            message.model_ref,
            message.finish,
            message.error,
            message.tokens.input,
            message.tokens.output,
            message.tokens.reasoning,
            message.tokens.cache_read,
            message.cost,
        ],
    )?;
    Ok(())
}

/// Inserts a part, or updates it if it already exists.
///
/// `tool_input` must be in the conflict clause: a part is first projected as
/// `pending`, before its arguments have finished streaming, and every later
/// write would otherwise be discarded.
pub fn upsert_part(connection: &Connection, part: &Part) -> rusqlite::Result<()> {
    let metadata = part
        .tool_metadata
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .map_err(|err| rusqlite::Error::ToSqlConversionFailure(Box::new(err)))?;
    connection.execute(
        "INSERT INTO part (id, message_id, session_id, ordinal, type, text, tool_call_id, tool_name, tool_input, tool_output, tool_error, tool_status, tool_metadata, created_at, completed_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
         ON CONFLICT(id) DO UPDATE SET
             text = excluded.text, tool_input = excluded.tool_input,
             tool_output = excluded.tool_output, tool_error = excluded.tool_error,
             tool_status = excluded.tool_status, tool_metadata = excluded.tool_metadata,
             completed_at = excluded.completed_at",
        params![
            part.id,
            part.message_id,
            part.session_id,
            part.ordinal,
            kind_text(part.kind),
            part.text,
            part.tool_call_id,
            part.tool_name,
            part.tool_input,
            part.tool_output,
            part.tool_error,
            status_text(part.tool_status),
            metadata,
            part.created_at,
            part.completed_at,
        ],
    )?;
    Ok(())
}

fn role_text(role: crate::model::Role) -> &'static str {
    use crate::model::Role::*;
    match role {
        User => "user",
        Assistant => "assistant",
        System => "system",
    }
}

fn kind_text(kind: crate::model::PartKind) -> &'static str {
    use crate::model::PartKind::*;
    match kind {
        Text => "text",
        Reasoning => "reasoning",
        Tool => "tool",
    }
}

fn status_text(status: Option<crate::model::ToolStatus>) -> Option<&'static str> {
    use crate::model::ToolStatus;
    match status {
        Some(ToolStatus::Pending) => Some("pending"),
        Some(ToolStatus::Running) => Some("running"),
        Some(ToolStatus::Completed) => Some("completed"),
        Some(ToolStatus::Error) => Some("error"),
        None => None,
    }
}

/// Removes every projected row for a session. Used to prove the log alone can
/// rebuild the transcript.
pub fn clear_projection(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    connection.execute("DELETE FROM part WHERE session_id = ?1", [session_id])?;
    connection.execute("DELETE FROM message WHERE session_id = ?1", [session_id])?;
    Ok(())
}

/// Reads one session's messages back, for verification.
pub fn message_count(connection: &Connection, session_id: &str) -> rusqlite::Result<i64> {
    connection.query_row(
        "SELECT count(*) FROM message WHERE session_id = ?1",
        [session_id],
        |row| row.get(0),
    )
    .optional()
    .map(|count| count.unwrap_or(0))
}