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

use crate::model::{Message, Part, TokenUsage};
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
                }
            }
            Ok(())
        }
        "message.part.updated" => {
            let part: Part = serde_json::from_value(value).map_err(json_err)?;
            upsert_part(connection, &part)
        }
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

/// Claims the session for this execution.
///
/// The claim and the `execution.started` event share a transaction, so a crash
/// can never leave an event with no claim or a claim with no event. `attempt`
/// counts how many executions the session has entered, which is what bounds
/// recovery: a session that dies repeatedly eventually gets given up on.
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