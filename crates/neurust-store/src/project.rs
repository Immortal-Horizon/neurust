//! Projection: turning durable events back into the read model.
//!
//! This is the inverse of the event log. The runner publishes facts; the
//! projector writes `message` and `part` rows from them, in the same
//! transaction, so the read model can never disagree with the log.
//!
//! ## The split
//!
//! What a `message.updated` carries is a rule about what happened, so it belongs
//! to the engine. The engine renders each fact as a typed [`Projection`] in
//! [`neurust_core::log::project`]; this module writes that projection down and cannot
//! invent a meaning the engine did not send.

use crate::model::{Message, Part, PartKind};
use crate::store::now_ms;
use neurust_core::log::Projection;
use rusqlite::{Connection, OptionalExtension, params};

/// Writes one projection down.
///
/// The store's half of the projection: the engine has said what changed, and
/// this says which rows that means.
pub fn write_projection(connection: &Connection, projection: &Projection) -> rusqlite::Result<()> {
    match projection {
        Projection::MessageUpdated { info, parts } => {
            if let Some(message) = message_of(info) {
                upsert_message(connection, &message)?;
            }
            // Compaction publishes the marker message and its summary part
            // together.
            for value in parts {
                let Some(part) = part_of(value) else { continue };
                upsert_part(connection, &part)?;
                title_from_first_prompt(connection, &part.session_id, &part)?;
            }
            Ok(())
        }
        Projection::MessagePartUpdated { part } => {
            let Some(part) = part_of(part) else { return Ok(()) };
            upsert_part(connection, &part)?;
            title_from_first_prompt(connection, &part.session_id, &part)
        }
        Projection::SessionUpdated { id, title, agent, model, archived } => {
            project_session_updated(
                connection,
                id,
                title.as_deref(),
                agent.as_deref(),
                model.as_deref(),
                *archived,
            )
        }
        Projection::SessionReverted { session_id, at } => {
            project_reverted(connection, session_id, at.as_deref())
        }
        Projection::SessionRevertUndone { session_id, undoing } => {
            project_revert_undone(connection, session_id, *undoing)
        }
        Projection::StepEnded { message_id, session_id, finish, cost, tokens } => {
            project_step_ended(
                connection,
                message_id,
                session_id.as_deref(),
                finish,
                *cost,
                *tokens,
            )
        }
        Projection::RetryScheduled { session_id, message_id } => {
            // No tool work starts until a successful handoff. Discard the
            // abandoned attempt's rows, not the event log or the message.
            connection.execute(
                "DELETE FROM part WHERE session_id = ?1 AND message_id = ?2
                   AND EXISTS (SELECT 1 FROM message WHERE session_id = ?1 AND id = ?2
                               AND role = 'assistant' AND completed_at IS NULL)",
                params![session_id, message_id],
            )?;
            Ok(())
        }
        Projection::StepFailed { message_id, error } => {
            project_step_failed(connection, message_id, error)
        }
        Projection::ExecutionStarted { session_id, execution_id, recovery_from } => {
            project_execution_started(connection, session_id, *execution_id, *recovery_from)
        }
        Projection::ExecutionFinished { session_id, execution_id } => {
            release_execution_claim(connection, session_id, *execution_id)
        }
        Projection::ExecutionInterrupted { session_id, shutdown, execution_id } => {
            // An interrupted execution is normally finished, so its claim is
            // released, except when the process was shut down mid-turn, where
            // the claim is the only evidence that something was in flight.
            if *shutdown {
                Ok(())
            } else {
                release_execution_claim(connection, session_id, *execution_id)
            }
        }
    }
}

/// The session a message belongs to, from the message itself.
///
/// A projection of a message does not carry the session separately: the
/// message carries it, and the row it is written to has to agree.
fn message_of(value: &serde_json::Value) -> Option<Message> {
    serde_json::from_value(value.clone()).ok()
}

/// A part, from the value it was written as.
fn part_of(value: &serde_json::Value) -> Option<Part> {
    serde_json::from_value(value.clone()).ok()
}

fn project_session_updated(
    connection: &Connection,
    id: &str,
    title: Option<&str>,
    agent: Option<&str>,
    model: Option<&str>,
    archived: neurust_core::log::Archived,
) -> rusqlite::Result<()> {
    if title.is_none()
        && agent.is_none()
        && model.is_none()
        && archived == neurust_core::log::Archived::Unchanged
    {
        return Ok(());
    }
    let archived = match archived {
        neurust_core::log::Archived::Unchanged => None,
        neurust_core::log::Archived::Set(false) => Some(None),
        neurust_core::log::Archived::Set(true) => Some(Some(now_ms())),
    };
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
/// The boundary is the first message to delete, not the last to keep: "revert to
/// this message" means this message goes too.
///
/// Ordering uses `(created_at, id)`, the same total order the transcript is read
/// in, because messages created in the same millisecond are otherwise ordered
/// arbitrarily.
///
/// Usage counters are recomputed rather than decremented, so the transcript and
/// its bill agree by construction.
fn project_reverted(
    connection: &Connection,
    session_id: &str,
    boundary: Option<&str>,
) -> rusqlite::Result<()> {
    let (created_at, id) = match boundary {
        // No boundary: empty the session.
        None => return clear_transcript(connection, session_id),
        Some(at) => {
            let found = connection
                .query_row(
                    "SELECT created_at FROM message WHERE session_id = ?1 AND id = ?2",
                    params![session_id, at],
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
        params![session_id, created_at, id],
    )?;
    connection.execute(
        "DELETE FROM message WHERE session_id = ?1
           AND (created_at > ?2 OR (created_at = ?2 AND id >= ?3))",
        params![session_id, created_at, id],
    )?;
    recompute_session_usage(connection, session_id)?;
    Ok(())
}

/// Puts a truncated transcript back.
///
/// Nothing was destroyed, the durable log still holds every message, because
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
    session_id: &str,
    undoing: i64,
) -> rusqlite::Result<()> {
    // The sequence number of the revert being undone. Zero would mean "replay
    // nothing", and is refused rather than silently emptying the session.
    if undoing <= 0 {
        return Ok(());
    }
    clear_transcript(connection, session_id)?;

    // Replaying the prefix can reach an earlier `session.revert.undone`, which
    // replays a strictly shorter prefix. Terminates; bounded by how many reverts
    // have been undone, which is a handful.
    let mut statement = connection.prepare(
        "SELECT seq, type, payload FROM event WHERE aggregate_id = ?1 AND seq < ?2 ORDER BY seq ASC",
    )?;
    let rows = statement.query_map(params![session_id, undoing], |row| {
        Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?))
    })?;
    let mut applied = 0usize;
    for row in rows {
        let (event_seq, kind, payload) = row?;
        let Some(mut projection) =
            neurust_core::log::project(session_id, event_seq, &kind, &payload)
                .map_err(|err| json_err_message(err.to_string()))?
        else {
            continue;
        };
        // A prefix rebuild needs the same legacy ID repair as a full rebuild.
        crate::events::scope_replayed_tool_part_ids(&mut projection);
        write_projection(connection, &projection)?;
        applied += 1;
    }
    tracing::trace!("undid a revert for {session_id}: {applied} event(s) replayed");
    Ok(())
}

/// Clears a transcript and its usage before a full revert or replay.
/// Partial reverts instead recompute the totals from surviving messages.
pub(crate) fn clear_transcript(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    crate::project::clear_projection(connection, session_id)?;
    zero_session_usage(connection, session_id)
}

fn zero_session_usage(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    connection.execute(
        "UPDATE session SET tokens_input = 0, tokens_output = 0, tokens_reasoning = 0,
             tokens_cache_read = 0, tokens_cache_write = 0, cost = 0
         WHERE id = ?1",
        [session_id],
    )?;
    Ok(())
}

/// Replaces a session's rolled-up usage with the sum of its surviving
/// assistant messages.
///
/// The two aggregates are written together by `session.step.ended`, so this is
/// normally a no-op. It exists because a revert is the one operation that
/// removes the inputs to one of them and not the other.
fn recompute_session_usage(connection: &Connection, session_id: &str) -> rusqlite::Result<()> {
    connection.execute(
        "UPDATE session SET
             tokens_input = coalesce((SELECT sum(tokens_input)  FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
             tokens_output = coalesce((SELECT sum(tokens_output) FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
             tokens_reasoning = coalesce((SELECT sum(tokens_reasoning) FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
             tokens_cache_read = coalesce((SELECT sum(tokens_cache_read) FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
             tokens_cache_write = coalesce((SELECT sum(tokens_cache_write) FROM message WHERE session_id = ?1 AND role = 'assistant'), 0),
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
/// only fires while the title is `NULL`, so a title the user chose is never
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

    let untitled: i64 = connection
        .query_row("SELECT 1 FROM session WHERE id = ?1 AND title IS NULL", [session_id], |row| {
            row.get(0)
        })
        .optional()?
        .map(|_: i64| 1)
        .unwrap_or(0);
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
/// Returns `None` for text with nothing to say, whitespace only, or only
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
    if title.is_empty() { None } else { Some(title) }
}

/// Claims the session for this execution.
pub fn project_execution_started(
    connection: &Connection,
    session_id: &str,
    execution_id: i64,
    recovery_from: Option<i64>,
) -> rusqlite::Result<()> {
    if let Some(expected_execution_id) = recovery_from {
        let updated = connection.execute(
            "UPDATE execution_claim SET claimed_at = ?2, attempt = attempt + 1, execution_id = ?3
             WHERE session_id = ?1 AND execution_id = ?4",
            params![session_id, now_ms(), execution_id, expected_execution_id],
        )?;
        if updated != 1 {
            return Err(rusqlite::Error::InvalidQuery);
        }
    } else {
        // Ordinary starts can claim only an idle session. An unresolved claim
        // is evidence of an uncertain outcome and cannot be overwritten.
        connection.execute(
            "INSERT INTO execution_claim (session_id, claimed_at, attempt, execution_id)
             VALUES (?1, ?2, 1, ?3)",
            params![session_id, now_ms(), execution_id],
        )?;
    }
    Ok(())
}

/// Releases the session's execution claim.
pub fn release_execution_claim(
    connection: &Connection,
    session_id: &str,
    execution_id: Option<i64>,
) -> rusqlite::Result<()> {
    match execution_id {
        Some(execution_id) => {
            connection.execute(
                "DELETE FROM execution_claim WHERE session_id = ?1 AND execution_id = ?2",
                params![session_id, execution_id],
            )?;
        }
        None => {
            connection
                .execute("DELETE FROM execution_claim WHERE session_id = ?1", [session_id])?;
        }
    }
    Ok(())
}

/// An engine error, as SQLite's.
fn json_err_message(message: String) -> rusqlite::Error {
    rusqlite::Error::ToSqlConversionFailure(Box::new(std::io::Error::other(message)))
}

/// Records the terminal state of an assistant message and rolls the step's
/// usage into its session.
///
/// The payload must carry `sessionID`: usage is rolled up per session and the
/// session is not derivable from the message id.
fn project_step_ended(
    connection: &Connection,
    message_id: &str,
    session_id: Option<&str>,
    finish: &str,
    cost: f64,
    usage: crate::model::TokenUsage,
) -> rusqlite::Result<()> {
    connection.execute(
        "UPDATE message SET completed_at = ?2, finish = ?3, cost = ?4,
             tokens_input = ?5, tokens_output = ?6, tokens_reasoning = ?7, tokens_cache_read = ?8, tokens_cache_write = ?9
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
            usage.cache_write,
        ],
    )?;

    // Without the session the message is still updated; only the roll-up is
    // skipped. Guessing here would corrupt another session's counters.
    let Some(session_id) = session_id else { return Ok(()) };
    connection.execute(
        "UPDATE session SET updated_at = ?2, cost = cost + ?3,
             tokens_input = tokens_input + ?4, tokens_output = tokens_output + ?5,
             tokens_reasoning = tokens_reasoning + ?6, tokens_cache_read = tokens_cache_read + ?7, tokens_cache_write = tokens_cache_write + ?8
         WHERE id = ?1",
        params![
            session_id,
            now_ms(),
            cost,
            usage.input,
            usage.output,
            usage.reasoning,
            usage.cache_read,
            usage.cache_write,
        ],
    )?;
    Ok(())
}

fn project_step_failed(
    connection: &Connection,
    message_id: &str,
    error: &str,
) -> rusqlite::Result<()> {
    connection.execute(
        "UPDATE message SET completed_at = ?2, error = ?3 WHERE id = ?1",
        params![message_id, now_ms(), error],
    )?;
    Ok(())
}

/// Inserts a message, or updates it if it already exists.
pub fn upsert_message(connection: &Connection, message: &Message) -> rusqlite::Result<()> {
    connection.execute(
        "INSERT INTO message (id, session_id, role, created_at, completed_at, agent_id, model_ref, finish, error, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, tokens_cache_write, cost)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
         ON CONFLICT(id) DO UPDATE SET
             completed_at = excluded.completed_at, agent_id = excluded.agent_id,
             model_ref = excluded.model_ref, finish = excluded.finish, error = excluded.error,
             tokens_input = excluded.tokens_input, tokens_output = excluded.tokens_output,
             tokens_reasoning = excluded.tokens_reasoning,
             tokens_cache_read = excluded.tokens_cache_read, tokens_cache_write = excluded.tokens_cache_write, cost = excluded.cost",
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
            message.tokens.cache_write,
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
    let changed = connection.execute(
        "INSERT INTO part (id, message_id, session_id, ordinal, type, text, tool_call_id, tool_name, tool_input, tool_output, tool_error, tool_status, tool_metadata, created_at, completed_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
         ON CONFLICT(id) DO UPDATE SET
             text = excluded.text, tool_input = excluded.tool_input,
             tool_output = excluded.tool_output, tool_error = excluded.tool_error,
             tool_status = excluded.tool_status, tool_metadata = excluded.tool_metadata,
             completed_at = excluded.completed_at
         WHERE part.message_id = excluded.message_id
           AND part.session_id = excluded.session_id",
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
    if changed == 0 {
        return Err(rusqlite::Error::SqliteFailure(
            rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_CONSTRAINT),
            Some("part ID is already owned by another message or session".into()),
        ));
    }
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
    connection
        .query_row("SELECT count(*) FROM message WHERE session_id = ?1", [session_id], |row| {
            row.get(0)
        })
        .optional()
        .map(|count| count.unwrap_or(0))
}
