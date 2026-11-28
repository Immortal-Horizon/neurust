//! Message and part queries.

use crate::model::{Message, MessageWithParts, Part, PartKind, Role, TokenUsage, ToolStatus};
use crate::store::Result;
use rusqlite::{OptionalExtension, Row};

const MESSAGE_COLUMNS: &str = "id, session_id, role, created_at, completed_at, agent_id, model_ref, finish, error, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, cost";
const PART_COLUMNS: &str = "id, message_id, session_id, ordinal, type, text, tool_call_id, tool_name, tool_input, tool_output, tool_error, tool_status, tool_metadata, created_at, completed_at";

pub fn row_to_message(row: &Row<'_>) -> rusqlite::Result<Message> {
    Ok(Message {
        id: row.get("id")?,
        session_id: row.get("session_id")?,
        role: match row.get::<_, String>("role")?.as_str() {
            "assistant" => Role::Assistant,
            "system" => Role::System,
            _ => Role::User,
        },
        created_at: row.get("created_at")?,
        completed_at: row.get("completed_at")?,
        agent_id: row.get("agent_id")?,
        model_ref: row.get("model_ref")?,
        finish: row.get("finish")?,
        error: row.get("error")?,
        tokens: TokenUsage {
            input: row.get("tokens_input")?,
            output: row.get("tokens_output")?,
            reasoning: row.get("tokens_reasoning")?,
            cache_read: row.get("tokens_cache_read")?,
            cache_write: 0,
        },
        cost: row.get("cost")?,
    })
}

pub fn row_to_part(row: &Row<'_>) -> rusqlite::Result<Part> {
    let metadata: Option<String> = row.get("tool_metadata")?;
    Ok(Part {
        id: row.get("id")?,
        message_id: row.get("message_id")?,
        session_id: row.get("session_id")?,
        ordinal: row.get("ordinal")?,
        kind: match row.get::<_, String>("type")?.as_str() {
            "reasoning" => PartKind::Reasoning,
            "tool" => PartKind::Tool,
            _ => PartKind::Text,
        },
        text: row.get("text")?,
        tool_call_id: row.get("tool_call_id")?,
        tool_name: row.get("tool_name")?,
        tool_input: row.get("tool_input")?,
        tool_output: row.get("tool_output")?,
        tool_error: row.get("tool_error")?,
        tool_status: row.get::<_, Option<String>>("tool_status")?.and_then(|status| {
            match status.as_str() {
                "pending" => Some(ToolStatus::Pending),
                "running" => Some(ToolStatus::Running),
                "completed" => Some(ToolStatus::Completed),
                "error" => Some(ToolStatus::Error),
                _ => None,
            }
        }),
        tool_metadata: metadata.and_then(|text| serde_json::from_str(&text).ok()),
        created_at: row.get("created_at")?,
        completed_at: row.get("completed_at")?,
    })
}

impl crate::store::Store {
    /// Inserts a message outside the event pipeline.
    ///
    /// The engine never uses this: `message`/`part` are a projection, written
    /// only by `crate::project`. It exists for fixtures and for tests that need
    /// to set up a transcript without replaying a turn.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn insert_message(&self, message: &Message) -> Result<()> {
        let message = message.clone();
        self.exec(move |connection| crate::project::upsert_message(connection, &message))
    }

    /// Reads one message by id.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn message(&self, id: &str) -> Result<Option<Message>> {
        let sql = format!("SELECT {MESSAGE_COLUMNS} FROM message WHERE id = ?1");
        let id = id.to_string();
        self.exec(move |connection| connection.query_row(&sql, [&id], row_to_message).optional())
    }

    /// Oldest-first page of messages for a session.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn messages(&self, session_id: &str, limit: usize) -> Result<Vec<Message>> {
        let sql = format!(
            "SELECT * FROM (
                 SELECT {MESSAGE_COLUMNS} FROM message WHERE session_id = ?1
                 ORDER BY created_at DESC, id DESC LIMIT ?2
             ) ORDER BY created_at ASC, id ASC"
        );
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows =
                statement.query_map(rusqlite::params![session_id, limit as i64], row_to_message)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Inserts a part outside the event pipeline. See [`crate::store::Store::insert_message`].
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn insert_part(&self, part: &Part) -> Result<()> {
        let part = part.clone();
        self.exec(move |connection| crate::project::upsert_part(connection, &part))
    }

    /// The parts of one message, in order.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn parts(&self, message_id: &str) -> Result<Vec<Part>> {
        let sql =
            format!("SELECT {PART_COLUMNS} FROM part WHERE message_id = ?1 ORDER BY ordinal ASC");
        let message_id = message_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map([&message_id], row_to_part)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Reads one part by id.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn part(&self, id: &str) -> Result<Option<Part>> {
        let sql = format!("SELECT {PART_COLUMNS} FROM part WHERE id = ?1");
        let id = id.to_string();
        self.exec(move |connection| connection.query_row(&sql, [&id], row_to_part).optional())
    }

    /// Messages of a session with their parts, oldest first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn messages_with_parts(
        &self,
        session_id: &str,
        limit: usize,
    ) -> Result<Vec<MessageWithParts>> {
        let messages = self.messages(session_id, limit)?;
        self.with_parts(messages)
    }

    /// A session's transcript from the very beginning, optionally stopping after
    /// `upto` (inclusive).
    ///
    /// `messages_with_parts` keeps the *most recent* `limit` messages, which is
    /// what building a request wants. A fork wants the opposite — the prefix, so
    /// a fork that copies the last 400 messages of a 10,000-message session is
    /// not a fork of the session but of its tail.
    ///
    /// A boundary that is not in this session is an error rather than a shorter
    /// or longer transcript. Returning the whole session would fork the wrong
    /// thing; returning nothing would quietly throw the conversation away, and
    /// the difference between those two is the user's history.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline. It also returns
    /// [`crate::Error::NotInTranscript`] when the boundary message is not in the
    /// session.
    pub fn transcript(
        &self,
        session_id: &str,
        upto: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MessageWithParts>> {
        let sql = format!(
            "SELECT * FROM (
                 SELECT {MESSAGE_COLUMNS} FROM message WHERE session_id = ?1
                 ORDER BY created_at DESC, id DESC LIMIT ?2
             ) ORDER BY created_at ASC, id ASC"
        );
        let session_id = session_id.to_string();
        let upto = upto.map(str::to_string);
        let query_for = session_id.clone();
        let mut messages: Vec<Message> = self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows =
                statement.query_map(rusqlite::params![query_for, limit as i64], row_to_message)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })?;
        if let Some(boundary) = &upto {
            let at =
                messages.iter().position(|message| &message.id == boundary).ok_or_else(|| {
                    crate::store::Error::NotInTranscript {
                        session: session_id.clone(),
                        message: boundary.clone(),
                    }
                })?;
            messages.truncate(at + 1);
        }
        self.with_parts(messages)
    }

    /// How many messages and parts a session's transcript holds.
    ///
    /// Two counts for one read, because "how much came back" is what an undo
    /// reports and fetching the rows to count them would be work for a number.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn transcript_counts(&self, session_id: &str) -> Result<(usize, usize)> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let messages: i64 = connection.query_row(
                "SELECT count(*) FROM message WHERE session_id = ?1",
                [&session_id],
                |row| row.get(0),
            )?;
            let parts: i64 = connection.query_row(
                "SELECT count(*) FROM part WHERE session_id = ?1",
                [&session_id],
                |row| row.get(0),
            )?;
            Ok((messages.max(0) as usize, parts.max(0) as usize))
        })
    }

    /// Counts what a revert starting at `from` would remove, as `(messages, parts)`.
    ///
    /// `from` is the first message to go, matching the projection exactly.
    /// Ordered by `(created_at, id)` — a total order — so the number a caller
    /// reports before acting is the number the projection actually removes. Both
    /// sides deriving the boundary independently is a disagreement waiting to
    /// happen.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn count_from(&self, session_id: &str, from: Option<&str>) -> Result<(usize, usize)> {
        let session_id = session_id.to_string();
        let from = from.map(str::to_string);
        self.exec(move |connection| {
            let (created_at, id) = match &from {
                // Below every timestamp, so `>=` takes everything.
                None => (i64::MIN, String::new()),
                Some(from) => {
                    let found = connection
                        .query_row(
                            "SELECT created_at FROM message WHERE session_id = ?1 AND id = ?2",
                            rusqlite::params![session_id, from],
                            |row| row.get::<_, i64>(0),
                        )
                        .optional()?;
                    match found {
                        Some(created_at) => (created_at, from.clone()),
                        // Not there: nothing at or after it can be named.
                        None => return Ok((0, 0)),
                    }
                }
            };
            let messages: i64 = connection.query_row(
                "SELECT count(*) FROM message WHERE session_id = ?1
                   AND (created_at > ?2 OR (created_at = ?2 AND id >= ?3))",
                rusqlite::params![session_id, created_at, id],
                |row| row.get(0),
            )?;
            let parts: i64 = connection.query_row(
                "SELECT count(*) FROM part WHERE session_id = ?1 AND message_id IN (
                     SELECT id FROM message WHERE session_id = ?2
                       AND (created_at > ?3 OR (created_at = ?3 AND id >= ?4))
                 )",
                rusqlite::params![session_id, session_id, created_at, id],
                |row| row.get(0),
            )?;
            Ok((messages.max(0) as usize, parts.max(0) as usize))
        })
    }

    fn with_parts(&self, messages: Vec<Message>) -> Result<Vec<MessageWithParts>> {
        let mut out = Vec::with_capacity(messages.len());
        for message in messages {
            let parts = self.parts(&message.id)?;
            out.push(MessageWithParts { message, parts });
        }
        Ok(out)
    }

    /// Deletes one message.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn delete_message(&self, id: &str) -> Result<()> {
        let id = id.to_string();
        self.exec(move |connection| {
            connection.execute("DELETE FROM message WHERE id = ?1", [&id])?;
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;

    fn part(id: &str, input: Option<&str>, output: Option<&str>) -> Part {
        Part {
            id: id.to_string(),
            message_id: "msg_1".to_string(),
            session_id: "ses_1".to_string(),
            ordinal: 2,
            kind: PartKind::Tool,
            text: None,
            tool_call_id: Some("call_1".to_string()),
            tool_name: Some("read".to_string()),
            tool_input: input.map(str::to_string),
            tool_output: output.map(str::to_string),
            tool_error: None,
            tool_status: Some(ToolStatus::Completed),
            tool_metadata: None,
            created_at: 0,
            completed_at: Some(0),
        }
    }

    /// A tool part is inserted as `pending` before its arguments have finished
    /// streaming, then upserted with the arguments and the result. Every field
    /// the later writes carry must survive the conflict update, or the model
    /// silently loses record of what it asked for.
    #[test]
    fn upsert_part_updates_arguments_that_arrive_after_the_insert() {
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
        let message = Message {
            id: "msg_1".to_string(),
            session_id: "ses_1".to_string(),
            role: Role::Assistant,
            created_at: 0,
            completed_at: None,
            agent_id: None,
            model_ref: None,
            finish: None,
            error: None,
            tokens: TokenUsage::default(),
            cost: 0.0,
        };
        store.insert_message(&message).unwrap();

        store.insert_part(&part("prt_1", None, None)).unwrap();
        assert_eq!(store.part("prt_1").unwrap().unwrap().tool_input, None);

        store
            .insert_part(&part("prt_1", Some("{\"path\":\"a.rs\"}"), Some("file contents")))
            .unwrap();

        let stored = store.part("prt_1").unwrap().unwrap();
        assert_eq!(
            stored.tool_input.as_deref(),
            Some("{\"path\":\"a.rs\"}"),
            "tool arguments were dropped by the upsert"
        );
        assert_eq!(stored.tool_output.as_deref(), Some("file contents"));
    }
}
