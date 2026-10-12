//! Message and part queries.

use crate::model::{Message, MessageWithParts, Part, PartKind, Role, ToolStatus, TokenUsage};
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
        tool_status: row
            .get::<_, Option<String>>("tool_status")?
            .and_then(|status| match status.as_str() {
                "pending" => Some(ToolStatus::Pending),
                "running" => Some(ToolStatus::Running),
                "completed" => Some(ToolStatus::Completed),
                "error" => Some(ToolStatus::Error),
                _ => None,
            }),
        tool_metadata: metadata.and_then(|text| serde_json::from_str(&text).ok()),
        created_at: row.get("created_at")?,
        completed_at: row.get("completed_at")?,
    })
}

fn role_text(role: Role) -> &'static str {
    match role {
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::System => "system",
    }
}

fn kind_text(kind: PartKind) -> &'static str {
    match kind {
        PartKind::Text => "text",
        PartKind::Reasoning => "reasoning",
        PartKind::Tool => "tool",
    }
}

fn status_text(status: Option<ToolStatus>) -> Option<&'static str> {
    status.map(|status| match status {
        ToolStatus::Pending => "pending",
        ToolStatus::Running => "running",
        ToolStatus::Completed => "completed",
        ToolStatus::Error => "error",
    })
}

impl crate::store::Store {
    pub fn insert_message(&self, message: &Message) -> Result<()> {
        let message = message.clone();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO message (id, session_id, role, created_at, completed_at, agent_id, model_ref, finish, error, tokens_input, tokens_output, tokens_reasoning, tokens_cache_read, cost)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)",
                rusqlite::params![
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
        })
    }

    pub fn update_message(&self, message: &Message) -> Result<()> {
        let message = message.clone();
        self.exec(move |connection| {
            connection.execute(
                "UPDATE message SET completed_at = ?2, finish = ?3, error = ?4, tokens_input = ?5, tokens_output = ?6,
                    tokens_reasoning = ?7, tokens_cache_read = ?8, cost = ?9
                 WHERE id = ?1",
                rusqlite::params![
                    message.id,
                    message.completed_at,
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
        })
    }

    pub fn message(&self, id: &str) -> Result<Option<Message>> {
        let sql = format!("SELECT {MESSAGE_COLUMNS} FROM message WHERE id = ?1");
        let id = id.to_string();
        self.exec(move |connection| {
            connection
                .query_row(&sql, [&id], row_to_message)
                .optional()
                .map_err(Into::into)
        })
    }

    /// Oldest-first page of messages for a session.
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
            let rows = statement.query_map(rusqlite::params![session_id, limit as i64], row_to_message)?;
            rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
        })
    }

    pub fn insert_part(&self, part: &Part) -> Result<()> {
        self.upsert_part(part)
    }

    pub fn upsert_part(&self, part: &Part) -> Result<()> {
        let part = part.clone();
        let metadata = part
            .tool_metadata
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .map_err(|source| {
                crate::store::Error::Sqlite(rusqlite::Error::ToSqlConversionFailure(Box::new(source)))
            })?;
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO part (id, message_id, session_id, ordinal, type, text, tool_call_id, tool_name, tool_input, tool_output, tool_error, tool_status, tool_metadata, created_at, completed_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)
                 ON CONFLICT(id) DO UPDATE SET
                    text = excluded.text, tool_input = excluded.tool_input,
                    tool_output = excluded.tool_output, tool_error = excluded.tool_error,
                    tool_status = excluded.tool_status, tool_metadata = excluded.tool_metadata,
                    completed_at = excluded.completed_at",
                rusqlite::params![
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
        })
    }

    pub fn parts(&self, message_id: &str) -> Result<Vec<Part>> {
        let sql = format!("SELECT {PART_COLUMNS} FROM part WHERE message_id = ?1 ORDER BY ordinal ASC");
        let message_id = message_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map([&message_id], row_to_part)?;
            rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
        })
    }

    pub fn part(&self, id: &str) -> Result<Option<Part>> {
        let sql = format!("SELECT {PART_COLUMNS} FROM part WHERE id = ?1");
        let id = id.to_string();
        self.exec(move |connection| {
            connection
                .query_row(&sql, [&id], row_to_part)
                .optional()
                .map_err(Into::into)
        })
    }

    /// Messages of a session with their parts, oldest first.
    pub fn messages_with_parts(&self, session_id: &str, limit: usize) -> Result<Vec<MessageWithParts>> {
        let messages = self.messages(session_id, limit)?;
        let mut out = Vec::with_capacity(messages.len());
        for message in messages {
            let parts = self.parts(&message.id)?;
            out.push(MessageWithParts { message, parts });
        }
        Ok(out)
    }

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

        store.upsert_part(&part("prt_1", None, None)).unwrap();
        assert_eq!(store.part("prt_1").unwrap().unwrap().tool_input, None);

        store
            .upsert_part(&part("prt_1", Some("{\"path\":\"a.rs\"}"), Some("file contents")))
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
