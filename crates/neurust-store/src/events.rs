//! The durable event log.
//!
//! Every state change that must survive a crash is appended here with a
//! per-aggregate sequence number allocated inside the same transaction as the
//! insert. Replay reads this table; the `message`/`part` tables are a projection
//! of it.
//!
//! Sequence allocation is not `MAX(seq) + 1`, which races and drifts. A single
//! `UPDATE ... RETURNING` against `event_sequence` keeps the counter and the log
//! consistent by construction.

use crate::store::Result;
use crate::store::Store;
pub use neurust_core::log::{Event, EventPage};

impl Store {
    /// Appends a durable event, allocating its sequence in the same transaction.
    ///
    /// Returns the stored row so callers can echo the assigned `seq` on the
    /// live event (a TUI needs it to resume replay without a gap).
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn append_event(&self, aggregate_id: &str, kind: &str, payload: &str) -> Result<Event> {
        let aggregate_id = aggregate_id.to_string();
        let kind = kind.to_string();
        let payload = payload.to_string();
        let created_at = crate::store::now_ms();

        self.transaction(move |connection| {
            // Allocate the next sequence. `RETURNING` gives it back without a
            // second round-trip and keeps the counter authoritative.
            let seq: i64 = connection.query_row(
                "INSERT INTO event_sequence (aggregate_id, seq) VALUES (?1, 1)
                 ON CONFLICT(aggregate_id) DO UPDATE SET seq = seq + 1
                 RETURNING seq",
                [&aggregate_id],
                |row| row.get(0),
            )?;

            // The id embeds the sequence, so it is unique by construction and
            // sorts into replay order. A timestamp would collide.
            let id = format!("evt_{aggregate_id}_{seq}");
            connection.execute(
                "INSERT INTO event (id, aggregate_id, seq, type, payload, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![id, aggregate_id, seq, kind, payload, created_at],
            )?;

            Ok(Event { id, aggregate_id, seq, kind, payload, created_at })
        })
    }

    /// Appends a durable event and applies its projection in one transaction.
    ///
    /// The projector runs inside the same transaction as the insert, so the read
    /// model cannot drift from the log: if projection fails, the event rolls
    /// back too. A log entry with no projection, or the reverse, is a corrupt
    /// state nothing else would notice.
    ///
    /// The projection is the engine's: it says what the fact means, and
    /// [`crate::project::write_projection`] says how to write it down.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn append_event_and_project(
        &self,
        aggregate_id: &str,
        kind: &str,
        payload: &str,
    ) -> Result<Event> {
        let aggregate_id = aggregate_id.to_string();
        let kind = kind.to_string();
        let payload = payload.to_string();
        let created_at = crate::store::now_ms();

        self.transaction(move |connection| {
            let seq: i64 = connection.query_row(
                "INSERT INTO event_sequence (aggregate_id, seq) VALUES (?1, 1)
                 ON CONFLICT(aggregate_id) DO UPDATE SET seq = seq + 1
                 RETURNING seq",
                [&aggregate_id],
                |row| row.get(0),
            )?;
            let id = format!("evt_{aggregate_id}_{seq}");
            connection.execute(
                "INSERT INTO event (id, aggregate_id, seq, type, payload, created_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                rusqlite::params![id, aggregate_id, seq, kind, payload, created_at],
            )?;
            // Projection failure rolls the whole thing back.
            let projection = neurust_core::log::project(&aggregate_id, seq, &kind, &payload)
                .map_err(|err| {
                    rusqlite::Error::ToSqlConversionFailure(Box::new(std::io::Error::other(
                        err.to_string(),
                    )))
                })?;
            if let Some(projection) = projection {
                crate::project::write_projection(connection, &projection)?;
            }
            Ok(Event { id, aggregate_id, seq, kind, payload, created_at })
        })
    }

    /// Rebuilds a session's read model from its log alone.
    ///
    /// This is the recovery path, and the proof that the projection is
    /// reconstructible: `project` is applied to every event in sequence order,
    /// folding by id exactly as a live subscriber would. Tool-part IDs are
    /// scoped to their session and message during replay. This also repairs
    /// legacy projections where a provider reused a call ID across messages or
    /// sessions and the old projector consequently attached a later result to
    /// the wrong transcript row.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn rebuild_projection(&self, aggregate_id: &str) -> Result<usize> {
        let aggregate_id = aggregate_id.to_string();
        self.transaction(move |connection| {
            // Step-ended events add to the session bill. Reset it along with
            // the transcript before folding the log, in the same transaction.
            crate::project::clear_transcript(connection, &aggregate_id)?;
            connection
                .execute("DELETE FROM execution_claim WHERE session_id = ?1", [&aggregate_id])?;
            let mut statement = connection.prepare(
                "SELECT seq, type, payload FROM event WHERE aggregate_id = ?1 ORDER BY seq ASC",
            )?;
            let rows = statement.query_map([&aggregate_id], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?))
            })?;
            let mut applied = 0usize;
            for row in rows {
                let (event_seq, kind, payload) = row?;
                let Some(mut projection) =
                    neurust_core::log::project(&aggregate_id, event_seq, &kind, &payload).map_err(
                        |err| {
                            rusqlite::Error::ToSqlConversionFailure(Box::new(
                                std::io::Error::other(err.to_string()),
                            ))
                        },
                    )?
                else {
                    continue;
                };
                scope_replayed_tool_part_ids(&mut projection);
                crate::project::write_projection(connection, &projection)?;
                applied += 1;
            }
            Ok(applied)
        })
    }

    /// How many times `kind` was published for one session.
    ///
    /// Recovery uses this to bound its own retries: the counter lives in the log
    /// rather than in the claim row, so it survives the claim being discharged.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn count_events_of_kind(&self, aggregate_id: &str, kind: &str) -> Result<i64> {
        let aggregate_id = aggregate_id.to_string();
        let kind = kind.to_string();
        self.exec(move |connection| {
            connection.query_row(
                "SELECT count(*) FROM event WHERE aggregate_id = ?1 AND type = ?2",
                rusqlite::params![aggregate_id, kind],
                |row| row.get(0),
            )
        })
    }

    /// Deletes every projected row for a session. Test support for proving the
    /// log can rebuild the transcript.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn clear_projection(&self, session_id: &str) -> Result<()> {
        let session_id = session_id.to_string();
        self.transaction(move |connection| {
            crate::project::clear_projection(connection, &session_id)
        })
    }

    /// Counts projected messages for a session.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn projected_message_count(&self, session_id: &str) -> Result<i64> {
        let session_id = session_id.to_string();
        self.exec(move |connection| crate::project::message_count(connection, &session_id))
    }

    /// Appends several events to one aggregate in a single transaction, giving
    /// them consecutive sequence numbers.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn append_events(
        &self,
        aggregate_id: &str,
        events: &[(&str, String)],
    ) -> Result<Vec<Event>> {
        let aggregate_id = aggregate_id.to_string();
        // Own the kinds: the closure is `'static`, so nothing borrowed escapes.
        let events: Vec<(String, String)> =
            events.iter().map(|(kind, payload)| (kind.to_string(), payload.clone())).collect();
        self.transaction(move |connection| {
            let mut rows = Vec::with_capacity(events.len());
            for (kind, payload) in events {
                let seq: i64 = connection.query_row(
                    "INSERT INTO event_sequence (aggregate_id, seq) VALUES (?1, 1)
                     ON CONFLICT(aggregate_id) DO UPDATE SET seq = seq + 1
                     RETURNING seq",
                    [&aggregate_id],
                    |row| row.get(0),
                )?;
                let id = format!("evt_{aggregate_id}_{seq}");
                let created_at = crate::store::now_ms();
                connection.execute(
                    "INSERT INTO event (id, aggregate_id, seq, type, payload, created_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    rusqlite::params![id, aggregate_id, seq, kind, payload, created_at],
                )?;
                rows.push(Event {
                    id,
                    aggregate_id: aggregate_id.clone(),
                    seq,
                    kind,
                    payload,
                    created_at,
                });
            }
            Ok(rows)
        })
    }

    /// Reads durable events for one aggregate after `after`, oldest first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn events_after(&self, aggregate_id: &str, after: i64, limit: usize) -> Result<EventPage> {
        let aggregate_id = aggregate_id.to_string();
        let limit = limit.clamp(1, 1000) as i64;
        self.exec(move |connection| {
            let mut statement = connection.prepare(
                "SELECT id, aggregate_id, seq, type, payload, created_at
                 FROM event WHERE aggregate_id = ?1 AND seq > ?2
                 ORDER BY seq ASC LIMIT ?3",
            )?;
            let rows =
                statement.query_map(rusqlite::params![aggregate_id, after, limit], |row| {
                    Ok(Event {
                        id: row.get(0)?,
                        aggregate_id: row.get(1)?,
                        seq: row.get(2)?,
                        kind: row.get(3)?,
                        payload: row.get(4)?,
                        created_at: row.get(5)?,
                    })
                })?;
            let mut events = Vec::new();
            for row in rows {
                events.push(row?);
            }
            let cursor = events.last().map(|event| event.seq).unwrap_or(after);
            Ok(EventPage { events, cursor })
        })
    }

    /// The highest sequence written for an aggregate; `0` when it has none.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn event_cursor(&self, aggregate_id: &str) -> Result<i64> {
        let aggregate_id = aggregate_id.to_string();
        self.exec(move |connection| {
            let seq = connection
                .query_row(
                    "SELECT seq FROM event_sequence WHERE aggregate_id = ?1",
                    [&aggregate_id],
                    |row| row.get::<_, i64>(0),
                )
                .optional()?;
            Ok(seq.unwrap_or(0))
        })
    }

    /// Counts durable events, optionally restricted to one kind.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn count_events(&self, kind: Option<&str>) -> Result<u64> {
        let kind = kind.map(str::to_string);
        self.exec(move |connection| {
            let count = match &kind {
                Some(kind) => connection.query_row(
                    "SELECT count(*) FROM event WHERE type = ?1",
                    [kind],
                    |row| row.get::<_, u64>(0),
                )?,
                None => connection
                    .query_row("SELECT count(*) FROM event", [], |row| row.get::<_, u64>(0))?,
            };
            Ok(count)
        })
    }
}

/// Gives replayed tool parts an identity that includes their owning message.
///
/// Older logs may contain provider call IDs in `Part::id`. Those IDs are only
/// unique within a provider response, so replaying them verbatim can reproduce
/// the collision that damaged the old projection. The event payload and
/// provider-facing `tool_call_id` remain unchanged; only the local projection
/// key is repaired.
pub(crate) fn scope_replayed_tool_part_ids(projection: &mut neurust_core::log::Projection) {
    use neurust_core::log::Projection;

    fn scope(part: &mut serde_json::Value) {
        let Some(object) = part.as_object_mut() else { return };
        if object.get("kind").and_then(serde_json::Value::as_str) != Some("tool") {
            return;
        }
        let Some(session_id) = object.get("session_id").and_then(serde_json::Value::as_str) else {
            return;
        };
        let Some(message_id) = object.get("message_id").and_then(serde_json::Value::as_str) else {
            return;
        };
        let Some(part_id) = object.get("id").and_then(serde_json::Value::as_str) else {
            return;
        };

        // Length prefixes make the concatenation unambiguous even if a legacy
        // identifier contains separators. The value is stable across rebuilds.
        let scoped = format!(
            "replayed_tool_{}:{}{}:{}{}:{}",
            session_id.len(),
            session_id,
            message_id.len(),
            message_id,
            part_id.len(),
            part_id,
        );
        object.insert("id".into(), serde_json::Value::String(scoped));
    }

    match projection {
        Projection::MessageUpdated { parts, .. } => parts.iter_mut().for_each(scope),
        Projection::MessagePartUpdated { part } => scope(part),
        _ => {}
    }
}

use rusqlite::OptionalExtension;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Message, Part, PartKind, Role, TokenUsage, ToolStatus};

    fn store() -> Store {
        Store::memory().unwrap()
    }

    /// Sequence numbers must be dense and ordered: replay depends on it.
    #[test]
    fn sequences_are_dense_and_ordered() {
        let store = store();
        let mut seen = Vec::new();
        for index in 0..10 {
            let row =
                store.append_event("ses_1", "test.event", &format!("{{\"n\":{index}}}")).unwrap();
            seen.push(row.seq);
        }
        assert_eq!(seen, (1..=10).collect::<Vec<i64>>(), "sequence must be dense and monotonic");
    }

    /// Aggregates are independent; one session's events must not consume
    /// another session's sequence numbers.
    #[test]
    fn aggregates_have_independent_sequences() {
        let store = store();
        store.append_event("ses_1", "a", "{}").unwrap();
        store.append_event("ses_2", "b", "{}").unwrap();
        let row = store.append_event("ses_1", "a", "{}").unwrap();
        assert_eq!(row.seq, 2, "ses_1 continues its own sequence");
    }

    /// Ids embed the sequence, so they are unique where a timestamp would
    /// collide for events written in the same millisecond.
    #[test]
    fn event_ids_do_not_collide() {
        let store = store();
        let mut ids = std::collections::HashSet::new();
        for _ in 0..200 {
            let row = store.append_event("ses_1", "test.event", "{}").unwrap();
            assert!(ids.insert(row.id.clone()), "duplicate event id {}", row.id);
        }
        assert_eq!(store.count_events(None).unwrap(), 200);
    }

    /// `after` is a cursor, not a timestamp.
    #[test]
    fn reads_resume_from_a_cursor() {
        let store = store();
        for index in 0..5 {
            store.append_event("ses_1", "test.event", &format!("{{\"n\":{index}}}")).unwrap();
        }
        let page = store.events_after("ses_1", 2, 10).unwrap();
        assert_eq!(page.events.len(), 3);
        assert_eq!(page.events[0].seq, 3);
        assert_eq!(page.cursor, 5);

        // Resuming from the cursor returns only what is new.
        let next = store.events_after("ses_1", page.cursor, 10).unwrap();
        assert!(next.events.is_empty(), "nothing new past the cursor");
        assert_eq!(next.cursor, 5, "cursor must not regress when idle");
    }

    #[test]
    fn reads_are_scoped_to_one_aggregate() {
        let store = store();
        store.append_event("ses_1", "a", "{}").unwrap();
        store.append_event("ses_2", "b", "{}").unwrap();
        let page = store.events_after("ses_1", 0, 10).unwrap();
        assert_eq!(page.events.len(), 1);
        assert_eq!(page.events[0].aggregate_id, "ses_1");
    }

    #[test]
    fn batches_get_consecutive_sequences() {
        let store = store();
        let rows = store
            .append_events("ses_1", &[("a", "{\"x\":1}".into()), ("b", "{\"x\":2}".into())])
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].seq, 1);
        assert_eq!(rows[1].seq, 2);
    }

    #[test]
    fn cursor_is_zero_for_an_unknown_aggregate() {
        let store = store();
        assert_eq!(store.event_cursor("ses_nothing").unwrap(), 0);
    }

    #[test]
    fn rebuild_repairs_legacy_tool_part_id_collisions_across_transcripts() {
        let store = store();
        store
            .exec(|connection| {
                connection.execute(
                    "INSERT INTO project (id, directory, created_at) VALUES ('prj_rebuild', '/w', 0)",
                    [],
                )?;
                for id in ["ses_a", "ses_b"] {
                    connection.execute(
                        "INSERT INTO session (id, project_id, created_at, updated_at)
                         VALUES (?1, 'prj_rebuild', 0, 0)",
                        [id],
                    )?;
                }
                Ok(())
            })
            .unwrap();
        for (session_id, message_id, output) in
            [("ses_a", "msg_a", "alpha"), ("ses_b", "msg_b", "beta")]
        {
            let message = Message {
                id: message_id.into(),
                session_id: session_id.into(),
                role: Role::Assistant,
                created_at: 1,
                completed_at: Some(2),
                agent_id: None,
                model_ref: None,
                finish: Some("tool_calls".into()),
                error: None,
                tokens: TokenUsage::default(),
                cost: 0.0,
            };
            let part = Part {
                id: "provider_call_1".into(),
                message_id: message_id.into(),
                session_id: session_id.into(),
                ordinal: 0,
                kind: PartKind::Tool,
                text: None,
                tool_call_id: Some("provider_call_1".into()),
                tool_name: Some("sample".into()),
                tool_input: Some("{}".into()),
                tool_output: Some(output.into()),
                tool_error: None,
                tool_status: Some(ToolStatus::Completed),
                tool_metadata: None,
                created_at: 1,
                completed_at: Some(2),
            };
            let payload =
                serde_json::json!({ "info": message, "parts": [part.clone()] }).to_string();
            store
                .append_event(session_id, neurust_core::bus::kind::MESSAGE_UPDATED, &payload)
                .unwrap();
            let update = Part { tool_output: Some(format!("{output} result")), ..part };
            store
                .append_event(
                    session_id,
                    neurust_core::bus::kind::MESSAGE_PART_UPDATED,
                    &serde_json::to_string(&update).unwrap(),
                )
                .unwrap();
        }

        // Rebuild the two historical aggregates independently, as a user can
        // do when repairing a known affected session. Both legacy IDs were the
        // same; replay must preserve both results under distinct local IDs.
        store.rebuild_projection("ses_a").unwrap();
        store.rebuild_projection("ses_b").unwrap();

        let alpha = store.parts("msg_a").unwrap();
        let beta = store.parts("msg_b").unwrap();
        assert_eq!(alpha[0].tool_output.as_deref(), Some("alpha result"));
        assert_eq!(beta[0].tool_output.as_deref(), Some("beta result"));
        assert_ne!(alpha[0].id, beta[0].id);
        assert_eq!(alpha[0].tool_call_id.as_deref(), Some("provider_call_1"));
        assert_eq!(beta[0].tool_call_id.as_deref(), Some("provider_call_1"));

        // Replay is deterministic, not a one-time rewrite with generated IDs.
        let first_id = alpha[0].id.clone();
        store.rebuild_projection("ses_a").unwrap();
        assert_eq!(store.parts("msg_a").unwrap()[0].id, first_id);
    }

    #[test]
    fn events_can_be_counted_by_kind() {
        let store = store();
        store.append_event("ses_1", "a", "{}").unwrap();
        store.append_event("ses_1", "a", "{}").unwrap();
        store.append_event("ses_1", "b", "{}").unwrap();
        assert_eq!(store.count_events(Some("a")).unwrap(), 2);
        assert_eq!(store.count_events(None).unwrap(), 3);
    }
}
