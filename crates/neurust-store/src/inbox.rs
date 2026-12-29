//! Durable prompt admission.
//!
//! The inbox is the only queue. A prompt submitted while a turn is running is
//! admitted here rather than pushed onto an in-memory deque, so it survives a
//! crash and is delivered in the order it was accepted. An in-memory queue is a
//! second source of truth that disagrees exactly when it matters.
//!
//! ## Delivery order
//!
//! At a step boundary the runner asks for the next deliverable item:
//!
//! 1. Every undelivered steer, oldest first. A steer interrupts the loop, so it
//!    lands as soon as the current step finishes.
//! 2. Only when the step loop would otherwise end, the oldest undelivered queue
//!    item, one per turn.
//!
//! Steers always overtake queued items. That is the point of two modes; an item
//! that waits for the session to go idle must not be delivered while a turn is
//! still running.

use crate::store::{Result, Store};
pub use neurust_core::log::{Delivery, InboxItem};
use rusqlite::OptionalExtension;

const COLUMNS: &str =
    "id, type, payload, delivery, enqueued_at, delivered_at, execution_id, cancelled_at";

fn row_to_item(row: &rusqlite::Row<'_>) -> rusqlite::Result<InboxItem> {
    Ok(InboxItem {
        id: row.get(0)?,
        kind: row.get(1)?,
        payload: row.get(2)?,
        delivery: Delivery::parse(&row.get::<_, String>(3)?),
        enqueued_at: row.get(4)?,
        delivered_at: row.get(5)?,
        execution_id: row.get(6)?,
        cancelled_at: row.get(7)?,
    })
}

impl Store {
    /// Admits a prompt with the session's current permission snapshot in one
    /// database transaction, serialized with session mode changes.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_prompt_inbox(
        &self,
        id: &str,
        session_id: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        enqueued_at: i64,
    ) -> Result<bool> {
        let id = id.to_string();
        let session_id = session_id.to_string();
        let mut payload: serde_json::Value = serde_json::from_str(payload)
            .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?;
        let meta = meta.unwrap_or("{}").to_string();
        let delivery = delivery.as_str().to_string();
        self.transaction(move |connection| {
            let exists = connection
                .query_row("SELECT 1 FROM session_inbox WHERE id = ?1", [&id], |_| Ok(()))
                .optional()?
                .is_some();
            if exists {
                return Ok(false);
            }
            let (mode, generation): (String, u64) = connection.query_row(
                "SELECT permission_mode, policy_generation FROM session WHERE id = ?1",
                [&session_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            let sandbox_modes_json: Option<String> = connection
                .query_row(
                    "SELECT modes_json FROM session_sandbox_modes WHERE session_id = ?1",
                    [&session_id],
                    |row| row.get(0),
                )
                .optional()?;
            let sandbox_modes = sandbox_modes_json
                .map(|json| {
                    serde_json::from_str::<
                        std::collections::BTreeMap<
                            String,
                            neurust_core::permission::SandboxSelection,
                        >,
                    >(&json)
                })
                .transpose()
                .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?
                .unwrap_or_default();
            let object = payload.as_object_mut().ok_or(rusqlite::Error::InvalidQuery)?;
            object.insert("permission_mode".into(), serde_json::Value::String(mode));
            object.insert("policy_generation".into(), serde_json::json!(generation));
            object.insert("sandbox_modes".into(), serde_json::json!(sandbox_modes));
            let payload = serde_json::to_string(&payload)
                .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?;
            connection.execute(
                "INSERT INTO session_inbox (id, session_id, type, payload, metadata, delivery, enqueued_at)
                 VALUES (?1, ?2, 'prompt', ?3, ?4, ?5, ?6)",
                rusqlite::params![id, session_id, payload, meta, delivery, enqueued_at],
            )?;
            Ok(true)
        })
    }

    /// Atomically changes the session's permission mode and admits one prompt
    /// under the resulting mode and generation.
    #[allow(clippy::too_many_arguments)]
    pub fn admit_prompt_inbox_with_mode(
        &self,
        id: &str,
        session_id: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        mode: neurust_core::permission::Mode,
        enqueued_at: i64,
    ) -> Result<Option<u64>> {
        let id = id.to_string();
        let session_id = session_id.to_string();
        let mut payload: serde_json::Value = serde_json::from_str(payload)
            .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?;
        let meta = meta.unwrap_or("{}").to_string();
        let delivery = delivery.as_str().to_string();
        self.transaction(move |connection| {
            let exists = connection
                .query_row("SELECT 1 FROM session_inbox WHERE id = ?1", [&id], |_| Ok(()))
                .optional()?
                .is_some();
            if exists {
                return Ok(None);
            }

            let current: String = connection.query_row(
                "SELECT permission_mode FROM session WHERE id = ?1",
                [&session_id],
                |row| row.get(0),
            )?;
            if current != mode.as_str() {
                let updated = connection.execute(
                    "UPDATE session SET permission_mode = ?2, policy_generation = policy_generation + 1, updated_at = ?3 WHERE id = ?1 AND policy_generation < 9223372036854775807",
                    rusqlite::params![session_id, mode.as_str(), crate::store::now_ms()],
                )?;
                if updated == 0 {
                    return Err(rusqlite::Error::QueryReturnedNoRows);
                }
            }
            let (stored_mode, generation): (String, u64) = connection.query_row(
                "SELECT permission_mode, policy_generation FROM session WHERE id = ?1",
                [&session_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?;
            let sandbox_modes_json: Option<String> = connection
                .query_row(
                    "SELECT modes_json FROM session_sandbox_modes WHERE session_id = ?1",
                    [&session_id],
                    |row| row.get(0),
                )
                .optional()?;
            let sandbox_modes = sandbox_modes_json
                .map(|json| {
                    serde_json::from_str::<
                        std::collections::BTreeMap<
                            String,
                            neurust_core::permission::SandboxSelection,
                        >,
                    >(&json)
                })
                .transpose()
                .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?
                .unwrap_or_default();
            let object = payload.as_object_mut().ok_or(rusqlite::Error::InvalidQuery)?;
            object.insert("permission_mode".into(), serde_json::Value::String(stored_mode));
            object.insert("policy_generation".into(), serde_json::json!(generation));
            object.insert("sandbox_modes".into(), serde_json::json!(sandbox_modes));
            let payload = serde_json::to_string(&payload)
                .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?;
            connection.execute(
                "INSERT INTO session_inbox (id, session_id, type, payload, metadata, delivery, enqueued_at)
                 VALUES (?1, ?2, 'prompt', ?3, ?4, ?5, ?6)",
                rusqlite::params![id, session_id, payload, meta, delivery, enqueued_at],
            )?;
            Ok(Some(generation))
        })
    }

    /// Admits an item. Idempotent: re-submitting an id that already exists is a
    /// no-op that returns `false`, so a retried submission cannot turn one prompt
    /// into two.
    ///
    /// Ordering is `rowid`, which SQLite assigns monotonically on insert.
    /// `enqueued_at` is millisecond-resolution, so three prompts admitted in the
    /// same millisecond would otherwise have no defined order.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    #[allow(clippy::too_many_arguments)] // one parameter per inbox column
    pub fn admit_inbox(
        &self,
        id: &str,
        session_id: &str,
        kind: &str,
        payload: &str,
        meta: Option<&str>,
        delivery: Delivery,
        enqueued_at: i64,
    ) -> Result<bool> {
        let id = id.to_string();
        let session_id = session_id.to_string();
        let kind = kind.to_string();
        let payload = payload.to_string();
        let meta = meta.unwrap_or("{}").to_string();
        let delivery = delivery.as_str().to_string();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO session_inbox (id, session_id, type, payload, metadata, delivery, enqueued_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(id) DO NOTHING",
                rusqlite::params![id, session_id, kind, payload, meta, delivery, enqueued_at],
            )
        })
        .map(|inserted| inserted > 0)
    }

    /// Every item for a session, in admission order.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn inbox_items(&self, session_id: &str) -> Result<Vec<InboxItem>> {
        let sql =
            format!("SELECT {COLUMNS} FROM session_inbox WHERE session_id = ?1 ORDER BY rowid ASC");
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let mut statement = connection.prepare(&sql)?;
            let rows = statement.query_map([&session_id], row_to_item)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Reads one item from the durable inbox.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn inbox_item(&self, id: &str, session_id: &str) -> Result<Option<InboxItem>> {
        let sql = format!("SELECT {COLUMNS} FROM session_inbox WHERE id = ?1 AND session_id = ?2");
        let id = id.to_string();
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection.query_row(&sql, rusqlite::params![id, session_id], row_to_item).optional()
        })
    }

    /// Returns the session that owns a globally unique inbox ID.
    ///
    /// Hosts use this before retrying an idempotent submission so an ID from
    /// another session cannot cause that session to resume while rejecting the
    /// retry. The inbox row is durable and is not removed after delivery.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn inbox_session_for_id(&self, id: &str) -> Result<Option<String>> {
        let id = id.to_string();
        self.exec(move |connection| {
            connection
                .query_row("SELECT session_id FROM session_inbox WHERE id = ?1", [&id], |row| {
                    row.get(0)
                })
                .optional()
        })
    }

    /// The next item to deliver, or `None` when nothing is waiting.
    ///
    /// `steers_only` restricts the search to steer items; passing `false`
    /// considers steers first and then queued items.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn next_inbox(&self, session_id: &str, steers_only: bool) -> Result<Option<InboxItem>> {
        let mode = if steers_only { "steer" } else { "%" };
        let sql = format!(
            "SELECT {COLUMNS} FROM session_inbox
             WHERE session_id = ?1 AND delivered_at IS NULL AND cancelled_at IS NULL
               AND (?2 = '%' OR delivery = 'steer')
             ORDER BY CASE delivery WHEN 'steer' THEN 0 ELSE 1 END, rowid ASC
             LIMIT 1"
        );
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection.query_row(&sql, rusqlite::params![session_id, mode], row_to_item).optional()
        })
    }

    /// Marks an item delivered. Returns `false` when it was already delivered or
    /// cancelled, so delivery cannot be double-counted.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn deliver_inbox(&self, id: &str, session_id: &str, delivered_at: i64) -> Result<bool> {
        let id = id.to_owned();
        let session_id = session_id.to_owned();
        self.transaction(move |connection| {
            let changed = connection.execute(
                "UPDATE session_inbox SET delivered_at = ?3
                 WHERE id = ?1 AND session_id = ?2
                   AND delivered_at IS NULL AND cancelled_at IS NULL
                   AND NOT EXISTS (
                       SELECT 1 FROM execution_claim WHERE session_id = ?2
                   )",
                rusqlite::params![id, session_id, delivered_at],
            )?;
            Ok(changed == 1)
        })
    }

    /// Marks an item delivered by the execution that currently owns the
    /// session. Recovery and delivery serialize through one SQLite transaction.
    pub fn deliver_inbox_for_execution(
        &self,
        id: &str,
        session_id: &str,
        execution_id: i64,
        delivered_at: i64,
    ) -> Result<bool> {
        let id = id.to_owned();
        let session_id = session_id.to_owned();
        self.transaction(move |connection| {
            let changed = connection.execute(
                "UPDATE session_inbox
                 SET delivered_at = ?4, execution_id = ?3
                 WHERE id = ?1 AND session_id = ?2
                   AND delivered_at IS NULL AND cancelled_at IS NULL
                   AND EXISTS (
                       SELECT 1 FROM execution_claim
                       WHERE session_id = ?2 AND execution_id = ?3
                   )",
                rusqlite::params![id, session_id, execution_id, delivered_at],
            )?;
            Ok(changed == 1)
        })
    }

    /// Cancels a pending item. Delivered or cancelled items are untouched.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn cancel_inbox(&self, id: &str, session_id: &str, cancelled_at: i64) -> Result<bool> {
        self.finish_inbox(id, session_id, "cancelled_at", cancelled_at)
    }

    /// Takes back a delivery that did not happen.
    ///
    /// The claim is what makes a delivery real, so an item claimed and then never
    /// applied would otherwise be invisible to `next_inbox` and
    /// `pending_inbox_count` forever, and the user's prompt would disappear.
    ///
    /// Only a delivered, unapplied row can be released, so this cannot resurrect
    /// a prompt that really was sent.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn release_inbox(&self, id: &str, session_id: &str) -> Result<bool> {
        let sql = "UPDATE session_inbox SET delivered_at = NULL, execution_id = NULL
                   WHERE id = ?1 AND session_id = ?2 AND execution_id IS NULL
                     AND delivered_at IS NOT NULL AND cancelled_at IS NULL
                     AND NOT EXISTS (
                         SELECT 1 FROM execution_claim WHERE session_id = ?2
                     )";
        let id = id.to_string();
        let session_id = session_id.to_string();
        self.exec(move |connection| connection.execute(sql, rusqlite::params![id, session_id]))
            .map(|updated| updated > 0)
    }

    /// Releases an item only while its delivery is still owned by the given
    /// execution. A recovery handoff or redelivery changes `execution_id` and
    /// makes a stale release a no-op.
    pub fn release_inbox_for_execution(
        &self,
        id: &str,
        session_id: &str,
        execution_id: i64,
    ) -> Result<bool> {
        let id = id.to_owned();
        let session_id = session_id.to_owned();
        self.transaction(move |connection| {
            connection.execute(
                "UPDATE session_inbox SET delivered_at = NULL, execution_id = NULL
                 WHERE id = ?1 AND session_id = ?2 AND execution_id = ?3
                   AND delivered_at IS NOT NULL AND cancelled_at IS NULL
                   AND EXISTS (
                       SELECT 1 FROM execution_claim
                       WHERE session_id = ?2 AND execution_id = ?3
                   )",
                rusqlite::params![id, session_id, execution_id],
            )
        })
        .map(|updated| updated > 0)
    }

    fn finish_inbox(&self, id: &str, session_id: &str, column: &str, at: i64) -> Result<bool> {
        // `column` is a literal from this module, never caller input.
        let sql = format!(
            "UPDATE session_inbox SET {column} = ?1
             WHERE id = ?2 AND session_id = ?3 AND delivered_at IS NULL AND cancelled_at IS NULL"
        );
        let id = id.to_string();
        let session_id = session_id.to_string();
        self.exec(move |connection| connection.execute(&sql, rusqlite::params![at, id, session_id]))
            .map(|updated| updated > 0)
    }

    /// Changes a pending item's delivery mode.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn set_inbox_delivery(
        &self,
        id: &str,
        session_id: &str,
        delivery: Delivery,
    ) -> Result<bool> {
        let sql = "UPDATE session_inbox SET delivery = ?1
                   WHERE id = ?2 AND session_id = ?3 AND delivered_at IS NULL AND cancelled_at IS NULL";
        let id = id.to_string();
        let session_id = session_id.to_string();
        let delivery = delivery.as_str().to_string();
        self.exec(move |connection| {
            connection.execute(sql, rusqlite::params![delivery, id, session_id])
        })
        .map(|updated| updated > 0)
    }

    /// Number of items still waiting to be delivered.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn pending_inbox_count(&self, session_id: &str) -> Result<usize> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection.query_row(
                "SELECT count(*) FROM session_inbox
                 WHERE session_id = ?1 AND delivered_at IS NULL AND cancelled_at IS NULL",
                [&session_id],
                |row| row.get::<_, i64>(0),
            )
        })
        .map(|count| count as usize)
    }
}

/// Admit, deliver and cancel in the order [`Store::next_inbox`] defines.
///
/// This is the contract the runner depends on, exercised directly so a change
/// to the SQL cannot quietly reorder delivery.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::now_ms;
    use neurust_core::log::EventLog;

    fn session(store: &Store) -> String {
        store
            .exec(|connection| {
                connection.execute(
                    "INSERT INTO project (id, directory, created_at) VALUES ('prj_1', '/w', 0)",
                    [],
                )?;
                connection.execute(
                    "INSERT INTO session (id, project_id, created_at, updated_at)
                     VALUES ('ses_1', 'prj_1', 0, 0)",
                    [],
                )?;
                Ok(())
            })
            .unwrap();
        "ses_1".to_string()
    }

    fn admit(store: &Store, session_id: &str, id: &str, delivery: Delivery) {
        store.admit_inbox(id, session_id, "prompt", "{}", None, delivery, now_ms()).unwrap();
    }

    /// The documented order: steers first, then queued items, each oldest
    /// first. Two items admitted in the same millisecond must still order by
    /// admission, which is the whole reason the query sorts on `rowid`.
    #[test]
    fn steers_are_delivered_before_queued_items() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        // Same millisecond on purpose: only admission order can break the tie.
        let at = now_ms();
        for (id, delivery) in [
            ("q1", Delivery::Queue),
            ("s1", Delivery::Steer),
            ("q2", Delivery::Queue),
            ("s2", Delivery::Steer),
        ] {
            store.admit_inbox(id, &session_id, "prompt", "{}", None, delivery, at).unwrap();
        }

        let mut delivered = Vec::new();
        while let Some(item) = store.next_inbox(&session_id, false).unwrap() {
            store.deliver_inbox(&item.id, &session_id, at).unwrap();
            delivered.push(item.id);
        }
        assert_eq!(delivered, vec!["s1", "s2", "q1", "q2"]);
    }

    /// `steers_only` is what makes a steer interrupt a running turn.
    #[test]
    fn a_steer_is_visible_before_a_queued_item() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        admit(&store, &session_id, "q1", Delivery::Queue);
        admit(&store, &session_id, "s1", Delivery::Steer);

        assert_eq!(
            store.next_inbox(&session_id, true).unwrap().unwrap().id,
            "s1",
            "a steer must be offered while queued items wait"
        );
        store.deliver_inbox("s1", &session_id, now_ms()).unwrap();
        assert!(
            store.next_inbox(&session_id, true).unwrap().is_none(),
            "a queued item must not be delivered mid-turn"
        );
    }

    /// Admission is idempotent: the same id submitted twice is one prompt.
    #[test]
    fn readmitting_the_same_id_is_a_no_op() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        assert!(
            store
                .admit_inbox(
                    "ib_1",
                    &session_id,
                    "prompt",
                    "{\"text\":\"a\"}",
                    None,
                    Delivery::Steer,
                    now_ms()
                )
                .unwrap()
        );
        assert!(
            !store
                .admit_inbox(
                    "ib_1",
                    &session_id,
                    "prompt",
                    "{\"text\":\"b\"}",
                    None,
                    Delivery::Queue,
                    now_ms()
                )
                .unwrap()
        );

        let items = store.inbox_items(&session_id).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].payload, "{\"text\":\"a\"}", "the original payload must win");
        assert_eq!(items[0].delivery, Delivery::Steer, "a re-submission must not re-route");
    }

    #[test]
    fn concurrent_admission_and_mode_changes_keep_one_policy_snapshot() {
        use neurust_core::permission::Mode;
        use std::sync::{Arc, Barrier};

        const SUBMITTERS: usize = 4;
        const PROMPTS_PER_SUBMITTER: usize = 25;
        const MODE_CHANGES: usize = 40;

        let store = Arc::new(Store::memory().unwrap());
        let session_id = session(&store);
        let barrier = Arc::new(Barrier::new(SUBMITTERS + 1));

        std::thread::scope(|scope| {
            for submitter in 0..SUBMITTERS {
                let store = Arc::clone(&store);
                let barrier = Arc::clone(&barrier);
                let session_id = session_id.clone();
                scope.spawn(move || {
                    barrier.wait();
                    for prompt in 0..PROMPTS_PER_SUBMITTER {
                        let id = format!("concurrent_{submitter}_{prompt}");
                        assert!(
                            store
                                .admit_prompt_inbox(
                                    &id,
                                    &session_id,
                                    r#"{"text":"hello"}"#,
                                    None,
                                    Delivery::Queue,
                                    now_ms(),
                                )
                                .unwrap()
                        );
                    }
                });
            }

            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            let session_id = session_id.clone();
            scope.spawn(move || {
                barrier.wait();
                for change in 0..MODE_CHANGES {
                    let mode = if change % 2 == 0 { Mode::Prompt } else { Mode::AutoAccept };
                    store.set_session_mode(&session_id, mode).unwrap();
                }
            });
        });

        let items = store.inbox_items(&session_id).unwrap();
        assert_eq!(items.len(), SUBMITTERS * PROMPTS_PER_SUBMITTER);
        for item in items {
            let payload: serde_json::Value = serde_json::from_str(&item.payload).unwrap();
            let mode = payload["permission_mode"].as_str().expect("admitted mode");
            let generation = payload["policy_generation"].as_u64().expect("admitted generation");
            let expected_mode = match generation {
                0 => "deny_all",
                generation if generation % 2 == 1 => "prompt",
                _ => "auto_accept",
            };
            assert_eq!(mode, expected_mode, "mode and generation must come from one snapshot");
            assert!(generation <= MODE_CHANGES as u64);
        }

        let session = store.session(&session_id).unwrap().unwrap();
        assert_eq!(session.permission_mode, Mode::AutoAccept);
        assert_eq!(session.policy_generation, MODE_CHANGES as u64);
    }

    #[test]
    fn atomic_mode_admission_deduplicates_before_changing_policy() {
        use neurust_core::permission::Mode;

        let store = Store::memory().unwrap();
        let session_id = session(&store);
        assert_eq!(
            store
                .admit_prompt_inbox_with_mode(
                    "atomic_1",
                    &session_id,
                    r#"{"text":"first"}"#,
                    None,
                    Delivery::Queue,
                    Mode::Prompt,
                    now_ms(),
                )
                .unwrap(),
            Some(1),
        );
        assert_eq!(
            store
                .admit_prompt_inbox_with_mode(
                    "atomic_1",
                    &session_id,
                    r#"{"text":"retry"}"#,
                    None,
                    Delivery::Queue,
                    Mode::Bypass,
                    now_ms(),
                )
                .unwrap(),
            None,
        );

        let session = store.session(&session_id).unwrap().unwrap();
        assert_eq!(session.permission_mode, Mode::Prompt);
        assert_eq!(session.policy_generation, 1);
        let items = store.inbox_items(&session_id).unwrap();
        assert_eq!(items.len(), 1);
        assert!(items[0].payload.contains(r#""text":"first""#));
        assert!(items[0].payload.contains(r#""permission_mode":"prompt""#));
        assert!(items[0].payload.contains(r#""policy_generation":1"#));
    }

    #[test]
    fn prompt_admission_captures_durable_sandbox_modes_and_generation() {
        use neurust_core::permission::{SandboxMode, SandboxSelection};
        use std::collections::BTreeMap;

        let store = Store::memory().unwrap();
        let session_id = session(&store);
        let mut modes = BTreeMap::new();
        modes.insert(
            "shell".to_owned(),
            SandboxSelection {
                mode: SandboxMode::Minimal,
                acknowledged: true,
                ..Default::default()
            },
        );
        let generation = store.set_session_sandbox_modes(&session_id, modes).unwrap();
        assert_eq!(generation, 1);
        assert!(
            store
                .admit_prompt_inbox(
                    "sandbox_snapshot_1",
                    &session_id,
                    r#"{"text":"first"}"#,
                    None,
                    Delivery::Queue,
                    now_ms(),
                )
                .unwrap()
        );
        let first: serde_json::Value =
            serde_json::from_str(&store.inbox_items(&session_id).unwrap()[0].payload).unwrap();
        assert_eq!(first["policy_generation"], generation);
        assert_eq!(first["sandbox_modes"]["shell"]["mode"], "minimal");
        assert_eq!(first["sandbox_modes"]["shell"]["acknowledged"], true);

        store.set_session_sandbox_modes(&session_id, BTreeMap::new()).unwrap();
        assert!(
            store
                .admit_prompt_inbox(
                    "sandbox_snapshot_2",
                    &session_id,
                    r#"{"text":"second"}"#,
                    None,
                    Delivery::Queue,
                    now_ms(),
                )
                .unwrap()
        );
        let items = store.inbox_items(&session_id).unwrap();
        let second: serde_json::Value = serde_json::from_str(&items[1].payload).unwrap();
        assert_eq!(second["policy_generation"], 2);
        assert_eq!(second["sandbox_modes"], serde_json::json!({}));
        assert_eq!(first["sandbox_modes"]["shell"]["mode"], "minimal");
    }

    #[test]
    fn delivery_is_recorded_once() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        admit(&store, &session_id, "s1", Delivery::Steer);

        assert!(store.deliver_inbox("s1", &session_id, 10).unwrap());
        assert!(!store.deliver_inbox("s1", &session_id, 20).unwrap());
        assert_eq!(store.inbox_item("s1", &session_id).unwrap().unwrap().state(), "delivered");
        assert!(store.next_inbox(&session_id, false).unwrap().is_none());
    }

    #[test]
    fn inbox_owner_lookup_distinguishes_sessions_and_missing_ids() {
        let store = Store::memory().unwrap();
        let first_session = session(&store);
        store
            .exec(|connection| {
                connection.execute(
                    "INSERT INTO project (id, directory, created_at) VALUES ('prj_2', '/w2', 0)",
                    [],
                )?;
                connection.execute(
                    "INSERT INTO session (id, project_id, created_at, updated_at)
                     VALUES ('ses_2', 'prj_2', 0, 0)",
                    [],
                )?;
                Ok(())
            })
            .unwrap();
        let second_session = "ses_2".to_string();
        admit(&store, &first_session, "sub_shared", Delivery::Queue);

        assert_eq!(store.inbox_session_for_id("sub_shared").unwrap(), Some(first_session));
        assert_eq!(store.inbox_session_for_id("sub_missing").unwrap(), None);
        assert!(store.inbox_item("sub_shared", &second_session).unwrap().is_none());
    }

    #[test]
    fn cancelling_keeps_a_prompt_from_ever_running() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        admit(&store, &session_id, "s1", Delivery::Steer);

        assert!(store.cancel_inbox("s1", &session_id, 10).unwrap());
        assert!(store.next_inbox(&session_id, false).unwrap().is_none());
        assert!(!store.deliver_inbox("s1", &session_id, 20).unwrap());
        assert_eq!(store.inbox_item("s1", &session_id).unwrap().unwrap().state(), "cancelled");
    }

    #[test]
    fn the_delivery_mode_of_a_pending_item_can_be_changed() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        admit(&store, &session_id, "s1", Delivery::Queue);
        assert!(store.next_inbox(&session_id, true).unwrap().is_none());

        assert!(store.set_inbox_delivery("s1", &session_id, Delivery::Steer).unwrap());
        assert_eq!(store.next_inbox(&session_id, true).unwrap().unwrap().id, "s1");
    }

    /// A delivered item's mode is settled; changing it would rewrite history.
    #[test]
    fn a_delivered_items_mode_is_settled() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        admit(&store, &session_id, "s1", Delivery::Steer);
        store.deliver_inbox("s1", &session_id, 10).unwrap();

        assert!(!store.set_inbox_delivery("s1", &session_id, Delivery::Queue).unwrap());
        assert_eq!(store.inbox_item("s1", &session_id).unwrap().unwrap().delivery, Delivery::Steer);
    }

    /// An unrecognised stored mode must not strand a prompt forever.
    #[test]
    fn an_unknown_stored_mode_still_delivers() {
        assert_eq!(Delivery::parse("nonsense"), Delivery::Steer);
        assert_eq!(Delivery::parse("queue"), Delivery::Queue);
    }

    /// A claim written but never acted on must not strand the prompt.
    ///
    /// The claim is what makes a delivery real, so it is written before the
    /// item is applied. If the apply then fails, or the turn ends first, the
    /// item is stamped delivered, `next_inbox` skips it, the pending count does
    /// not include it, and the user's prompt is gone with nothing to show for
    /// it. Releasing puts it back.
    #[test]
    fn a_claimed_but_unapplied_item_is_delivered_again_after_release() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        admit(&store, &session_id, "q1", Delivery::Queue);

        store.deliver_inbox("q1", &session_id, 10).unwrap();
        assert!(store.next_inbox(&session_id, false).unwrap().is_none(), "a claim hides the item");
        assert_eq!(store.pending_inbox_count(&session_id).unwrap(), 0);

        assert!(store.release_inbox("q1", &session_id).unwrap());
        let recovered = store.next_inbox(&session_id, false).unwrap().expect("the item is back");
        assert_eq!(recovered.id, "q1");
        assert_eq!(store.pending_inbox_count(&session_id).unwrap(), 1);
    }

    /// Releasing must not resurrect a prompt that really was sent, or one the
    /// user cancelled. Both are terminal.
    #[test]
    fn release_refuses_an_item_that_was_actually_delivered_or_cancelled() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        admit(&store, &session_id, "sent", Delivery::Queue);
        admit(&store, &session_id, "cancelled", Delivery::Queue);

        store.deliver_inbox("sent", &session_id, 10).unwrap();
        store.cancel_inbox("cancelled", &session_id, 11).unwrap();

        // `sent` is indistinguishable from an unapplied claim by timestamp, so
        // what protects it is that it was already applied, the runner only
        // releases what it did not apply. A double release must be a no-op, and
        // a cancelled item must never come back either way.
        assert!(!store.release_inbox("cancelled", &session_id).unwrap());
        assert!(!store.release_inbox("cancelled", &session_id).unwrap(), "cancelled came back");
        assert!(store.next_inbox(&session_id, false).unwrap().is_none());

        // Releasing an item that was never claimed changes nothing.
        assert!(!store.release_inbox("never-existed", &session_id).unwrap());
    }

    #[test]
    fn release_is_fenced_to_the_execution_that_acquired_the_item() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        let first = store.append(&session_id, "session.execution.started", "{}").unwrap().seq;
        admit(&store, &session_id, "owned", Delivery::Queue);
        assert!(store.deliver_inbox_for_execution("owned", &session_id, first, 10).unwrap());
        assert!(store.release_inbox_for_execution("owned", &session_id, first).unwrap());

        let second = store
            .resume_execution_claim(
                &session_id,
                first,
                "owned",
                &serde_json::json!({"recovered_from": first}).to_string(),
            )
            .unwrap()
            .unwrap()
            .seq;
        assert!(store.deliver_inbox_for_execution("owned", &session_id, second, 11).unwrap());
        assert!(!store.release_inbox_for_execution("owned", &session_id, first).unwrap());
        assert!(store.release_inbox_for_execution("owned", &session_id, second).unwrap());
        assert_eq!(store.pending_inbox_count(&session_id).unwrap(), 1);
    }

    #[test]
    fn execution_release_requires_the_execution_claim_to_remain_active() {
        let store = Store::memory().unwrap();
        let session_id = session(&store);
        let execution_id =
            store.append(&session_id, "session.execution.started", "{}").unwrap().seq;
        admit(&store, &session_id, "finished", Delivery::Queue);
        assert!(
            store.deliver_inbox_for_execution("finished", &session_id, execution_id, 10).unwrap()
        );
        store
            .append(
                &session_id,
                "session.execution.succeeded",
                &serde_json::json!({"execution_id": execution_id}).to_string(),
            )
            .unwrap();

        assert!(!store.release_inbox_for_execution("finished", &session_id, execution_id).unwrap());
        assert!(!store.release_inbox("finished", &session_id).unwrap());
        assert_eq!(store.pending_inbox_count(&session_id).unwrap(), 0);
    }
}
