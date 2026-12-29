//! The execution claim, a crash marker, not a liveness signal.
//!
//! A row exists while an execution is in flight and no terminal event has been
//! recorded for it. It is written and released by the projector, inside the same
//! transaction as `session.execution.started` and its terminal event, so a claim
//! can never disagree with the log.
//!
//! Nothing here writes: there is no `insert_execution_claim`. A hand-written
//! claim could outlive the event that justified it, and recovery would resume a
//! session that was never interrupted.

use crate::store::{Result, Store};
use rusqlite::OptionalExtension;

fn append_recovery_event(
    connection: &rusqlite::Connection,
    session_id: &str,
    kind: &str,
    payload: &str,
) -> rusqlite::Result<neurust_core::log::Event> {
    let seq: i64 = connection.query_row(
        "INSERT INTO event_sequence (aggregate_id, seq) VALUES (?1, 1)
         ON CONFLICT(aggregate_id) DO UPDATE SET seq = seq + 1
         RETURNING seq",
        [session_id],
        |row| row.get(0),
    )?;
    let id = format!("evt_{session_id}_{seq}");
    let created_at = crate::store::now_ms();
    connection.execute(
        "INSERT INTO event (id, aggregate_id, seq, type, payload, created_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        rusqlite::params![id, session_id, seq, kind, payload, created_at],
    )?;
    if let Some(projection) = neurust_core::log::project(session_id, seq, kind, payload)
        .map_err(|error| rusqlite::Error::ToSqlConversionFailure(Box::new(error)))?
    {
        crate::project::write_projection(connection, &projection)?;
    }
    Ok(neurust_core::log::Event {
        id,
        aggregate_id: session_id.to_owned(),
        seq,
        kind: kind.to_owned(),
        payload: payload.to_owned(),
        created_at,
    })
}

/// One unreleased claim: the session and how many executions it has entered.
///
/// The engine's type, because the engine asks for the claims.
pub use neurust_core::log::{EventLog, ExecutionClaim};

/// Inputs required to transfer a pending scheduled execution recovery claim.
pub struct ScheduledExecutionRecovery<'a> {
    pub session_id: &'a str,
    pub lease_seconds: i64,
    pub now: i64,
    pub expected_execution_id: i64,
    pub pending_input_id: &'a str,
    pub payload: &'a str,
}

impl Store {
    /// Unreleased claims, oldest first.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn execution_claims(&self) -> Result<Vec<ExecutionClaim>> {
        self.exec(|connection| {
            let mut statement = connection.prepare(
                "SELECT session_id, execution_id, claimed_at, attempt
                 FROM execution_claim ORDER BY claimed_at ASC",
            )?;
            let rows = statement.query_map([], |row| {
                Ok(ExecutionClaim {
                    session_id: row.get(0)?,
                    execution_id: row.get(1)?,
                    started_at: row.get(2)?,
                    attempt: row.get(3)?,
                })
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Starts a recovery attempt only if the expected claim and pending inbox
    /// item still match. The start event and claim replacement are one SQLite
    /// transaction, so a crash leaves either the previous candidate or the new
    /// candidate visible to the next host.
    pub fn resume_execution_claim(
        &self,
        session_id: &str,
        expected_execution_id: i64,
        pending_input_id: &str,
        payload: &str,
    ) -> Result<Option<neurust_core::log::Event>> {
        let session_id = session_id.to_owned();
        let pending_input_id = pending_input_id.to_owned();
        let payload = payload.to_owned();
        self.transaction(move |connection| {
            resume_execution_claim_in_transaction(
                connection,
                &session_id,
                expected_execution_id,
                &pending_input_id,
                &payload,
            )
        })
    }

    /// Transfers a scheduled execution claim only while the scheduler lease,
    /// linked session, execution claim, and pending input still belong to the
    /// same worker. The scheduler fence and Neurust recovery handoff are
    /// checked and committed in one SQLite transaction.
    pub fn resume_scheduled_execution_claim(
        &self,
        task_claim: &crate::scheduled_tasks::Claim,
        recovery: ScheduledExecutionRecovery<'_>,
    ) -> Result<Option<neurust_core::log::Event>> {
        if recovery.lease_seconds <= 0 {
            return Err(rusqlite::Error::InvalidParameterName(
                "a positive lease is required".to_owned(),
            )
            .into());
        }
        let fence =
            i64::try_from(task_claim.fence).map_err(|_| crate::Error::Value { column: "fence" })?;
        let run_id = task_claim.run.id.clone();
        let owner = task_claim.owner.clone();
        let session_id = recovery.session_id.to_owned();
        let pending_input_id = recovery.pending_input_id.to_owned();
        let payload = recovery.payload.to_owned();
        if pending_input_id != format!("inbox_{run_id}") {
            return Ok(None);
        }
        let expected_execution_id = recovery.expected_execution_id;
        let expired_before =
            recovery.now.saturating_sub(recovery.lease_seconds.saturating_mul(1000));
        self.transaction(move |connection| {
            let owns_live_run: bool = connection.query_row(
                "SELECT EXISTS(
                    SELECT 1 FROM scheduled_task_run
                    WHERE id = ?1 AND state = 'running' AND claim_owner = ?2
                      AND fence = ?3 AND session_id = ?4 AND claimed_at > ?5
                )",
                rusqlite::params![run_id, owner, fence, session_id, expired_before],
                |row| row.get(0),
            )?;
            if !owns_live_run {
                return Ok(None);
            }
            resume_execution_claim_in_transaction(
                connection,
                &session_id,
                expected_execution_id,
                &pending_input_id,
                &payload,
            )
        })
    }

    /// Resolves a recovery candidate as abandoned only while its execution
    /// claim still matches. The terminal fact and claim release are atomic.
    pub fn abandon_execution_claim(
        &self,
        session_id: &str,
        expected_execution_id: i64,
        undelivered_payload: &str,
        delivered_payload: &str,
    ) -> Result<Option<neurust_core::log::Event>> {
        let session_id = session_id.to_owned();
        let undelivered_payload = undelivered_payload.to_owned();
        let delivered_payload = delivered_payload.to_owned();
        self.transaction(move |connection| {
            let claim: Option<(i64, i64)> = connection
                .query_row(
                    "SELECT execution_id, claimed_at FROM execution_claim WHERE session_id = ?1",
                    [&session_id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            let Some((current_execution_id, started_at)) = claim else { return Ok(None) };
            if current_execution_id != expected_execution_id {
                return Ok(None);
            }
            let delivered: bool = connection.query_row(
                "SELECT EXISTS(
                    SELECT 1 FROM session_inbox
                    WHERE session_id = ?1 AND (
                        execution_id = ?2 OR
                        (execution_id IS NULL AND delivered_at >= ?3)
                    )
                )",
                rusqlite::params![session_id, expected_execution_id, started_at],
                |row| row.get(0),
            )?;
            let payload = if delivered { &delivered_payload } else { &undelivered_payload };
            append_recovery_event(connection, &session_id, "session.execution.failed", payload)
                .map(Some)
        })
    }

    /// True when an execution is in flight for this session.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn has_execution_claim(&self, session_id: &str) -> Result<bool> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT 1 FROM execution_claim WHERE session_id = ?1",
                    [&session_id],
                    |_| Ok(()),
                )
                .map(|()| true)
                .or_else(|err| match err {
                    rusqlite::Error::QueryReturnedNoRows => Ok(false),
                    other => Err(other),
                })
        })
    }

    /// The attempt number of the session's current execution claim.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn execution_claim_attempt(&self, session_id: &str) -> Result<Option<i32>> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT attempt FROM execution_claim WHERE session_id = ?1",
                    [&session_id],
                    |row| row.get(0),
                )
                .optional()
        })
    }
}

fn resume_execution_claim_in_transaction(
    connection: &rusqlite::Connection,
    session_id: &str,
    expected_execution_id: i64,
    pending_input_id: &str,
    payload: &str,
) -> rusqlite::Result<Option<neurust_core::log::Event>> {
    let claim = connection
        .query_row(
            "SELECT execution_id, claimed_at FROM execution_claim WHERE session_id = ?1",
            [session_id],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
        )
        .optional()?;
    let Some((current_execution_id, started_at)) = claim else { return Ok(None) };
    if current_execution_id != expected_execution_id {
        return Ok(None);
    }
    let pending: bool = connection.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM session_inbox
            WHERE id = ?1 AND session_id = ?2
              AND delivered_at IS NULL AND cancelled_at IS NULL
        )",
        rusqlite::params![pending_input_id, session_id],
        |row| row.get(0),
    )?;
    let delivered: bool = connection.query_row(
        "SELECT EXISTS(
            SELECT 1 FROM session_inbox
            WHERE session_id = ?1 AND (
                execution_id = ?2 OR
                (execution_id IS NULL AND delivered_at >= ?3)
            )
        )",
        rusqlite::params![session_id, expected_execution_id, started_at],
        |row| row.get(0),
    )?;
    if !pending || delivered {
        return Ok(None);
    }
    append_recovery_event(connection, session_id, "session.execution.started", payload).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine_error(err: impl std::fmt::Display) -> neurust_core::Error {
        neurust_core::Error::Storage(err.to_string())
    }

    struct ShortPageLog(Store);

    impl EventLog for ShortPageLog {
        fn append(
            &self,
            session_id: &str,
            kind: &str,
            payload: &str,
        ) -> neurust_core::Result<neurust_core::log::Event> {
            self.0.append(session_id, kind, payload).map_err(engine_error)
        }

        fn read_after(
            &self,
            session_id: &str,
            after: i64,
            limit: usize,
        ) -> neurust_core::Result<neurust_core::log::EventPage> {
            self.0.events_after(session_id, after, limit.min(7)).map_err(engine_error)
        }

        fn cursor(&self, session_id: &str) -> neurust_core::Result<i64> {
            self.0.event_cursor(session_id).map_err(engine_error)
        }

        fn count_of_kind(&self, session_id: &str, kind: &str) -> neurust_core::Result<i64> {
            self.0.count_events_of_kind(session_id, kind).map_err(engine_error)
        }

        fn count(&self, kind: Option<&str>) -> neurust_core::Result<u64> {
            self.0.count_events(kind).map_err(engine_error)
        }

        fn rebuild(&self, session_id: &str) -> neurust_core::Result<usize> {
            self.0.rebuild_projection(session_id).map_err(engine_error)
        }

        fn revert_count(&self, session_id: &str) -> neurust_core::Result<usize> {
            self.0.revert_count(session_id).map_err(engine_error)
        }

        fn anything_said_since_last_revert(&self, session_id: &str) -> neurust_core::Result<bool> {
            self.0.anything_said_since_last_revert(session_id).map_err(engine_error)
        }

        fn undoable_revert(
            &self,
            session_id: &str,
        ) -> neurust_core::Result<Option<neurust_core::log::UndoableRevert>> {
            self.0.undoable_revert(session_id).map_err(engine_error)
        }

        fn execution_claims(&self) -> neurust_core::Result<Vec<ExecutionClaim>> {
            self.0.execution_claims().map_err(engine_error)
        }
    }

    fn seeded() -> Store {
        let store = crate::store::Store::memory().unwrap();
        store
            .exec(|connection| {
                connection.execute(
                    "INSERT INTO project (id, directory, created_at) VALUES ('prj_1', '/w', 0)",
                    [],
                )?;
                for id in ["ses_1", "ses_2"] {
                    connection.execute(
                        "INSERT INTO session (id, project_id, created_at, updated_at)
                         VALUES (?1, 'prj_1', 0, 0)",
                        [id],
                    )?;
                }
                Ok(())
            })
            .unwrap();
        store
    }

    #[test]
    fn scheduled_recovery_transfer_requires_the_live_scheduler_fence_atomically() {
        use crate::scheduled_tasks::{Definition, Run, RunState};

        let store = seeded();
        store
            .activate_task_generation(
                1,
                vec![Definition {
                    id: "task".into(),
                    enabled: true,
                    config_json: "{}".into(),
                    next_fire_utc: None,
                }],
                1,
            )
            .unwrap();
        store
            .record_task_occurrence(
                Run {
                    id: "run_1".into(),
                    task_id: "task".into(),
                    generation: 1,
                    occurrence_utc: 1,
                    state: RunState::Queued,
                    created_at: 1,
                    session_id: None,
                    effective_policy_json: None,
                    error: None,
                },
                None,
            )
            .unwrap();
        let first = store.claim_task_run("run_1", "worker-a", 100_000, 30).unwrap().unwrap();
        assert!(store.set_task_run_session(&first, "ses_1", "{}", 100_001, 30).unwrap());
        let previous_execution =
            store.append("ses_1", "session.execution.started", "{}").unwrap().seq;
        store
            .admit_inbox(
                "inbox_run_1",
                "ses_1",
                "prompt",
                "{}",
                None,
                neurust_core::log::Delivery::Queue,
                100_002,
            )
            .unwrap();

        assert!(
            store
                .resume_scheduled_execution_claim(
                    &first,
                    ScheduledExecutionRecovery {
                        session_id: "ses_1",
                        lease_seconds: 30,
                        now: 130_000,
                        expected_execution_id: previous_execution,
                        pending_input_id: "inbox_run_1",
                        payload: &serde_json::json!({"recovered_from": previous_execution})
                            .to_string(),
                    },
                )
                .unwrap()
                .is_none(),
            "an expired scheduler lease must not transfer Neurust's claim"
        );

        let replacement = store.claim_task_run("run_1", "worker-b", 130_000, 30).unwrap().unwrap();
        assert!(
            store
                .resume_scheduled_execution_claim(
                    &first,
                    ScheduledExecutionRecovery {
                        session_id: "ses_1",
                        lease_seconds: 30,
                        now: 130_001,
                        expected_execution_id: previous_execution,
                        pending_input_id: "inbox_run_1",
                        payload: &serde_json::json!({"recovered_from": previous_execution})
                            .to_string(),
                    },
                )
                .unwrap()
                .is_none(),
            "the old scheduler fence must not transfer the execution claim"
        );
        let resumed = store
            .resume_scheduled_execution_claim(
                &replacement,
                ScheduledExecutionRecovery {
                    session_id: "ses_1",
                    lease_seconds: 30,
                    now: 130_001,
                    expected_execution_id: previous_execution,
                    pending_input_id: "inbox_run_1",
                    payload: &serde_json::json!({"recovered_from": previous_execution}).to_string(),
                },
            )
            .unwrap()
            .expect("the current scheduler owner can resume the undelivered input");
        assert!(
            !store
                .deliver_inbox_for_execution("inbox_run_1", "ses_1", previous_execution, 130_002)
                .unwrap()
        );
        assert!(
            store
                .deliver_inbox_for_execution("inbox_run_1", "ses_1", resumed.seq, 130_002)
                .unwrap()
        );
    }

    /// A claim is created by publishing `execution.started`, not by calling a
    /// store method. That is the invariant that keeps the two in step.
    #[test]
    fn the_claim_follows_the_log() {
        let store = seeded();
        assert!(!store.has_execution_claim("ses_1").unwrap());

        store.append("ses_1", "session.execution.started", "{}").unwrap();
        assert!(store.has_execution_claim("ses_1").unwrap());
        assert_eq!(store.execution_claim_attempt("ses_1").unwrap(), Some(1));

        store.append("ses_1", "session.execution.succeeded", "{}").unwrap();
        assert!(!store.has_execution_claim("ses_1").unwrap());
    }

    /// Each execution bumps the counter; recovery uses it to bound its retries.
    #[test]
    fn the_attempt_counter_climbs_per_execution() {
        let store = seeded();
        let mut execution_id =
            store.append("ses_1", "session.execution.started", "{}").unwrap().seq;
        for index in 0..2 {
            let input_id = format!("inbox-{index}");
            store
                .admit_inbox(
                    &input_id,
                    "ses_1",
                    "prompt",
                    "{}",
                    None,
                    neurust_core::log::Delivery::Queue,
                    index,
                )
                .unwrap();
            execution_id = store
                .resume_execution_claim(
                    "ses_1",
                    execution_id,
                    &input_id,
                    &serde_json::json!({"recovered_from": execution_id}).to_string(),
                )
                .unwrap()
                .expect("matching pending work can be resumed")
                .seq;
        }
        assert_eq!(store.execution_claim_attempt("ses_1").unwrap(), Some(3));
    }

    #[test]
    fn an_ordinary_start_cannot_replace_an_unresolved_claim() {
        let store = seeded();
        let first = store.append("ses_1", "session.execution.started", "{}").unwrap();
        assert!(store.append("ses_1", "session.execution.started", "{}").is_err());
        let claims = store.execution_claims().unwrap();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].execution_id, first.seq);
    }

    #[test]
    fn projection_rebuild_preserves_an_unresolved_execution_claim() {
        let store = seeded();
        let started = store.append("ses_1", "session.execution.started", "{}").unwrap();

        store.rebuild_projection("ses_1").unwrap();

        let claims = store.execution_claims().unwrap();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].execution_id, started.seq);
    }

    /// A shutdown interrupt is the one terminal event that keeps the claim: it
    /// is the evidence recovery needs.
    #[test]
    fn a_shutdown_interrupt_preserves_the_claim() {
        let store = seeded();
        store.append("ses_1", "session.execution.started", "{}").unwrap();
        store
            .append_event_and_project(
                "ses_1",
                "session.execution.interrupted",
                r#"{"cause":"shutdown"}"#,
            )
            .unwrap();
        assert!(store.has_execution_claim("ses_1").unwrap());
    }

    /// A user interrupt finishes the execution, so the claim is discharged.
    #[test]
    fn a_user_interrupt_releases_the_claim() {
        let store = seeded();
        store.append("ses_1", "session.execution.started", "{}").unwrap();
        store
            .append_event_and_project(
                "ses_1",
                "session.execution.interrupted",
                r#"{"cause":"user"}"#,
            )
            .unwrap();
        assert!(!store.has_execution_claim("ses_1").unwrap());
    }

    /// Host acknowledgement does not discharge the claim. The host must keep
    /// recovery discoverable until it records a terminal result or abandons it.
    #[test]
    fn recovery_acknowledgement_keeps_the_claim_until_a_terminal_decision() {
        let store = seeded();
        store.append("ses_1", "session.execution.started", "{}").unwrap();
        store.append("ses_1", "session.execution.recovered", "{}").unwrap();
        assert!(store.has_execution_claim("ses_1").unwrap());

        store
            .append(
                "ses_1",
                "session.execution.failed",
                r#"{"execution_id":1,"outcome":"unknown"}"#,
            )
            .unwrap();
        assert!(!store.has_execution_claim("ses_1").unwrap());
    }

    #[test]
    fn claims_are_scoped_to_their_session() {
        let store = seeded();
        store.append("ses_1", "session.execution.started", "{}").unwrap();
        let claims = store.execution_claims().unwrap();
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].session_id, "ses_1");
        assert_eq!(claims[0].execution_id, 1);
        assert_eq!(claims[0].attempt, 1);
    }

    #[test]
    fn recovery_handoff_is_atomic_and_fences_the_previous_actor() {
        let store = seeded();
        let first = store.append("ses_1", "session.execution.started", "{}").unwrap().seq;
        store
            .admit_inbox(
                "inb_pending",
                "ses_1",
                "prompt",
                r#"{"text":"resume me"}"#,
                None,
                neurust_core::log::Delivery::Steer,
                1,
            )
            .unwrap();

        let resumed = store
            .resume_execution_claim(
                "ses_1",
                first,
                "inb_pending",
                &serde_json::json!({"recovered_from": first}).to_string(),
            )
            .unwrap()
            .expect("current candidate transfers ownership");
        assert!(resumed.seq > first);
        assert_eq!(store.execution_claims().unwrap()[0].execution_id, resumed.seq);
        assert!(!store.deliver_inbox_for_execution("inb_pending", "ses_1", first, 2).unwrap());
        assert!(store.deliver_inbox_for_execution("inb_pending", "ses_1", resumed.seq, 3).unwrap());
        assert!(store.abandon_execution_claim("ses_1", first, "{}", "{}").unwrap().is_none());

        let terminal = store
            .abandon_execution_claim(
                "ses_1",
                resumed.seq,
                r#"{"execution_id":2,"outcome":"failed"}"#,
                r#"{"execution_id":2,"outcome":"unknown"}"#,
            )
            .unwrap()
            .expect("current execution can be abandoned");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&terminal.payload).unwrap()["outcome"],
            "unknown"
        );
        assert!(store.execution_claims().unwrap().is_empty());
    }

    #[test]
    fn recovery_handoff_refuses_input_delivered_by_the_current_execution() {
        let store = seeded();
        let execution_id = store.append("ses_1", "session.execution.started", "{}").unwrap().seq;
        store
            .admit_inbox(
                "inb_delivered",
                "ses_1",
                "prompt",
                r#"{"text":"do not replay"}"#,
                None,
                neurust_core::log::Delivery::Steer,
                1,
            )
            .unwrap();
        assert!(
            store.deliver_inbox_for_execution("inb_delivered", "ses_1", execution_id, 2).unwrap()
        );
        store
            .admit_inbox(
                "inb_next",
                "ses_1",
                "prompt",
                r#"{"text":"next input"}"#,
                None,
                neurust_core::log::Delivery::Queue,
                3,
            )
            .unwrap();

        assert!(
            store
                .resume_execution_claim(
                    "ses_1",
                    execution_id,
                    "inb_next",
                    r#"{"recovered_from":1}"#,
                )
                .unwrap()
                .is_none()
        );
        assert_eq!(store.execution_claims().unwrap()[0].execution_id, execution_id);
    }

    #[test]
    fn recovery_handoff_serializes_against_delivery() {
        let store = std::sync::Arc::new(seeded());
        let execution_id = store.append("ses_1", "session.execution.started", "{}").unwrap().seq;
        store
            .admit_inbox(
                "inb_race",
                "ses_1",
                "prompt",
                r#"{"text":"only one owner may deliver"}"#,
                None,
                neurust_core::log::Delivery::Steer,
                1,
            )
            .unwrap();

        let barrier = std::sync::Arc::new(std::sync::Barrier::new(3));
        let delivered = std::thread::scope(|scope| {
            let deliver_store = std::sync::Arc::clone(&store);
            let deliver_barrier = std::sync::Arc::clone(&barrier);
            let deliver = scope.spawn(move || {
                deliver_barrier.wait();
                deliver_store
                    .deliver_inbox_for_execution("inb_race", "ses_1", execution_id, 2)
                    .unwrap()
            });

            let resume_store = std::sync::Arc::clone(&store);
            let resume_barrier = std::sync::Arc::clone(&barrier);
            let resume = scope.spawn(move || {
                resume_barrier.wait();
                resume_store
                    .resume_execution_claim(
                        "ses_1",
                        execution_id,
                        "inb_race",
                        &serde_json::json!({"recovered_from": execution_id}).to_string(),
                    )
                    .unwrap()
            });

            barrier.wait();
            (deliver.join().unwrap(), resume.join().unwrap())
        });

        assert_ne!(delivered.0, delivered.1.is_some());
        let claim = store.execution_claims().unwrap().pop().unwrap();
        let inbox = store.inbox_item("inb_race", "ses_1").unwrap().unwrap();
        if let Some(resumed) = delivered.1 {
            assert_eq!(claim.execution_id, resumed.seq);
            assert!(inbox.is_pending());
            assert_eq!(inbox.execution_id, None);
        } else {
            assert_eq!(claim.execution_id, execution_id);
            assert_eq!(inbox.execution_id, Some(execution_id));
        }
    }

    #[test]
    fn lifecycle_lookups_drain_exact_boundary_and_short_custom_pages() {
        for event_count in [1000, 1001, 4097, 5200] {
            let store = seeded();
            for index in 0..event_count {
                let kind = if index == event_count - 1 {
                    "session.execution.started"
                } else {
                    "test.noop"
                };
                store.append("ses_1", kind, "{}").unwrap();
            }
            let log = ShortPageLog(store);
            let latest = log.latest_execution_event("ses_1").unwrap().unwrap();
            assert_eq!(latest.seq, event_count as i64);
            assert_eq!(latest.kind, "session.execution.started");
            assert_eq!(
                log.execution_claims().unwrap()[0].execution_id,
                latest.seq,
                "the current claim stays authoritative after earlier history pages",
            );
        }

        let store = seeded();
        let start = store.append("ses_1", "session.execution.started", "{}").unwrap();
        for _ in 0..1200 {
            store.append("ses_1", "test.noop", "{}").unwrap();
        }
        store
            .append(
                "ses_1",
                "session.execution.succeeded",
                &serde_json::json!({"execution_id": start.seq}).to_string(),
            )
            .unwrap();
        let terminal =
            ShortPageLog(store).execution_terminal_event("ses_1", start.seq).unwrap().unwrap();
        assert_eq!(terminal.kind, "session.execution.succeeded");
    }
}
