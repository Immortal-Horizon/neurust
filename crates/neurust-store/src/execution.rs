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

/// One unreleased claim: the session and how many executions it has entered.
///
/// The engine's type, because the engine asks for the claims.
pub use neurust_core::log::{EventLog, ExecutionClaim};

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
                "SELECT session_id, attempt FROM execution_claim ORDER BY claimed_at ASC",
            )?;
            let rows = statement.query_map([], |row| {
                Ok(ExecutionClaim { session_id: row.get(0)?, attempt: row.get(1)? })
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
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

#[cfg(test)]
mod tests {
    use super::*;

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
        for _ in 0..3 {
            store.append("ses_1", "session.execution.started", "{}").unwrap();
        }
        assert_eq!(store.execution_claim_attempt("ses_1").unwrap(), Some(3));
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
        assert_eq!(claims, vec![ExecutionClaim { session_id: "ses_1".into(), attempt: 1 }]);
    }
}
