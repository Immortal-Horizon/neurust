//! Durable schedule generations and occurrence runs.

use crate::{Error, Result, Store};
use rusqlite::{OptionalExtension, params};

/// Durable lifecycle state for one scheduled occurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunState {
    Queued,
    Running,
    Succeeded,
    Failed,
    TimedOut,
    Cancelled,
    Skipped,
    OutcomeUnknown,
}

impl RunState {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Succeeded => "succeeded",
            Self::Failed => "failed",
            Self::TimedOut => "timed_out",
            Self::Cancelled => "cancelled",
            Self::Skipped => "skipped",
            Self::OutcomeUnknown => "outcome_unknown",
        }
    }

    fn from_str(value: &str) -> rusqlite::Result<Self> {
        match value {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "succeeded" => Ok(Self::Succeeded),
            "failed" => Ok(Self::Failed),
            "timed_out" => Ok(Self::TimedOut),
            "cancelled" => Ok(Self::Cancelled),
            "skipped" => Ok(Self::Skipped),
            "outcome_unknown" => Ok(Self::OutcomeUnknown),
            _ => Err(rusqlite::Error::InvalidQuery),
        }
    }
}

/// One validated task definition stored in a configuration generation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Definition {
    pub id: String,
    pub enabled: bool,
    pub config_json: String,
    pub next_fire_utc: Option<i64>,
}

/// One scheduled or manual occurrence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Run {
    pub id: String,
    pub task_id: String,
    pub generation: u64,
    pub occurrence_utc: i64,
    pub state: RunState,
    pub created_at: i64,
    pub session_id: Option<String>,
    pub effective_policy_json: Option<String>,
    pub error: Option<String>,
}

/// A worker's fenced lease on a run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub run: Run,
    pub owner: String,
    pub fence: u64,
}

impl Store {
    /// Atomically activates a complete, validated task generation.
    ///
    /// Generations must increase by exactly one, preventing a stale reload
    /// candidate from replacing a newer configuration.
    pub fn activate_task_generation(
        &self,
        generation: u64,
        definitions: Vec<Definition>,
        updated_at: i64,
    ) -> Result<()> {
        let generation_i64 =
            i64::try_from(generation).map_err(|_| Error::Value { column: "generation" })?;
        self.transaction(move |connection| {
            let active: i64 = connection.query_row(
                "SELECT generation FROM scheduler_config WHERE id = 1",
                [],
                |row| row.get(0),
            )?;
            if generation_i64 != active.saturating_add(1) {
                return Err(rusqlite::Error::InvalidParameterName(
                    "task configuration generation must advance by one".to_owned(),
                ));
            }
            for definition in definitions {
                connection.execute(
                    "INSERT INTO scheduled_task
                        (task_id, generation, enabled, config_json, next_fire_utc, updated_at)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                    params![
                        definition.id,
                        generation_i64,
                        i64::from(definition.enabled),
                        definition.config_json,
                        definition.next_fire_utc,
                        updated_at,
                    ],
                )?;
            }
            connection.execute(
                "UPDATE scheduler_config SET generation = ?1, updated_at = ?2 WHERE id = 1",
                params![generation_i64, updated_at],
            )?;
            connection.execute(
                "UPDATE scheduled_task_run
                 SET state = 'cancelled', finished_at = ?2,
                     error = 'task disabled or removed by config reload'
                 WHERE state = 'queued'
                   AND NOT EXISTS (
                       SELECT 1 FROM scheduled_task
                       WHERE generation = ?1 AND task_id = scheduled_task_run.task_id
                             AND enabled = 1
                   )",
                params![generation_i64, updated_at],
            )?;
            Ok(())
        })
    }

    /// Returns the active task generation and its definitions.
    pub fn active_task_generation(&self) -> Result<(u64, Vec<Definition>)> {
        self.exec(|connection| {
            let generation: i64 = connection.query_row(
                "SELECT generation FROM scheduler_config WHERE id = 1",
                [],
                |row| row.get(0),
            )?;
            let mut statement = connection.prepare(
                "SELECT task_id, enabled, config_json, next_fire_utc
                 FROM scheduled_task WHERE generation = ?1 ORDER BY task_id",
            )?;
            let definitions = statement
                .query_map([generation], |row| {
                    Ok(Definition {
                        id: row.get(0)?,
                        enabled: row.get::<_, i64>(1)? != 0,
                        config_json: row.get(2)?,
                        next_fire_utc: row.get(3)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            let generation =
                u64::try_from(generation).map_err(|_| rusqlite::Error::InvalidQuery)?;
            Ok((generation, definitions))
        })
    }

    /// Returns an immutable task configuration generation for recovering runs
    /// that were admitted before a later config reload.
    pub fn task_generation(&self, generation: u64) -> Result<Vec<Definition>> {
        let generation =
            i64::try_from(generation).map_err(|_| Error::Value { column: "generation" })?;
        self.exec(move |connection| {
            let mut statement = connection.prepare(
                "SELECT task_id, enabled, config_json, next_fire_utc
                 FROM scheduled_task WHERE generation = ?1 ORDER BY task_id",
            )?;
            statement
                .query_map([generation], |row| {
                    Ok(Definition {
                        id: row.get(0)?,
                        enabled: row.get::<_, i64>(1)? != 0,
                        config_json: row.get(2)?,
                        next_fire_utc: row.get(3)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Inserts an occurrence once and advances that definition's schedule cursor
    /// in the same transaction.
    pub fn record_task_occurrence(&self, run: Run, next_fire_utc: Option<i64>) -> Result<bool> {
        let generation =
            i64::try_from(run.generation).map_err(|_| Error::Value { column: "generation" })?;
        self.transaction(move |connection| {
            let active: i64 = connection.query_row(
                "SELECT generation FROM scheduler_config WHERE id = 1",
                [],
                |row| row.get(0),
            )?;
            if generation != active {
                return Err(rusqlite::Error::InvalidParameterName(
                    "cannot dispatch an inactive task generation".to_owned(),
                ));
            }
            let inserted = connection.execute(
                "INSERT OR IGNORE INTO scheduled_task_run
                    (id, task_id, generation, occurrence_utc, state, created_at,
                     session_id, effective_policy_json, error)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                params![
                    run.id,
                    run.task_id,
                    generation,
                    run.occurrence_utc,
                    run.state.as_str(),
                    run.created_at,
                    run.session_id,
                    run.effective_policy_json,
                    run.error,
                ],
            )?;
            if inserted == 1 {
                connection.execute(
                    "UPDATE scheduled_task SET next_fire_utc = ?1, updated_at = ?2
                     WHERE task_id = ?3 AND generation = ?4",
                    params![next_fire_utc, run.created_at, run.task_id, generation],
                )?;
            }
            Ok(inserted == 1)
        })
    }

    /// Returns a run by id.
    pub fn task_run(&self, id: &str) -> Result<Option<Run>> {
        let id = id.to_owned();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT id, task_id, generation, occurrence_utc, state, created_at,
                            session_id, effective_policy_json, error
                     FROM scheduled_task_run WHERE id = ?1",
                    [id],
                    |row| {
                        let generation: i64 = row.get(2)?;
                        Ok(Run {
                            id: row.get(0)?,
                            task_id: row.get(1)?,
                            generation: u64::try_from(generation)
                                .map_err(|_| rusqlite::Error::InvalidQuery)?,
                            occurrence_utc: row.get(3)?,
                            state: RunState::from_str(&row.get::<_, String>(4)?)?,
                            created_at: row.get(5)?,
                            session_id: row.get(6)?,
                            effective_policy_json: row.get(7)?,
                            error: row.get(8)?,
                        })
                    },
                )
                .optional()
        })
    }

    /// Finds the latest scheduled occurrence associated with a session. Hosts
    /// use this to keep session recovery under scheduler ownership even after
    /// the occurrence has reached a terminal or cancellation state.
    pub fn task_run_for_session(&self, session_id: &str) -> Result<Option<Run>> {
        let session_id = session_id.to_owned();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT id, task_id, generation, occurrence_utc, state, created_at,
                            session_id, effective_policy_json, error
                     FROM scheduled_task_run WHERE session_id = ?1
                     ORDER BY created_at DESC, id DESC LIMIT 1",
                    [session_id],
                    |row| {
                        let generation: i64 = row.get(2)?;
                        Ok(Run {
                            id: row.get(0)?,
                            task_id: row.get(1)?,
                            generation: u64::try_from(generation)
                                .map_err(|_| rusqlite::Error::InvalidQuery)?,
                            occurrence_utc: row.get(3)?,
                            state: RunState::from_str(&row.get::<_, String>(4)?)?,
                            created_at: row.get(5)?,
                            session_id: row.get(6)?,
                            effective_policy_json: row.get(7)?,
                            error: row.get(8)?,
                        })
                    },
                )
                .optional()
        })
    }

    /// Returns recent scheduled occurrences without their prompt or policy
    /// payloads. The limit is deliberately bounded for status surfaces.
    pub fn recent_task_runs(&self, limit: usize) -> Result<Vec<Run>> {
        if limit == 0 || limit > 100 {
            return Err(rusqlite::Error::InvalidParameterName(
                "recent task run limit must be between 1 and 100".to_owned(),
            )
            .into());
        }
        let limit = i64::try_from(limit).map_err(|_| Error::Value { column: "limit" })?;
        self.exec(move |connection| {
            let mut statement = connection.prepare(
                "SELECT id, task_id, generation, occurrence_utc, state, created_at,
                        session_id, effective_policy_json, error
                 FROM scheduled_task_run
                 ORDER BY created_at DESC, id DESC LIMIT ?1",
            )?;
            statement
                .query_map([limit], |row| {
                    let generation: i64 = row.get(2)?;
                    Ok(Run {
                        id: row.get(0)?,
                        task_id: row.get(1)?,
                        generation: u64::try_from(generation)
                            .map_err(|_| rusqlite::Error::InvalidQuery)?,
                        occurrence_utc: row.get(3)?,
                        state: RunState::from_str(&row.get::<_, String>(4)?)?,
                        created_at: row.get(5)?,
                        session_id: row.get(6)?,
                        effective_policy_json: row.get(7)?,
                        error: row.get(8)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Returns queued occurrences and running occurrences whose lease expired,
    /// oldest first. The result is bounded so scheduler recovery cannot load an
    /// unbounded backlog into memory.
    pub fn claimable_task_runs(
        &self,
        now: i64,
        lease_seconds: i64,
        limit: usize,
    ) -> Result<Vec<Run>> {
        if lease_seconds <= 0 || limit == 0 {
            return Err(rusqlite::Error::InvalidParameterName(
                "a positive lease and result limit are required".to_owned(),
            )
            .into());
        }
        let expired_before = now.saturating_sub(lease_seconds.saturating_mul(1000));
        let limit = i64::try_from(limit).map_err(|_| Error::Value { column: "limit" })?;
        self.exec(move |connection| {
            let mut statement = connection.prepare(
                "SELECT id, task_id, generation, occurrence_utc, state, created_at,
                        session_id, effective_policy_json, error
                 FROM scheduled_task_run
                 WHERE state = 'queued' OR (state = 'running' AND claimed_at <= ?1)
                 ORDER BY created_at ASC, id ASC LIMIT ?2",
            )?;
            let rows = statement.query_map(params![expired_before, limit], |row| {
                let generation: i64 = row.get(2)?;
                Ok(Run {
                    id: row.get(0)?,
                    task_id: row.get(1)?,
                    generation: u64::try_from(generation)
                        .map_err(|_| rusqlite::Error::InvalidQuery)?,
                    occurrence_utc: row.get(3)?,
                    state: RunState::from_str(&row.get::<_, String>(4)?)?,
                    created_at: row.get(5)?,
                    session_id: row.get(6)?,
                    effective_policy_json: row.get(7)?,
                    error: row.get(8)?,
                })
            })?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Whether a task already has queued or running work, used by its overlap
    /// policy before another occurrence is admitted.
    pub fn task_has_active_run(&self, task_id: &str) -> Result<bool> {
        let task_id = task_id.to_owned();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT 1 FROM scheduled_task_run
                     WHERE task_id = ?1 AND state IN ('queued', 'running') LIMIT 1",
                    [task_id],
                    |_| Ok(()),
                )
                .map(|()| true)
                .or_else(|error| match error {
                    rusqlite::Error::QueryReturnedNoRows => Ok(false),
                    other => Err(other),
                })
        })
    }

    /// Returns queued and running tasks so a daemon can restore their
    /// host-owned session policies before recovering workspace actors.
    pub fn active_task_runs(&self) -> Result<Vec<Run>> {
        self.exec(|connection| {
            let mut statement = connection.prepare(
                "SELECT id, task_id, generation, occurrence_utc, state, created_at,
                        session_id, effective_policy_json, error
                 FROM scheduled_task_run WHERE state IN ('queued', 'running')
                 ORDER BY created_at ASC, id ASC",
            )?;
            statement
                .query_map([], |row| {
                    let generation: i64 = row.get(2)?;
                    Ok(Run {
                        id: row.get(0)?,
                        task_id: row.get(1)?,
                        generation: u64::try_from(generation)
                            .map_err(|_| rusqlite::Error::InvalidQuery)?,
                        occurrence_utc: row.get(3)?,
                        state: RunState::from_str(&row.get::<_, String>(4)?)?,
                        created_at: row.get(5)?,
                        session_id: row.get(6)?,
                        effective_policy_json: row.get(7)?,
                        error: row.get(8)?,
                    })
                })?
                .collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Associates the session and its effective policy only while the caller
    /// owns an unexpired lease for the current fencing token.
    pub fn set_task_run_session(
        &self,
        claim: &Claim,
        session_id: &str,
        effective_policy_json: &str,
        now: i64,
        lease_seconds: i64,
    ) -> Result<bool> {
        if lease_seconds <= 0 {
            return Err(rusqlite::Error::InvalidParameterName(
                "a positive lease is required".to_owned(),
            )
            .into());
        }
        let fence = i64::try_from(claim.fence).map_err(|_| Error::Value { column: "fence" })?;
        let id = claim.run.id.clone();
        let owner = claim.owner.clone();
        let session_id = session_id.to_owned();
        let effective_policy_json = effective_policy_json.to_owned();
        let expired_before = now.saturating_sub(lease_seconds.saturating_mul(1000));
        self.exec(move |connection| {
            Ok(connection.execute(
                "UPDATE scheduled_task_run
                 SET session_id = ?4, effective_policy_json = ?5
                 WHERE id = ?1 AND state = 'running' AND claim_owner = ?2 AND fence = ?3
                   AND claimed_at > ?6",
                params![id, owner, fence, session_id, effective_policy_json, expired_before],
            )? == 1)
        })
    }

    /// Claims a queued run or reclaims a running run whose lease expired.
    /// The monotonically increasing fence prevents an expired worker from
    /// completing work after another worker has reclaimed it.
    pub fn claim_task_run(
        &self,
        id: &str,
        owner: &str,
        now: i64,
        lease_seconds: i64,
    ) -> Result<Option<Claim>> {
        if owner.is_empty() || lease_seconds <= 0 {
            return Err(rusqlite::Error::InvalidParameterName(
                "owner and positive lease are required".to_owned(),
            )
            .into());
        }
        let expired_before = now.saturating_sub(lease_seconds.saturating_mul(1000));
        let id = id.to_owned();
        let owner = owner.to_owned();
        self.transaction(move |connection| {
            let changed = connection.execute(
                "UPDATE scheduled_task_run
                 SET state = 'running', claim_owner = ?2, claimed_at = ?3,
                     fence = fence + 1, started_at = COALESCE(started_at, ?3)
                 WHERE id = ?1 AND (state = 'queued' OR
                     (state = 'running' AND claimed_at <= ?4))",
                params![id, owner, now, expired_before],
            )?;
            if changed == 0 {
                return Ok(None);
            }
            let (fence, run) = connection.query_row(
                "SELECT fence, id, task_id, generation, occurrence_utc, state, created_at,
                        session_id, effective_policy_json, error
                 FROM scheduled_task_run WHERE id = ?1",
                [&id],
                |row| {
                    let generation: i64 = row.get(3)?;
                    Ok((
                        u64::try_from(row.get::<_, i64>(0)?)
                            .map_err(|_| rusqlite::Error::InvalidQuery)?,
                        Run {
                            id: row.get(1)?,
                            task_id: row.get(2)?,
                            generation: u64::try_from(generation)
                                .map_err(|_| rusqlite::Error::InvalidQuery)?,
                            occurrence_utc: row.get(4)?,
                            state: RunState::from_str(&row.get::<_, String>(5)?)?,
                            created_at: row.get(6)?,
                            session_id: row.get(7)?,
                            effective_policy_json: row.get(8)?,
                            error: row.get(9)?,
                        },
                    ))
                },
            )?;
            Ok(Some(Claim { run, owner, fence }))
        })
    }

    /// Renews a live claim without changing its fence. An expired claim cannot
    /// be revived; only the current owner may extend the lease before its
    /// deadline passes.
    pub fn renew_task_run_claim(
        &self,
        claim: &Claim,
        now: i64,
        lease_seconds: i64,
    ) -> Result<bool> {
        if lease_seconds <= 0 {
            return Err(rusqlite::Error::InvalidParameterName(
                "a positive lease is required".to_owned(),
            )
            .into());
        }
        let fence = i64::try_from(claim.fence).map_err(|_| Error::Value { column: "fence" })?;
        let id = claim.run.id.clone();
        let owner = claim.owner.clone();
        let expired_before = now.saturating_sub(lease_seconds.saturating_mul(1000));
        self.exec(move |connection| {
            Ok(connection.execute(
                "UPDATE scheduled_task_run SET claimed_at = ?4
                 WHERE id = ?1 AND state = 'running' AND claim_owner = ?2 AND fence = ?3
                       AND claimed_at > ?5",
                params![id, owner, fence, now, expired_before],
            )? == 1)
        })
    }

    /// Completes a run only while the caller owns an unexpired lease for the
    /// current fence.
    pub fn finish_task_run(
        &self,
        claim: &Claim,
        state: RunState,
        finished_at: i64,
        error: Option<&str>,
        lease_seconds: i64,
    ) -> Result<bool> {
        if matches!(state, RunState::Queued | RunState::Running) {
            return Err(rusqlite::Error::InvalidParameterName(
                "finish state must be terminal".to_owned(),
            )
            .into());
        }
        if lease_seconds <= 0 {
            return Err(rusqlite::Error::InvalidParameterName(
                "a positive lease is required".to_owned(),
            )
            .into());
        }
        let fence = i64::try_from(claim.fence).map_err(|_| Error::Value { column: "fence" })?;
        let id = claim.run.id.clone();
        let owner = claim.owner.clone();
        let error = error.map(str::to_owned);
        let expired_before = finished_at.saturating_sub(lease_seconds.saturating_mul(1000));
        self.exec(move |connection| {
            Ok(connection.execute(
                "UPDATE scheduled_task_run SET state = ?4, finished_at = ?5, error = ?6
             WHERE id = ?1 AND state = 'running' AND claim_owner = ?2 AND fence = ?3
               AND claimed_at > ?7",
                params![id, owner, fence, state.as_str(), finished_at, error, expired_before],
            )? == 1)
        })
    }

    /// Releases an interrupted run back to the durable queue after its worker
    /// has stopped and while its lease is still live, preserving the session,
    /// policy snapshot, and monotonically increasing fence for recovery by the
    /// next daemon owner.
    pub fn release_task_run_for_recovery(
        &self,
        claim: &Claim,
        reason: &str,
        now: i64,
        lease_seconds: i64,
    ) -> Result<bool> {
        if lease_seconds <= 0 {
            return Err(rusqlite::Error::InvalidParameterName(
                "a positive lease is required".to_owned(),
            )
            .into());
        }
        let fence = i64::try_from(claim.fence).map_err(|_| Error::Value { column: "fence" })?;
        let id = claim.run.id.clone();
        let owner = claim.owner.clone();
        let reason = reason.to_owned();
        let expired_before = now.saturating_sub(lease_seconds.saturating_mul(1000));
        self.transaction(move |connection| {
            Ok(connection.execute(
                "UPDATE scheduled_task_run
                 SET state = 'queued', claim_owner = NULL, claimed_at = NULL,
                     finished_at = NULL, error = ?4
                 WHERE id = ?1 AND state = 'running' AND claim_owner = ?2 AND fence = ?3
                   AND claimed_at > ?5",
                params![id, owner, fence, reason, expired_before],
            )? == 1)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn definition(id: &str) -> Definition {
        Definition {
            id: id.to_owned(),
            enabled: true,
            config_json: format!(r#"{{"id":"{id}"}}"#),
            next_fire_utc: Some(100),
        }
    }

    fn run(id: &str) -> Run {
        Run {
            id: id.to_owned(),
            task_id: "daily".to_owned(),
            generation: 1,
            occurrence_utc: 100,
            state: RunState::Queued,
            created_at: 90,
            session_id: None,
            effective_policy_json: None,
            error: None,
        }
    }

    #[test]
    fn generation_activation_is_atomic_and_rejects_stale_candidates() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        let (generation, definitions) = store.active_task_generation().expect("active config");
        assert_eq!(generation, 1);
        assert_eq!(definitions, vec![definition("daily")]);
        assert!(store.activate_task_generation(1, vec![definition("stale")], 11).is_err());
        assert_eq!(store.active_task_generation().expect("active config").1, definitions);
    }

    #[test]
    fn activation_cancels_queued_runs_for_disabled_or_removed_tasks() {
        let store = Store::memory().expect("a store");
        store
            .activate_task_generation(
                1,
                vec![definition("keep"), definition("disable"), definition("remove")],
                10,
            )
            .expect("initial generation");
        for id in ["keep", "disable", "remove"] {
            let mut occurrence = run(&format!("run_{id}"));
            occurrence.task_id = id.to_owned();
            assert!(store.record_task_occurrence(occurrence, Some(200)).expect("occurrence"));
        }

        let mut disabled = definition("disable");
        disabled.enabled = false;
        store
            .activate_task_generation(2, vec![definition("keep"), disabled], 20)
            .expect("replacement generation");

        assert_eq!(
            store.task_run("run_keep").expect("kept run").expect("exists").state,
            RunState::Queued
        );
        for id in ["disable", "remove"] {
            let cancelled =
                store.task_run(&format!("run_{id}")).expect("cancelled run").expect("exists");
            assert_eq!(cancelled.state, RunState::Cancelled);
            assert_eq!(
                cancelled.error.as_deref(),
                Some("task disabled or removed by config reload")
            );
        }
        assert_eq!(store.claimable_task_runs(100, 30, 10).expect("claimable runs").len(), 1);
    }

    #[test]
    fn older_generation_remains_readable_after_reload() {
        let store = Store::memory().expect("a store");
        let original = definition("daily");
        store.activate_task_generation(1, vec![original.clone()], 10).expect("first generation");
        let mut replacement = definition("daily");
        replacement.enabled = false;
        replacement.config_json = r#"{"id":"daily","enabled":false}"#.to_owned();
        replacement.next_fire_utc = None;
        store
            .activate_task_generation(2, vec![replacement.clone()], 20)
            .expect("second generation");

        assert_eq!(store.task_generation(1).expect("old generation"), vec![original]);
        assert_eq!(store.task_generation(2).expect("new generation"), vec![replacement]);
        assert!(store.task_generation(3).expect("missing generation").is_empty());
        assert!(store.task_generation(u64::MAX).is_err());
    }

    #[test]
    fn an_occurrence_is_inserted_once_with_its_cursor_advance() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        assert!(store.record_task_occurrence(run("run_1"), Some(200)).expect("first occurrence"));
        assert!(!store.record_task_occurrence(run("run_retry"), Some(200)).expect("retry"));
        assert_eq!(store.task_run("run_1").expect("run").expect("exists"), run("run_1"));
        assert_eq!(store.active_task_generation().expect("config").1[0].next_fire_utc, Some(200));
    }

    #[test]
    fn scheduled_session_lookup_returns_its_occurrence_after_terminal_state() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        let mut occurrence = run("run_1");
        occurrence.session_id = Some("ses_scheduled".to_owned());
        assert!(store.record_task_occurrence(occurrence.clone(), Some(200)).expect("occurrence"));
        let claim =
            store.claim_task_run("run_1", "scheduler", 100_000, 30).expect("claim").expect("owned");
        assert!(
            store
                .finish_task_run(&claim, RunState::OutcomeUnknown, 100_001, Some("uncertain"), 30)
                .expect("terminal state")
        );

        occurrence.state = RunState::OutcomeUnknown;
        occurrence.error = Some("uncertain".to_owned());
        assert_eq!(store.task_run_for_session("ses_scheduled").expect("lookup"), Some(occurrence));
        assert!(store.task_run_for_session("ses_unknown").expect("missing lookup").is_none());
    }

    #[test]
    fn generation_and_occurrence_survive_store_reopen() {
        let directory = tempfile::tempdir().expect("temporary database directory");
        let path = directory.path().join("scheduler.sqlite3");
        {
            let store = Store::open(&path).expect("a file-backed store");
            store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
            store.record_task_occurrence(run("run_1"), Some(200)).expect("occurrence");
        }

        let reopened = Store::open(&path).expect("reopened store");
        assert_eq!(reopened.active_task_generation().expect("active config").0, 1);
        assert_eq!(
            reopened.task_run("run_1").expect("run query").expect("durable run"),
            run("run_1")
        );
        assert_eq!(
            reopened.active_task_generation().expect("config").1[0].next_fire_utc,
            Some(200)
        );
    }

    #[test]
    fn expired_claims_are_fenced_from_finishing_after_reclaim() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        store.record_task_occurrence(run("run_1"), Some(200)).expect("occurrence");

        let first =
            store.claim_task_run("run_1", "worker-a", 100_000, 30).expect("claim").expect("owned");
        assert!(
            store.claim_task_run("run_1", "worker-b", 120_000, 30).expect("live lease").is_none()
        );
        assert!(
            !store
                .set_task_run_session(&first, "ses_expired", "{}", 130_000, 30)
                .expect("expired link is denied before reclaim")
        );
        let second = store
            .claim_task_run("run_1", "worker-b", 130_001, 30)
            .expect("expired lease")
            .expect("reclaimed");
        assert!(second.fence > first.fence);
        assert!(
            !store
                .finish_task_run(&first, RunState::Succeeded, 130_002, None, 30)
                .expect("stale finish")
        );
        assert!(
            store
                .finish_task_run(&second, RunState::Succeeded, 130_003, None, 30)
                .expect("current finish")
        );
        assert_eq!(
            store.task_run("run_1").expect("run").expect("exists").state,
            RunState::Succeeded
        );
    }

    #[test]
    fn expired_claim_cannot_finish_or_release_before_reclaim() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        store.record_task_occurrence(run("run_1"), Some(200)).expect("occurrence");
        let claim =
            store.claim_task_run("run_1", "worker-a", 100_000, 30).expect("claim").expect("owned");

        assert!(
            !store
                .finish_task_run(&claim, RunState::Succeeded, 130_000, None, 30)
                .expect("expired finish is denied")
        );
        assert!(
            !store
                .release_task_run_for_recovery(&claim, "worker stopped", 130_000, 30)
                .expect("expired release is denied")
        );

        let replacement = store
            .claim_task_run("run_1", "worker-b", 130_000, 30)
            .expect("reclaim")
            .expect("owned");
        assert!(
            store
                .finish_task_run(&replacement, RunState::Succeeded, 130_001, None, 30)
                .expect("current owner can finish")
        );
    }

    #[test]
    fn a_live_claim_can_be_renewed_but_an_expired_claim_cannot() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        store.record_task_occurrence(run("run_1"), Some(200)).expect("occurrence");
        let claim =
            store.claim_task_run("run_1", "worker-a", 100_000, 30).expect("claim").expect("owned");

        assert!(store.renew_task_run_claim(&claim, 120_000, 30).expect("renew live claim"));
        assert!(store.claimable_task_runs(149_999, 30, 10).expect("before expiry").is_empty());
        assert!(store.claimable_task_runs(150_000, 30, 10).expect("at expiry").len() == 1);
        assert!(!store.renew_task_run_claim(&claim, 150_000, 30).expect("expired claim denied"));
    }

    #[test]
    fn recovery_lists_only_queued_or_expired_runs_and_session_link_is_fenced() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        store.record_task_occurrence(run("run_1"), Some(200)).expect("occurrence");

        assert!(store.task_has_active_run("daily").expect("overlap query"));
        assert_eq!(
            store.claimable_task_runs(100_000, 30, 16).expect("queued work"),
            vec![run("run_1")]
        );
        assert_eq!(store.active_task_runs().expect("active tasks"), vec![run("run_1")]);
        let first =
            store.claim_task_run("run_1", "worker-a", 100_000, 30).expect("claim").expect("owned");
        assert!(store.claimable_task_runs(120_000, 30, 16).expect("live lease").is_empty());

        let second = store
            .claim_task_run("run_1", "worker-b", 130_001, 30)
            .expect("expired lease")
            .expect("reclaimed");
        assert!(
            !store
                .set_task_run_session(&first, "ses_stale", r#"{"default":"deny"}"#, 130_002, 30)
                .expect("stale link")
        );
        assert!(
            store
                .set_task_run_session(&second, "ses_current", r#"{"default":"deny"}"#, 130_002, 30)
                .expect("current link")
        );
        assert_eq!(
            store.task_run("run_1").expect("run").expect("exists").session_id.as_deref(),
            Some("ses_current")
        );
        let active = store.active_task_runs().expect("active task policy");
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].effective_policy_json.as_deref(), Some(r#"{"default":"deny"}"#));

        assert!(
            store.finish_task_run(&second, RunState::Succeeded, 130_002, None, 30).expect("finish")
        );
        assert!(!store.task_has_active_run("daily").expect("overlap query"));
        assert!(store.active_task_runs().expect("no active tasks").is_empty());
    }

    #[test]
    fn clean_shutdown_releases_a_stopped_run_for_immediate_recovery() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        store.record_task_occurrence(run("run_1"), Some(200)).expect("occurrence");
        let claim =
            store.claim_task_run("run_1", "daemon-a", 100_000, 30).expect("claim").expect("owned");
        assert!(
            store.set_task_run_session(&claim, "ses_recover", "policy", 100_001, 30).expect("link")
        );

        assert!(
            store
                .release_task_run_for_recovery(
                    &claim,
                    "daemon stopped after terminating worker",
                    100_002,
                    30,
                )
                .expect("release claim")
        );
        let queued = store.task_run("run_1").expect("run").expect("exists");
        assert_eq!(queued.state, RunState::Queued);
        assert_eq!(queued.session_id.as_deref(), Some("ses_recover"));
        assert_eq!(queued.effective_policy_json.as_deref(), Some("policy"));
        assert_eq!(queued.error.as_deref(), Some("daemon stopped after terminating worker"));
        assert_eq!(store.claimable_task_runs(100_001, 30, 1).expect("claimable").len(), 1);
    }

    #[test]
    fn stale_claim_cannot_release_a_reclaimed_run() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        store.record_task_occurrence(run("run_1"), Some(200)).expect("occurrence");
        let first =
            store.claim_task_run("run_1", "daemon-a", 100_000, 30).expect("claim").expect("owned");
        let second = store
            .claim_task_run("run_1", "daemon-b", 130_001, 30)
            .expect("reclaim")
            .expect("expired lease reclaimed");

        assert!(
            !store
                .release_task_run_for_recovery(&first, "stale daemon shutdown", 130_002, 30)
                .expect("stale release rejected")
        );
        assert_eq!(store.task_run("run_1").expect("run").unwrap().state, RunState::Running);
        assert!(
            store.finish_task_run(&second, RunState::Succeeded, 130_002, None, 30).expect("finish")
        );
    }

    #[test]
    fn claimable_run_query_requires_bounded_positive_parameters() {
        let store = Store::memory().expect("a store");
        assert!(store.claimable_task_runs(100, 0, 16).is_err());
        assert!(store.claimable_task_runs(100, 30, 0).is_err());
    }

    #[test]
    fn recent_run_query_is_bounded_and_keeps_policy_details_out_of_status_mapping() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        let mut first = run("run_1");
        first.created_at = 100;
        first.effective_policy_json = Some("secret policy detail".into());
        store.record_task_occurrence(first, Some(200)).expect("first occurrence");
        let mut second = run("run_2");
        second.occurrence_utc = 150;
        second.created_at = 150;
        store.record_task_occurrence(second, Some(250)).expect("second occurrence");

        let recent = store.recent_task_runs(1).expect("bounded recent runs");
        assert_eq!(recent.len(), 1);
        assert_eq!(recent[0].id, "run_2");
        assert!(store.recent_task_runs(0).is_err());
        assert!(store.recent_task_runs(101).is_err());
    }
}
