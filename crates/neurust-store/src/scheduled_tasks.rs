//! Durable schedule generations and occurrence runs.

use crate::{Error, Result, Store};
use rusqlite::{OptionalExtension, params};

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
    pub state: String,
    pub created_at: i64,
    pub session_id: Option<String>,
    pub effective_policy_json: Option<String>,
    pub error: Option<String>,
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
                    run.state,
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
                            state: row.get(4)?,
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
            state: "queued".to_owned(),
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
    fn an_occurrence_is_inserted_once_with_its_cursor_advance() {
        let store = Store::memory().expect("a store");
        store.activate_task_generation(1, vec![definition("daily")], 10).expect("activation");
        assert!(store.record_task_occurrence(run("run_1"), Some(200)).expect("first occurrence"));
        assert!(!store.record_task_occurrence(run("run_retry"), Some(200)).expect("retry"));
        assert_eq!(store.task_run("run_1").expect("run").expect("exists"), run("run_1"));
        assert_eq!(store.active_task_generation().expect("config").1[0].next_fire_utc, Some(200));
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
}
