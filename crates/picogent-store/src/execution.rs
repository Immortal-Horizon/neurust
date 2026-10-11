//! Execution claim table for crash recovery.

use crate::store::{now_ms, Result, Store};
use rusqlite::OptionalExtension;

impl Store {
    pub fn insert_execution_claim(&self, session_id: &str, attempt: i32) -> Result<()> {
        let session_id = session_id.to_string();
        let now = now_ms();
        self.exec(move |connection| {
            connection.execute(
                "INSERT OR IGNORE INTO execution_claim (session_id, claimed_at, attempt) VALUES (?1, ?2, ?3)",
                rusqlite::params![session_id, now, attempt],
            )?;
            Ok(())
        })
    }

    pub fn update_execution_claim_attempt(&self, session_id: &str, attempt: i32) -> Result<()> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection.execute(
                "UPDATE execution_claim SET attempt = ?1 WHERE session_id = ?2",
                rusqlite::params![attempt, session_id],
            )?;
            Ok(())
        })
    }

    pub fn delete_execution_claim(&self, session_id: &str) -> Result<()> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection.execute(
                "DELETE FROM execution_claim WHERE session_id = ?1",
                [session_id],
            )?;
            Ok(())
        })
    }

    pub fn list_execution_claims(&self) -> Result<Vec<String>> {
        self.exec(move |connection| {
            let mut stmt = connection.prepare("SELECT session_id FROM execution_claim ORDER BY claimed_at ASC")?;
            let rows = stmt.query_map([], |row| row.get::<_, String>(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>().map_err(Into::into)
        })
    }

    pub fn get_execution_claim_attempt(&self, session_id: &str) -> Result<Option<i32>> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            connection
                .query_row(
                    "SELECT attempt FROM execution_claim WHERE session_id = ?1",
                    [&session_id],
                    |row| row.get(0),
                )
                .optional()
                .map_err(Into::into)
        })
    }
}
