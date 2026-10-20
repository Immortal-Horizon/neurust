//! Saved permissions ("always allow") and generic key/value storage.

use crate::model::SavedPermission;
use crate::store::{Result, Store, bool_int, now_ms};
use rusqlite::{OptionalExtension, Row};

pub fn row_to_saved(row: &Row<'_>) -> rusqlite::Result<SavedPermission> {
    Ok(SavedPermission {
        id: row.get(0)?,
        project_id: row.get(1)?,
        action: row.get(2)?,
        resource: row.get(3)?,
        created_at: row.get(4)?,
    })
}

impl Store {
    /// Saves an "always" permission rule for a project.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn save_permission(
        &self,
        project_id: &str,
        action: &str,
        resources: &[String],
    ) -> Result<()> {
        let project_id = project_id.to_string();
        let action = action.to_string();
        let resources = resources.to_vec();
        self.transaction(move |connection| {
            for resource in &resources {
                connection.execute(
                    "INSERT INTO permission (id, project_id, action, resource, created_at) VALUES (?1, ?2, ?3, ?4, ?5)
                     ON CONFLICT(project_id, action, resource) DO NOTHING",
                    rusqlite::params![
                        format!("per_{}", ulid_ish()),
                        project_id,
                        action,
                        resource,
                        now_ms(),
                    ],
                )?;
            }
            Ok(())
        })
    }

    /// The "always" rules saved for a project.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn saved_permissions(&self, project_id: &str) -> Result<Vec<SavedPermission>> {
        let project_id = project_id.to_string();
        self.exec(move |connection| {
            let mut statement =
                connection.prepare("SELECT id, project_id, action, resource, created_at FROM permission WHERE project_id = ?1 ORDER BY created_at ASC")?;
            let rows = statement.query_map([&project_id], row_to_saved)?;
            rows.collect::<rusqlite::Result<Vec<_>>>()})
    }

    /// Deletes one saved permission rule.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn delete_saved_permission(&self, id: &str) -> Result<()> {
        let id = id.to_string();
        self.exec(move |connection| {
            connection.execute("DELETE FROM permission WHERE id = ?1", [&id])?;
            Ok(())
        })
    }

    /// Reads a value from the key-value table.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn kv_get(&self, key: &str) -> Result<Option<serde_json::Value>> {
        let key = key.to_string();
        self.exec(move |connection| {
            connection
                .query_row("SELECT value FROM kv WHERE key = ?1", [&key], |row| {
                    row.get::<_, String>(0)
                })
                .optional()
                .and_then(|value| match value {
                    Some(value) => serde_json::from_str(&value).map(Some).map_err(|err| {
                        rusqlite::Error::FromSqlConversionFailure(
                            0,
                            rusqlite::types::Type::Text,
                            Box::new(err),
                        )
                    }),
                    None => Ok(None),
                })
        })
    }

    /// Writes a value to the key-value table.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn kv_set(&self, key: &str, value: &serde_json::Value) -> Result<()> {
        let key = key.to_string();
        let value = serde_json::to_string(value).unwrap_or_else(|_| "null".to_string());
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO kv (key, value, updated_at) VALUES (?1, ?2, ?3)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
                rusqlite::params![key, value, now_ms()],
            )?;
            Ok(())
        })
    }

    /// Removes a value from the key-value table.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn kv_remove(&self, key: &str) -> Result<()> {
        let key = key.to_string();
        self.exec(move |connection| {
            connection.execute("DELETE FROM kv WHERE key = ?1", [&key])?;
            Ok(())
        })
    }
}

fn ulid_ish() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|value| value.as_nanos())
        .unwrap_or_default();
    let random: u32 = rand::random();
    format!("{nanos:x}{random:08x}")
}

#[allow(dead_code)]
fn unused() -> bool {
    bool_int(true) == 1
}
