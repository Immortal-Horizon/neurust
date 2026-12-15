//! Instruction epochs: what the model was told, and when.
//!
//! An instruction file changes on disk while a session runs. The system prompt
//! the model holds is frozen text, and re-rendering it mid-conversation would
//! make one session describe two rulebooks.
//!
//! So the durable record is:
//!
//! - **blobs**: content-addressed versions of each instruction source, stored
//!   once however many sessions see them.
//! - **state**: one row per session: the epoch, the blobs it opened with, the
//!   blobs written since, and the frozen text when it closed.
//!
//! An epoch advances when the transcript is replaced (compaction): the text the
//! model reasoned against is no longer in context, so the next frozen text is
//! re-derived. It resets when the transcript is truncated (revert): the work
//! that motivated those edits is gone.
//!
//! ## The bug this replaced
//!
//! `get_instruction_state` returned the row's `epoch_id` while its callers read
//! it as a comma-separated list of blob ids, so "which blobs changed" silently
//! emptied itself once the instructions stopped changing. The struct is the fix:
//! one type whose fields cannot be read as the wrong one.

use crate::store::{Result, Store, now_ms};
pub use neurust_core::log::InstructionState;
use rusqlite::OptionalExtension;

fn split_ids(raw: &str) -> Vec<String> {
    raw.split(',').map(str::trim).filter(|id| !id.is_empty()).map(str::to_string).collect()
}

fn join_ids(ids: &[String]) -> String {
    ids.join(",")
}

impl Store {
    /// Exact external instruction files approved for one session.
    pub fn session_instruction_grants(&self, session_id: &str) -> Result<Vec<String>> {
        let session_id = session_id.to_owned();
        self.exec(move |connection| {
            let mut statement = connection.prepare(
                "SELECT path FROM session_instruction_grant WHERE session_id = ?1 ORDER BY path",
            )?;
            let rows = statement.query_map([session_id], |row| row.get(0))?;
            rows.collect::<rusqlite::Result<Vec<_>>>()
        })
    }

    /// Persists an exact instruction file approval without widening it to a directory.
    pub fn grant_session_instruction_file(&self, session_id: &str, path: &str) -> Result<()> {
        let session_id = session_id.to_owned();
        let path = path.to_owned();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO session_instruction_grant (session_id, path, created_at)
                 VALUES (?1, ?2, ?3) ON CONFLICT(session_id, path) DO NOTHING",
                rusqlite::params![session_id, path, now_ms()],
            )?;
            Ok(())
        })
    }

    /// The session's instruction state, if it has one.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn instruction_state(&self, session_id: &str) -> Result<Option<InstructionState>> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let row = connection
                .query_row(
                    "SELECT session_id, epoch_id, initial_blob_ids, updated_blob_ids,
                            frozen_update_text, updated_at
                     FROM instruction_state WHERE session_id = ?1",
                    [&session_id],
                    |row| {
                        Ok(InstructionState {
                            session_id: row.get(0)?,
                            epoch_id: row.get(1)?,
                            initial_blob_ids: split_ids(&row.get::<_, String>(2)?),
                            updated_blob_ids: split_ids(&row.get::<_, String>(3)?),
                            frozen_update_text: row.get(4)?,
                            updated_at: row.get(5)?,
                        })
                    },
                )
                .optional()?;
            Ok(row)
        })
    }

    /// Writes the whole state row.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn put_instruction_state(&self, state: &InstructionState) -> Result<()> {
        let session_id = state.session_id.clone();
        let epoch_id = state.epoch_id.clone();
        let initial = join_ids(&state.initial_blob_ids);
        let updated = join_ids(&state.updated_blob_ids);
        let frozen = state.frozen_update_text.clone();
        let now = now_ms();
        self.exec(move |connection| {
            connection.execute(
                "INSERT INTO instruction_state
                     (session_id, epoch_id, initial_blob_ids, updated_blob_ids, frozen_update_text, updated_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)
                 ON CONFLICT(session_id) DO UPDATE SET
                     epoch_id = excluded.epoch_id,
                     initial_blob_ids = excluded.initial_blob_ids,
                     updated_blob_ids = excluded.updated_blob_ids,
                     frozen_update_text = excluded.frozen_update_text,
                     updated_at = excluded.updated_at",
                rusqlite::params![session_id, epoch_id, initial, updated, frozen, now],
            )?;
            Ok(())
        })
    }

    /// Forgets a session's instruction state, keeping the blobs.
    ///
    /// Used by revert. The blobs are content-addressed history; dropping them
    /// would mean the same instructions are re-stored, under a different id,
    /// every time someone undoes a message.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn clear_instruction_state(&self, session_id: &str) -> Result<bool> {
        let session_id = session_id.to_string();
        self.exec(move |connection| {
            let removed = connection
                .execute("DELETE FROM instruction_state WHERE session_id = ?1", [&session_id])?;
            Ok(removed > 0)
        })
    }

    /// Opens a fresh epoch, optionally freezing the text the model last saw.
    ///
    /// The new epoch starts with the same blobs it had, so a compaction does not
    /// mark the current instructions as brand new. They are not.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Sqlite`] if the query failed, [`crate::Error::Closed`]
    /// if the database worker has stopped, and [`crate::Error::Timeout`] if it did not
    /// answer within its deadline.
    pub fn advance_instruction_epoch(
        &self,
        session_id: &str,
        epoch_id: &str,
        frozen: Option<String>,
    ) -> Result<InstructionState> {
        let previous = self.instruction_state(session_id)?;
        let state = InstructionState {
            session_id: session_id.to_string(),
            epoch_id: epoch_id.to_string(),
            initial_blob_ids: previous
                .as_ref()
                .map(|state| {
                    // The union, so a blob that arrived as an update stops being
                    // an update at the moment the epoch turns over.
                    let mut ids = state.initial_blob_ids.clone();
                    for id in &state.updated_blob_ids {
                        if !ids.contains(id) {
                            ids.push(id.clone());
                        }
                    }
                    ids
                })
                .unwrap_or_default(),
            updated_blob_ids: Vec::new(),
            frozen_update_text: frozen,
            updated_at: now_ms(),
        };
        self.put_instruction_state(&state)?;
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;

    /// A store with the sessions the foreign keys need. `instruction_blob` and
    /// `instruction_state` both reference `session(id)`, and foreign keys are on,
    /// a fixture that skipped this would be testing the constraint, not the code.
    fn store() -> Store {
        let store = Store::memory().unwrap();
        store
            .exec(|connection| {
                connection.execute(
                    "INSERT INTO project (id, directory, created_at) VALUES ('prj_1', '/w', 0)",
                    [],
                )?;
                for id in ["ses_1", "ses_2", "ses_new"] {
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
    fn external_instruction_grants_are_durable_and_session_scoped() {
        let store = store();
        store.grant_session_instruction_file("ses_1", "/private/style.md").unwrap();
        store.grant_session_instruction_file("ses_1", "/private/style.md").unwrap();

        assert_eq!(store.session_instruction_grants("ses_1").unwrap(), vec!["/private/style.md"]);
        assert!(store.session_instruction_grants("ses_2").unwrap().is_empty());
    }

    /// Stores one blob and returns its id and content hash, which are the pair a
    /// later lookup needs. Deriving the hash from the content here keeps a fixture
    /// from inventing a hash that was never stored.
    fn blob(store: &Store, session: &str, key: &str, content: &str) -> (String, String) {
        let id = format!("blb_{key}_{}", content.len());
        let hash = content.len().to_string();
        store.insert_instruction_blob(&id, session, key, &hash, content, 0).unwrap();
        (id, hash)
    }

    fn state(
        session: &str,
        epoch: &str,
        initial: &[String],
        updated: &[String],
    ) -> InstructionState {
        InstructionState {
            session_id: session.to_string(),
            epoch_id: epoch.to_string(),
            initial_blob_ids: initial.to_vec(),
            updated_blob_ids: updated.to_vec(),
            frozen_update_text: None,
            updated_at: 0,
        }
    }

    /// The round trip the old `get_instruction_state` could not do: the blob id
    /// columns come back as blob ids, not as whatever else the row happens to
    /// carry. That confusion is the defect this type exists to make impossible.
    #[test]
    fn the_state_round_trips_with_the_right_columns() {
        let store = store();
        let first = blob(&store, "ses_1", "AGENTS.md", "use tabs").0;
        let second = blob(&store, "ses_1", "ROOT.md", "be careful").0;
        store
            .put_instruction_state(&state(
                "ses_1",
                "epo_1",
                std::slice::from_ref(&first),
                std::slice::from_ref(&second),
            ))
            .unwrap();

        let read = store.instruction_state("ses_1").unwrap().unwrap();
        assert_eq!(read.epoch_id, "epo_1");
        assert_eq!(read.initial_blob_ids, vec![first]);
        assert_eq!(read.updated_blob_ids, vec![second]);
        assert_eq!(read.changed(), vec!["blb_ROOT.md_10"], "the update is not read as an epoch id");
    }

    #[test]
    fn an_empty_list_round_trips_as_empty_not_as_one_empty_id() {
        let store = store();
        store.put_instruction_state(&state("ses_1", "epo_1", &[], &[])).unwrap();
        let read = store.instruction_state("ses_1").unwrap().unwrap();
        assert!(read.initial_blob_ids.is_empty());
        assert!(read.updated_blob_ids.is_empty());
        assert!(read.is_unchanged());
    }

    /// Turning the epoch over stops treating the current instructions as new.
    /// Without the union a compaction would report every instruction file as an
    /// edit the user made during the epoch it just closed.
    #[test]
    fn advancing_an_epoch_folds_updates_into_the_baseline() {
        let store = store();
        let first = blob(&store, "ses_1", "AGENTS.md", "one").0;
        let second = blob(&store, "ses_1", "CLAUDE.md", "two").0;
        store
            .put_instruction_state(&state(
                "ses_1",
                "epo_1",
                std::slice::from_ref(&first),
                std::slice::from_ref(&second),
            ))
            .unwrap();

        let advanced = store
            .advance_instruction_epoch("ses_1", "epo_2", Some("the frozen text".to_string()))
            .unwrap();

        assert_eq!(advanced.epoch_id, "epo_2");
        assert_eq!(advanced.initial_blob_ids.len(), 2);
        assert!(advanced.updated_blob_ids.is_empty(), "the new epoch starts clean");
        assert!(advanced.is_unchanged(), "a compaction is not a user edit");
        assert_eq!(advanced.frozen_update_text.as_deref(), Some("the frozen text"));
    }

    #[test]
    fn advancing_from_nothing_opens_an_empty_epoch() {
        let store = store();
        let advanced = store.advance_instruction_epoch("ses_new", "epo_1", None).unwrap();
        assert!(advanced.is_unchanged());
        assert_eq!(store.instruction_state("ses_new").unwrap().unwrap().epoch_id, "epo_1");
    }

    /// A reset forgets the baseline but not the blobs. The instruction files are
    /// still the same content, and re-storing them under new ids every time
    /// someone undoes a message would make the blob table a log of typos.
    #[test]
    fn a_reset_forgets_the_baseline_and_keeps_the_blobs() {
        let store = store();
        let (id, hash) = blob(&store, "ses_1", "AGENTS.md", "use tabs");
        store
            .put_instruction_state(&state("ses_1", "epo_1", std::slice::from_ref(&id), &[]))
            .unwrap();

        assert!(store.clear_instruction_state("ses_1").unwrap());
        assert!(store.instruction_state("ses_1").unwrap().is_none());

        let kept = store.get_instruction_blob_id("ses_1", "AGENTS.md", &hash).unwrap();
        assert_eq!(kept.as_deref(), Some(id.as_str()), "a reset must not orphan the blob");

        // Clearing twice is not an error; there is nothing to say.
        assert!(!store.clear_instruction_state("ses_1").unwrap());
    }

    #[test]
    fn state_is_scoped_to_one_session() {
        let store = store();
        store.put_instruction_state(&state("ses_1", "epo_1", &[], &[])).unwrap();
        assert!(store.instruction_state("ses_2").unwrap().is_none());
    }
}
