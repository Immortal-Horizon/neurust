//! Instruction files (`AGENTS.md`, configured references) discovered for a
//! working directory, ordered from the outermost directory inward.

use crate::config::Config;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The instruction file names to look for, most preferred first.
///
/// The host's own file is named after the host: a host called `other` looks for
/// `OTHER.md`. The two others are conventions other tools established, and
/// reading them is a compatibility decision rather than a naming one.
#[must_use]
pub fn file_names(identity: &crate::identity::Identity) -> Vec<String> {
    vec![
        "AGENTS.md".to_string(),
        format!("{}.md", identity.name().to_uppercase()),
        "CLAUDE.md".to_string(),
    ]
}

#[derive(Clone, Debug, Serialize)]
pub struct Instruction {
    pub path: PathBuf,
    pub content: String,
    /// Last path component, used as the label in the TUI.
    pub name: String,
}

pub fn discover(cwd: &Path, identity: &crate::identity::Identity) -> Vec<Instruction> {
    let mut dirs = Vec::new();
    let mut current = Some(cwd.to_path_buf());
    while let Some(dir) = current {
        dirs.push(dir.clone());
        current = dir.parent().map(Path::to_path_buf);
    }
    dirs.reverse();
    discover_in(&dirs, identity)
}

#[must_use]
pub fn discover_in(dirs: &[PathBuf], identity: &crate::identity::Identity) -> Vec<Instruction> {
    let mut found = Vec::new();
    let mut seen = Vec::new();
    let file_names = file_names(identity);
    for dir in dirs {
        for name in &file_names {
            let path = dir.join(name);
            let Ok(content) = std::fs::read_to_string(&path) else { continue };
            let content = content.trim();
            // An `AGENTS.md` saved by an editor that writes a marker is the most
            // likely BOM'd file in a repository, and it lands at the very front of
            // the system prompt. `trim` does not remove U+FEFF — it is not
            // whitespace in Rust — so without this the prompt began with an
            // invisible character that no amount of model reasoning accounts for.
            let content = crate::util::bom::split(content).text;
            if content.is_empty() {
                continue;
            }
            seen.push(name.to_string());
            found.push(Instruction { path, content, name: name.to_string() });
            break;
        }
    }
    found
}

/// Extra instruction files configured through `instructions: [...]`, which may
/// be plain paths or glob patterns.
#[must_use]
pub fn from_config(config: &Config) -> Vec<Instruction> {
    let mut found = Vec::new();
    for entry in &config.instructions {
        let path = Path::new(entry);
        if !path.is_absolute() {
            // Relative entries resolve against the first configured project dir.
            let base = config.dirs.last().cloned().unwrap_or_else(|| PathBuf::from("."));
            let joined = base.join(entry);
            if let Some(instruction) = read(&joined) {
                found.push(instruction);
                continue;
            }
        }
        if let Some(instruction) = read(path) {
            found.push(instruction);
            continue;
        }
        if entry.contains('*') {
            for path in crate::util::glob_files(PathBuf::from("."), entry, 200) {
                if let Some(instruction) = read(&path) {
                    found.push(instruction);
                }
            }
        }
    }
    found
}

#[must_use]
pub fn content_hash(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Persists instruction value deltas to durable storage.
///
/// Records what the session is being told and when. Returns true when the
/// instruction text actually changed — **not** when this call merely happened.
///
/// That distinction matters more than it looks. The caller publishes a
/// `session.instructions.updated` event on `true`, and the epoch is the unit
/// that event means. Reporting "changed" on every step would make the event
/// fire on every step and leave the epoch id churning, so "which epoch is this"
/// would answer a different question every turn.
///
/// The frozen text the model receives is untouched here, deliberately: the
/// system prompt is built once per request and cannot change underneath a
/// request already in flight.
pub fn persist_delta(
    session_id: &str,
    instructions: &[Instruction],
    store: &picogent_store::Store,
) -> crate::error::Result<bool> {
    let previous = store.instruction_state(session_id)?;
    // A session with no prior state has not had anything edited: these are the
    // instructions it opened with. Filing them as updates would make a brand new
    // session claim the user changed every instruction file before saying
    // anything.
    let opening = previous.is_none();
    let baseline: &[String] = match &previous {
        Some(state) => state.initial_blob_ids.as_slice(),
        None => &[],
    };

    let mut initial_blobs: Vec<String> = Vec::new();
    let mut updated_blobs: Vec<String> = Vec::new();
    let mut changed = false;
    for instr in instructions {
        let key = instr.name.clone();
        let hash = content_hash(&instr.content);
        // Blobs are content-addressed, so an unchanged file reuses its row. An
        // edit — including an edit back to an earlier version — gets the row it
        // had before rather than a duplicate.
        let existing = store.get_instruction_blob_id(session_id, &key, &hash)?;
        let blob_id = match existing {
            Some(id) => id,
            None => {
                let id = crate::id::ascending();
                store.insert_instruction_blob(
                    &id,
                    session_id,
                    &key,
                    &hash,
                    &instr.content,
                    picogent_store::store::now_ms(),
                )?;
                changed = true;
                id
            }
        };
        if opening || baseline.contains(&blob_id) {
            initial_blobs.push(blob_id);
        } else {
            updated_blobs.push(blob_id);
        }
    }

    let epoch_id = match &previous {
        Some(state) if !changed => state.epoch_id.clone(),
        _ => crate::id::ascending(),
    };
    store.put_instruction_state(&picogent_store::instructions::InstructionState {
        session_id: session_id.to_string(),
        epoch_id,
        initial_blob_ids: initial_blobs,
        updated_blob_ids: updated_blobs,
        frozen_update_text: previous.and_then(|state| state.frozen_update_text),
        updated_at: picogent_store::store::now_ms(),
    })?;
    if changed {
        tracing::trace!("instructions changed for session {session_id}");
    }
    Ok(changed)
}

/// The session's current epoch, if it has one.
pub fn epoch(
    session_id: &str,
    store: &picogent_store::Store,
) -> crate::error::Result<picogent_store::instructions::InstructionState> {
    Ok(store.instruction_state(session_id)?.unwrap_or_default())
}

/// Opens a new epoch, freezing the text the model was last given.
///
/// Compaction replaces the transcript, so the instruction text the model was
/// reasoning against is no longer in its context. Continuing to call that text
/// "current" would attribute the next turn's rules to a conversation that no
/// longer exists.
pub fn advance_epoch(
    session_id: &str,
    store: &picogent_store::Store,
    frozen: String,
) -> crate::error::Result<String> {
    let epoch_id = crate::id::ascending();
    store.advance_instruction_epoch(session_id, &epoch_id, Some(frozen))?;
    Ok(epoch_id)
}

/// Forgets the session's instruction baseline, keeping the stored blobs.
///
/// A revert removes the work those edits were made for. Carrying them forward
/// would tell the next turn that the user had already been told something they
/// no longer have in context — which is the kind of confident, wrong claim this
/// project treats as the worst kind of bug.
///
/// # Errors
///
/// Returns [`crate::error::Error::Storage`] if the store rejected the write.
pub fn reset_epoch(session_id: &str, store: &picogent_store::Store) -> crate::error::Result<()> {
    store.clear_instruction_state(session_id)?;
    Ok(())
}

/// The instruction text as one block, for freezing into an epoch.
#[must_use]
pub fn render(instructions: &[Instruction]) -> String {
    instructions
        .iter()
        .map(|instruction| {
            format!(
                "<instruction path=\"{}\">\n{}\n</instruction>",
                instruction.path.display(),
                instruction.content
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

#[must_use]
pub fn read(path: &Path) -> Option<Instruction> {
    let content = std::fs::read_to_string(path).ok()?;
    let content = crate::util::bom::split(content.trim()).text;
    if content.is_empty() {
        return None;
    }
    Some(Instruction {
        path: path.to_path_buf(),
        content,
        name: path.file_name().map(|name| name.to_string_lossy().to_string()).unwrap_or_default(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_one_file_per_directory() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let nested = root.join("packages").join("app");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(root.join("AGENTS.md"), "root rules").unwrap();
        std::fs::write(nested.join("AGENTS.md"), "app rules").unwrap();
        std::fs::write(nested.join("CLAUDE.md"), "ignored").unwrap();

        let found = discover(&nested, &crate::identity::Identity::anonymous());
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].content, "root rules");
        assert_eq!(found[1].content, "app rules");
        assert_eq!(found[1].path, nested.join("AGENTS.md"));
    }

    fn store() -> std::sync::Arc<picogent_store::Store> {
        let store = std::sync::Arc::new(picogent_store::Store::memory().unwrap());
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
        store
    }

    fn instruction(name: &str, content: &str) -> Instruction {
        Instruction {
            path: std::path::PathBuf::from(name),
            content: content.to_string(),
            name: name.to_string(),
        }
    }

    /// A brand new session has had nothing edited. Reporting its opening
    /// instructions as updates would make it claim the user changed every
    /// instruction file before saying anything.
    #[test]
    fn a_sessions_opening_instructions_are_its_baseline() {
        let store = store();
        let files =
            vec![instruction("AGENTS.md", "use tabs"), instruction("CLAUDE.md", "be careful")];

        assert!(persist_delta("ses_1", &files, &store).unwrap(), "the first delta is a change");
        let state = epoch("ses_1", &store).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 2);
        assert!(
            state.updated_blob_ids.is_empty(),
            "the opening instructions were filed as an edit"
        );
        assert!(state.is_unchanged());
    }

    /// Calling again with the same files must report nothing — otherwise the
    /// `session.instructions.updated` event fires on every single step and means
    /// nothing at all.
    #[test]
    fn an_unchanged_file_is_not_reported_as_edited() {
        let store = store();
        let files = vec![instruction("AGENTS.md", "use tabs")];
        persist_delta("ses_1", &files, &store).unwrap();

        let first_epoch = epoch("ses_1", &store).unwrap().epoch_id;
        for _ in 0..5 {
            assert!(
                !persist_delta("ses_1", &files, &store).unwrap(),
                "a no-op step reported a change"
            );
        }
        assert_eq!(
            epoch("ses_1", &store).unwrap().epoch_id,
            first_epoch,
            "the epoch id churned without anything changing"
        );
        assert!(epoch("ses_1", &store).unwrap().initial_blob_ids.len() == 1);
    }

    /// An edit is reported once, and the *unchanged* file stays in the baseline.
    /// This is the case the old column mix-up broke: the reader compared blob
    /// ids against an epoch id, never matched, and so emptied the update list
    /// the moment the files stopped changing.
    #[test]
    fn an_edit_keeps_the_untouched_file_in_the_baseline() {
        let store = store();
        let both =
            vec![instruction("AGENTS.md", "use tabs"), instruction("CLAUDE.md", "be careful")];
        persist_delta("ses_1", &both, &store).unwrap();

        // One file edited, the other not.
        let edited =
            vec![instruction("AGENTS.md", "use spaces"), instruction("CLAUDE.md", "be careful")];
        assert!(persist_delta("ses_1", &edited, &store).unwrap());

        let state = epoch("ses_1", &store).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 1, "the untouched file left the baseline");
        assert_eq!(state.updated_blob_ids.len(), 1);
        assert_eq!(state.changed().len(), 1);
        assert!(!state.is_unchanged());

        // And it stays that way while the file stays edited.
        assert!(!persist_delta("ses_1", &edited, &store).unwrap());
        let after = epoch("ses_1", &store).unwrap();
        assert_eq!(after.initial_blob_ids.len(), 1, "a settled edit must remain recorded");
        assert_eq!(after.changed().len(), 1);
    }

    /// A reset throws the baseline away; the next delta treats what is on disk as
    /// the new opening text rather than as a fresh set of edits.
    #[test]
    fn a_reset_makes_the_next_delta_an_opening_one_again() {
        let store = store();
        let files = vec![instruction("AGENTS.md", "use tabs")];
        persist_delta("ses_1", &files, &store).unwrap();
        reset_epoch("ses_1", &store).unwrap();
        assert!(epoch("ses_1", &store).unwrap().initial_blob_ids.is_empty());

        persist_delta("ses_1", &files, &store).unwrap();
        let state = epoch("ses_1", &store).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 1);
        assert!(state.updated_blob_ids.is_empty());
        assert!(state.is_unchanged(), "a revert turned the instructions into an edit");
    }

    /// Advancing an epoch folds the current text into the new baseline, so the
    /// instructions the session is living under stop looking like a live edit.
    #[test]
    fn advancing_makes_the_current_text_the_new_baseline() {
        let store = store();
        let both =
            vec![instruction("AGENTS.md", "use tabs"), instruction("CLAUDE.md", "be careful")];
        persist_delta("ses_1", &both, &store).unwrap();
        persist_delta(
            "ses_1",
            &[instruction("AGENTS.md", "use spaces"), instruction("CLAUDE.md", "be careful")],
            &store,
        )
        .unwrap();
        assert_eq!(epoch("ses_1", &store).unwrap().changed().len(), 1);

        advance_epoch("ses_1", &store, render(&both)).unwrap();
        let state = epoch("ses_1", &store).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 2);
        assert!(state.is_unchanged(), "a compaction is not a user edit");
        assert_eq!(state.frozen_update_text.as_deref(), Some(render(&both).as_str()));
    }
}
