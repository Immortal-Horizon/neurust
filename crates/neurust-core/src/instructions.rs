//! Instruction values and durable prompt-context epochs.
//!
//! Filesystem discovery and import expansion are supplied by the optional host
//! workspace adapter; this module never opens or walks project paths.

use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

pub const MAX_INSTRUCTION_DOCUMENT_BYTES: usize =
    crate::config::markdown::MAX_MARKDOWN_DOCUMENT_BYTES;
pub const MAX_INSTRUCTION_SET_BYTES: usize = crate::config::markdown::MAX_MARKDOWN_DOCUMENT_BYTES;
pub const MAX_INSTRUCTION_FILES: usize = 1024;

#[derive(Clone, Debug, Serialize)]
pub struct Instruction {
    pub path: PathBuf,
    pub content: String,
    /// Last path component, used as the label in the TUI.
    pub name: String,
}

pub fn content_hash(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Append an instruction without exceeding the per-file, combined text, or file-count budget.
/// Returns false when the set is full; oversized files are skipped.
#[must_use]
pub fn append_bounded(found: &mut Vec<Instruction>, instruction: Instruction) -> bool {
    if found.len() >= MAX_INSTRUCTION_FILES {
        tracing::warn!(limit = MAX_INSTRUCTION_FILES, "instruction file count limit reached");
        return false;
    }
    let current_bytes =
        found.iter().fold(0usize, |total, item| total.saturating_add(item.content.len()));
    if instruction.content.len() > MAX_INSTRUCTION_DOCUMENT_BYTES {
        tracing::warn!(
            path = %instruction.path.display(),
            limit = MAX_INSTRUCTION_DOCUMENT_BYTES,
            "instruction file exceeds the byte limit"
        );
        return true;
    }
    if current_bytes.saturating_add(instruction.content.len()) > MAX_INSTRUCTION_SET_BYTES {
        tracing::warn!(
            limit = MAX_INSTRUCTION_SET_BYTES,
            "instruction set exceeds the byte limit; remaining files are skipped"
        );
        return false;
    }
    found.push(instruction);
    true
}

/// Keep a completed session instruction set within the shared document budget.
#[must_use]
pub fn limit_set(instructions: Vec<Instruction>) -> Vec<Instruction> {
    let mut limited = Vec::new();
    for instruction in instructions {
        if !append_bounded(&mut limited, instruction) {
            break;
        }
    }
    limited
}

/// Persists instruction value deltas to durable storage.
///
/// Records what the session is being told and when. Returns true when the
/// instruction text actually changed, not when this call merely happened: the
/// caller publishes `session.instructions.updated` on true, and the epoch is the
/// unit that event means. Reporting "changed" every step would make the event
/// fire every step and leave the epoch id churning.
///
/// The frozen text the model receives is untouched here: the system prompt is
/// built once per request and cannot change underneath an in-flight request.
pub fn persist_delta(
    session_id: &str,
    instructions: &[Instruction],
    state: &dyn crate::log::InstructionStore,
) -> crate::error::Result<bool> {
    let previous = state.instruction_state(session_id)?;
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
        // edit, including an edit back to an earlier version, gets the row it
        // had before rather than a duplicate.
        let existing = state.instruction_blob_id(session_id, &key, &hash)?;
        let blob_id = match existing {
            Some(id) => id,
            None => {
                let id = crate::id::ascending();
                state.insert_instruction_blob(
                    &id,
                    session_id,
                    &key,
                    &hash,
                    &instr.content,
                    crate::time::now_ms_i64(),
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
    state.put_instruction_state(&crate::log::InstructionState {
        session_id: session_id.to_string(),
        epoch_id,
        initial_blob_ids: initial_blobs,
        updated_blob_ids: updated_blobs,
        frozen_update_text: previous.and_then(|state| state.frozen_update_text),
        updated_at: crate::time::now_ms_i64(),
    })?;
    if changed {
        tracing::trace!("instructions changed for session {session_id}");
    }
    Ok(changed)
}

/// The session's current epoch, if it has one.
pub fn epoch(
    session_id: &str,
    state: &dyn crate::log::InstructionStore,
) -> crate::error::Result<crate::log::InstructionState> {
    Ok(state.instruction_state(session_id)?.unwrap_or_default())
}

/// Opens a new epoch, freezing the text the model was last given.
///
/// Compaction replaces the transcript, so the instruction text the model was
/// reasoning against is no longer in its context. Continuing to call that text
/// "current" would attribute the next turn's rules to a conversation that no
/// longer exists.
pub fn advance_epoch(
    session_id: &str,
    state: &dyn crate::log::InstructionStore,
    frozen: String,
) -> crate::error::Result<String> {
    let epoch_id = crate::id::ascending();
    state.advance_instruction_epoch(session_id, &epoch_id, Some(&frozen))?;
    Ok(epoch_id)
}

/// Forgets the session's instruction baseline, keeping the stored blobs.
///
/// A revert removes the work those edits were made for. Carrying them forward
/// would tell the next turn that the user had already been told something they
/// no longer have in context, which is the kind of confident, wrong claim this
/// project treats as the worst kind of bug.
///
/// # Errors
///
/// Returns [`crate::error::Error::Storage`] if the store rejected the write.
pub fn reset_epoch(
    session_id: &str,
    state: &dyn crate::log::InstructionStore,
) -> crate::error::Result<()> {
    state.clear_instruction_state(session_id)?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Memory;

    #[test]
    fn completed_instruction_set_obeys_total_limit_across_sources() {
        let instruction = |name: &str, content: &str| Instruction {
            path: PathBuf::from(name),
            content: content.to_string(),
            name: name.to_string(),
        };
        let chunk = "x".repeat(MAX_INSTRUCTION_SET_BYTES * 3 / 4);

        let found = limit_set(vec![
            instruction("project.md", &chunk),
            instruction("configured.md", &chunk),
        ]);

        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "project.md");
    }

    #[test]
    fn instruction_set_has_a_file_count_limit() {
        let mut found = Vec::new();
        for index in 0..MAX_INSTRUCTION_FILES {
            assert!(append_bounded(
                &mut found,
                Instruction {
                    path: PathBuf::from(format!("{index}.md")),
                    content: "x".to_string(),
                    name: index.to_string(),
                }
            ));
        }

        assert!(!append_bounded(
            &mut found,
            Instruction {
                path: PathBuf::from("overflow.md"),
                content: "x".to_string(),
                name: "overflow".to_string(),
            }
        ));
        assert_eq!(found.len(), MAX_INSTRUCTION_FILES);
    }

    /// A memory with one real session in it.
    fn memory() -> std::sync::Arc<Memory> {
        let memory = std::sync::Arc::new(Memory::new());
        let storage = crate::memory::storage(&memory);
        storage
            .transcript()
            .create_session(&crate::model::Session {
                id: "ses_1".to_string(),
                parent_id: None,
                forked_from: None,
                project_id: "prj_1".to_string(),
                title: None,
                agent_id: None,
                model_ref: None,
                permission_mode: crate::permission::Mode::DenyAll,
                policy_generation: 0,
                pinned: false,
                created_at: 0,
                updated_at: 0,
                archived_at: None,
                tokens: crate::model::TokenUsage::default(),
                cost: 0.0,
            })
            .unwrap();
        memory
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
        let memory = memory();
        let files =
            vec![instruction("AGENTS.md", "use tabs"), instruction("CLAUDE.md", "be careful")];

        assert!(
            persist_delta("ses_1", &files, crate::memory::storage(&memory).instructions().as_ref())
                .unwrap(),
            "the first delta is a change"
        );
        let state =
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref()).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 2);
        assert!(
            state.updated_blob_ids.is_empty(),
            "the opening instructions were filed as an edit"
        );
        assert!(state.is_unchanged());
    }

    /// Calling again with the same files must report nothing, otherwise the
    /// `session.instructions.updated` event fires on every single step and means
    /// nothing at all.
    #[test]
    fn an_unchanged_file_is_not_reported_as_edited() {
        let memory = memory();
        let files = vec![instruction("AGENTS.md", "use tabs")];
        persist_delta("ses_1", &files, crate::memory::storage(&memory).instructions().as_ref())
            .unwrap();

        let first_epoch = epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref())
            .unwrap()
            .epoch_id;
        for _ in 0..5 {
            assert!(
                !persist_delta(
                    "ses_1",
                    &files,
                    crate::memory::storage(&memory).instructions().as_ref()
                )
                .unwrap(),
                "a no-op step reported a change"
            );
        }
        assert_eq!(
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref())
                .unwrap()
                .epoch_id,
            first_epoch,
            "the epoch id churned without anything changing"
        );
        assert!(
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref())
                .unwrap()
                .initial_blob_ids
                .len()
                == 1
        );
    }

    /// An edit is reported once, and the *unchanged* file stays in the baseline.
    /// This is the case the old column mix-up broke: the reader compared blob
    /// ids against an epoch id, never matched, and so emptied the update list
    /// the moment the files stopped changing.
    #[test]
    fn an_edit_keeps_the_untouched_file_in_the_baseline() {
        let memory = memory();
        let both =
            vec![instruction("AGENTS.md", "use tabs"), instruction("CLAUDE.md", "be careful")];
        persist_delta("ses_1", &both, crate::memory::storage(&memory).instructions().as_ref())
            .unwrap();

        // One file edited, the other not.
        let edited =
            vec![instruction("AGENTS.md", "use spaces"), instruction("CLAUDE.md", "be careful")];
        assert!(
            persist_delta(
                "ses_1",
                &edited,
                crate::memory::storage(&memory).instructions().as_ref()
            )
            .unwrap()
        );

        let state =
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref()).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 1, "the untouched file left the baseline");
        assert_eq!(state.updated_blob_ids.len(), 1);
        assert_eq!(state.changed().len(), 1);
        assert!(!state.is_unchanged());

        // And it stays that way while the file stays edited.
        assert!(
            !persist_delta(
                "ses_1",
                &edited,
                crate::memory::storage(&memory).instructions().as_ref()
            )
            .unwrap()
        );
        let after =
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref()).unwrap();
        assert_eq!(after.initial_blob_ids.len(), 1, "a settled edit must remain recorded");
        assert_eq!(after.changed().len(), 1);
    }

    /// A reset throws the baseline away; the next delta treats what is on disk as
    /// the new opening text rather than as a fresh set of edits.
    #[test]
    fn a_reset_makes_the_next_delta_an_opening_one_again() {
        let memory = memory();
        let files = vec![instruction("AGENTS.md", "use tabs")];
        persist_delta("ses_1", &files, crate::memory::storage(&memory).instructions().as_ref())
            .unwrap();
        reset_epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref()).unwrap();
        assert!(
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref())
                .unwrap()
                .initial_blob_ids
                .is_empty()
        );

        persist_delta("ses_1", &files, crate::memory::storage(&memory).instructions().as_ref())
            .unwrap();
        let state =
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref()).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 1);
        assert!(state.updated_blob_ids.is_empty());
        assert!(state.is_unchanged(), "a revert turned the instructions into an edit");
    }

    /// Advancing an epoch folds the current text into the new baseline, so the
    /// instructions the session is living under stop looking like a live edit.
    #[test]
    fn advancing_makes_the_current_text_the_new_baseline() {
        let memory = memory();
        let both =
            vec![instruction("AGENTS.md", "use tabs"), instruction("CLAUDE.md", "be careful")];
        persist_delta("ses_1", &both, crate::memory::storage(&memory).instructions().as_ref())
            .unwrap();
        persist_delta(
            "ses_1",
            &[instruction("AGENTS.md", "use spaces"), instruction("CLAUDE.md", "be careful")],
            crate::memory::storage(&memory).instructions().as_ref(),
        )
        .unwrap();
        assert_eq!(
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref())
                .unwrap()
                .changed()
                .len(),
            1
        );

        advance_epoch(
            "ses_1",
            crate::memory::storage(&memory).instructions().as_ref(),
            render(&both),
        )
        .unwrap();
        let state =
            epoch("ses_1", crate::memory::storage(&memory).instructions().as_ref()).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 2);
        assert!(state.is_unchanged(), "a compaction is not a user edit");
        assert_eq!(state.frozen_update_text.as_deref(), Some(render(&both).as_str()));
    }
}
