//! Instruction files (`AGENTS.md`, configured references) discovered for a
//! working directory, ordered from the outermost directory inward.

use crate::config::Config;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const FILE_NAMES: &[&str] = &["AGENTS.md", "PICOGENT.md", "CLAUDE.md"];

#[derive(Clone, Debug, Serialize)]
pub struct Instruction {
    pub path: PathBuf,
    pub content: String,
    /// Last path component, used as the label in the TUI.
    pub name: String,
}

pub fn discover(cwd: &Path) -> Vec<Instruction> {
    let mut dirs = Vec::new();
    let mut current = Some(cwd.to_path_buf());
    while let Some(dir) = current {
        dirs.push(dir.clone());
        current = dir.parent().map(Path::to_path_buf);
    }
    dirs.reverse();
    discover_in(&dirs)
}

pub fn discover_in(dirs: &[PathBuf]) -> Vec<Instruction> {
    let mut found = Vec::new();
    let mut seen = Vec::new();
    for dir in dirs {
        for name in FILE_NAMES {
            let path = dir.join(name);
            let Ok(content) = std::fs::read_to_string(&path) else { continue };
            let content = content.trim().to_string();
            if content.is_empty() {
                continue;
            }
            seen.push(name.to_string());
            found.push(Instruction {
                path,
                content,
                name: name.to_string(),
            });
            break;
        }
    }
    found
}

/// Extra instruction files configured through `instructions: [...]`, which may
/// be plain paths or glob patterns.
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
            for path in crate::util::glob_files(&PathBuf::from("."), entry, 200) {
                if let Some(instruction) = read(&path) {
                    found.push(instruction);
                }
            }
        }
    }
    found
}

pub fn content_hash(content: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(content.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Persist instruction value deltas to durable storage (
/// `instruction_blob` + `instruction_state`).
/// Only writes new `instruction_blob` rows for changed content; reuses existing blobs when unchanged.
/// Returns true if any delta was recorded.
pub fn persist_delta(
    session_id: &str,
    instructions: &[Instruction],
    store: &picogent_store::Store,
) -> crate::error::Result<bool> {
    let session_id_str = session_id.to_string();
    // Read previous instruction state to compute actual delta.
    let previous_state = store.get_instruction_state(&session_id_str)?;
    let previous_updated_ids: Vec<String> = previous_state
        .as_ref()
        .map(|ids_str| ids_str.split(',').map(String::from).filter(|s| !s.is_empty()).collect())
        .unwrap_or_default();

    let mut initial_blobs = Vec::new();
    let mut updated_blobs = Vec::new();
    let mut changed = false;
    for instr in instructions {
        let key = instr.name.clone();
        let hash = content_hash(&instr.content);
        // Check if this source has an existing blob with the same hash.
        let existing_blob_id = store.get_instruction_blob_id(&session_id_str, &key, &hash).ok().flatten();
        if let Some(id) = existing_blob_id {
            // Unchanged: reuse existing blob id for initial projection.
            initial_blobs.push(id.clone());
            // Only include in updated_blobs if it was previously updated.
            if previous_updated_ids.contains(&id) {
                updated_blobs.push(id);
            }
        } else {
            // Changed or new: generate new blob id and persist.
            let blob_id = crate::id::ascending();
            store.insert_instruction_blob(
                &blob_id,
                &session_id_str,
                &key,
                &hash,
                &instr.content,
                picogent_store::store::now_ms(),
            )?;
            initial_blobs.push(blob_id.clone());
            updated_blobs.push(blob_id);
            changed = true;
        }
    }
    // Update instruction_state with computed delta.
    let epoch_id = crate::id::ascending();
    let initial_ids = initial_blobs.join(",");
    let updated_ids = updated_blobs.join(",");
    // Frozen update text is set only when a freeze boundary exists (not implemented in basic delta).
    store.update_instruction_state(
        &session_id_str,
        &epoch_id,
        &initial_ids,
        &updated_ids,
        None,
        picogent_store::store::now_ms(),
    )?;
    if changed {
        tracing::trace!("instruction delta persisted for session {} ({} changed sources)", session_id_str, updated_blobs.len());
    }
    Ok(changed)
}

pub fn read(path: &Path) -> Option<Instruction> {
    let content = std::fs::read_to_string(path).ok()?;
    let content = content.trim().to_string();
    if content.is_empty() {
        return None;
    }
    Some(Instruction {
        path: path.to_path_buf(),
        content,
        name: path
            .file_name()
            .map(|name| name.to_string_lossy().to_string())
            .unwrap_or_default(),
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

        let found = discover(&nested);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].content, "root rules");
        assert_eq!(found[1].content, "app rules");
        assert_eq!(found[1].path, nested.join("AGENTS.md"));
    }
}
