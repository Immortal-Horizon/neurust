//! Instruction files (`AGENTS.md`, configured references) discovered for a
//! working directory, ordered from the outermost directory inward.

use crate::config::Config;
use serde::Serialize;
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
