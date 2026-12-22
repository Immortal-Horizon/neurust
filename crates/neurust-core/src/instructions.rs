//! Workspace-root and configured instruction files used to build session prompts.

use crate::config::Config;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};

const MAX_INSTRUCTION_DOCUMENT_BYTES: usize = crate::config::markdown::MAX_MARKDOWN_DOCUMENT_BYTES;
const MAX_INSTRUCTION_SET_BYTES: usize = crate::config::markdown::MAX_MARKDOWN_DOCUMENT_BYTES;
const MAX_INSTRUCTION_FILES: usize = 1024;
const MAX_IMPORT_DEPTH: usize = 16;

const IMPORT_PREFIX: &str = "<!-- instruction: import ";
const IMPORT_SUFFIX: &str = " -->";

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
    let mut found = Vec::new();
    for name in file_names(identity) {
        let path = cwd.join(&name);
        let Ok(metadata) = std::fs::symlink_metadata(&path) else { continue };
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            continue;
        }
        let Some(instruction) = read(&path) else { continue };
        found.push(instruction);
        break;
    }
    found
}

/// Discovers convention-based instructions through the session's workspace
/// capability. Only files at the workspace root participate in automatic
/// discovery; ancestors are outside the session's file boundary.
#[must_use]
pub fn discover_in_workspace(
    workspace_fs: &dyn crate::tool::WorkspaceFs,
    workspace_root: &Path,
    identity: &crate::identity::Identity,
) -> Vec<Instruction> {
    let mut found = Vec::new();
    for name in file_names(identity) {
        let Ok(relative) = crate::tool::WorkspacePath::new(&name) else { continue };
        if let Ok(metadata) = workspace_fs.metadata(&relative)
            && metadata.len > MAX_INSTRUCTION_DOCUMENT_BYTES as u64
        {
            tracing::warn!("workspace instruction {} exceeds the byte limit", name);
            continue;
        }
        let Ok(bytes) = workspace_fs.read_file(&relative) else { continue };
        if bytes.len() > MAX_INSTRUCTION_DOCUMENT_BYTES {
            tracing::warn!("workspace instruction {} exceeds the byte limit", name);
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else { continue };
        let content = crate::util::bom::split(text.trim()).text;
        if content.is_empty() {
            continue;
        }
        if !append_bounded(
            &mut found,
            Instruction { path: workspace_root.join(&name), content, name },
        ) {
            break;
        }
        break;
    }
    found
}

#[must_use]
pub fn discover_in(dirs: &[PathBuf], identity: &crate::identity::Identity) -> Vec<Instruction> {
    let mut found = Vec::new();
    let file_names = file_names(identity);
    for dir in dirs {
        for name in &file_names {
            let path = dir.join(name);
            let Some(content) = read_content(&path) else { continue };
            let content = content.trim();
            // An `AGENTS.md` saved by an editor that writes a marker is the most
            // likely BOM'd file in a repository, and it lands at the very front of
            // the system prompt. `trim` does not remove U+FEFF. It is not
            // whitespace in Rust, so without this the prompt began with an
            // invisible character that no amount of model reasoning accounts for.
            let content = crate::util::bom::split(content).text;
            if content.is_empty() {
                continue;
            }
            if !append_bounded(&mut found, Instruction { path, content, name: name.to_string() }) {
                return found;
            }
            break;
        }
    }
    found
}

/// Extra instruction files configured through `instructions: [...]`, which may
/// be plain paths or glob patterns. Relative paths are resolved from the most
/// specific configured directory toward the global asset directories.
#[must_use]
pub fn from_config(config: &Config) -> Vec<Instruction> {
    from_config_with_roots(config, &config.dirs)
}

/// Loads configured instructions from the supplied workspace and asset roots.
#[must_use]
pub fn from_config_with_roots(config: &Config, roots: &[PathBuf]) -> Vec<Instruction> {
    from_config_inner(config, roots, None)
}

/// Loads configured instructions through the workspace capability when the
/// resolved file is inside the session workspace. Other approved roots, such
/// as client-snapshotted user assets, continue to use their host-owned paths.
#[must_use]
pub fn from_config_with_workspace_fs(
    config: &Config,
    roots: &[PathBuf],
    workspace_root: &Path,
    workspace_fs: &dyn crate::tool::WorkspaceFs,
) -> Vec<Instruction> {
    from_config_inner(config, roots, Some((workspace_root, workspace_fs)))
}

fn from_config_inner(
    config: &Config,
    roots: &[PathBuf],
    workspace: Option<(&Path, &dyn crate::tool::WorkspaceFs)>,
) -> Vec<Instruction> {
    let mut found = Vec::new();
    'entries: for entry in &config.instructions {
        let path = Path::new(entry);
        let wildcard = entry.contains('*') || entry.contains('?') || entry.contains('[');
        if path.is_absolute() && !wildcard {
            for base in roots.iter().rev() {
                if let Some(instruction) = read_within(base, path, workspace) {
                    if !append_bounded(&mut found, instruction) {
                        break 'entries;
                    }
                    break;
                }
            }
            continue;
        }
        if !path.is_absolute()
            && path.components().any(|component| {
                matches!(
                    component,
                    std::path::Component::ParentDir
                        | std::path::Component::RootDir
                        | std::path::Component::Prefix(_)
                )
            })
        {
            continue;
        }

        for base in roots.iter().rev() {
            let (root, pattern) = if path.is_absolute() {
                let Ok(relative) = path.strip_prefix(base) else { continue };
                (base.as_path(), relative.to_string_lossy().into_owned())
            } else {
                (base.as_path(), entry.clone())
            };
            if wildcard {
                let matches = crate::util::glob_files(root, &pattern, 200);
                if matches.is_empty() {
                    continue;
                }
                for path in &matches {
                    if let Some(instruction) = read_within(root, path, workspace)
                        && !append_bounded(&mut found, instruction)
                    {
                        break 'entries;
                    }
                }
                break;
            }
            if let Some(instruction) = read_within(root, &base.join(entry), workspace) {
                if !append_bounded(&mut found, instruction) {
                    break 'entries;
                }
                break;
            }
        }
    }
    found
}

/// Exact absolute instruction paths outside configured roots.
///
/// Globs and relative paths never grant access outside an approved root. The
/// returned paths are canonical so consent is bound to the resolved file.
#[must_use]
pub fn external_config_paths(config: &Config, roots: &[PathBuf]) -> Vec<PathBuf> {
    let canonical_roots: Vec<_> =
        roots.iter().filter_map(|root| root.canonicalize().ok()).collect();
    let mut paths = Vec::new();
    for entry in &config.instructions {
        if entry.contains('*') || entry.contains('?') || entry.contains('[') {
            continue;
        }
        let candidate = Path::new(entry);
        if !candidate.is_absolute() {
            continue;
        }
        let Ok(path) = candidate.canonicalize() else { continue };
        if !path.is_file() || canonical_roots.iter().any(|root| path.starts_with(root)) {
            continue;
        }
        if !paths.contains(&path) {
            paths.push(path);
        }
    }
    paths
}

fn read_within(
    root: &Path,
    path: &Path,
    workspace: Option<(&Path, &dyn crate::tool::WorkspaceFs)>,
) -> Option<Instruction> {
    let root = root.canonicalize().ok()?;
    let path = path.canonicalize().ok()?;
    if !path.starts_with(&root) {
        return None;
    }
    if let Some((workspace_root, workspace_fs)) = workspace {
        let workspace_root = workspace_root.canonicalize().ok()?;
        if let Ok(relative) = path.strip_prefix(&workspace_root) {
            let relative = crate::tool::WorkspacePath::new(relative).ok()?;
            let bytes = workspace_fs.read_file(&relative).ok()?;
            if bytes.len() > MAX_INSTRUCTION_DOCUMENT_BYTES {
                tracing::warn!(
                    path = %path.display(),
                    limit = MAX_INSTRUCTION_DOCUMENT_BYTES,
                    "instruction file exceeds the byte limit"
                );
                return None;
            }
            let content = String::from_utf8(bytes).ok()?;
            let content = crate::util::bom::split(content.trim()).text;
            if content.is_empty() {
                return None;
            }
            let name = path.file_name().map(|name| name.to_string_lossy().to_string())?;
            return Some(Instruction { path, content, name });
        }
    }
    read(&path)
}

#[must_use]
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

/// Expands explicit imports declared in instruction documents.
///
/// The directive is deliberately narrow and easy to recognize:
/// `<!-- instruction: import path/to/file.md -->`. Imported paths are resolved
/// relative to the importing document, must remain under one of `roots`, and
/// are read through `workspace_fs` when they are inside the workspace. Imports
/// are depth-first, deterministic, bounded, and omitted from the rendered
/// source text after expansion.
pub fn expand_imports(
    instructions: Vec<Instruction>,
    roots: &[PathBuf],
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn crate::tool::WorkspaceFs>,
) -> Vec<Instruction> {
    let canonical_roots: Vec<PathBuf> =
        roots.iter().filter_map(|root| root.canonicalize().ok()).collect();
    let workspace_root = workspace_root.and_then(|root| root.canonicalize().ok());
    let mut output = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut visiting = Vec::new();
    for instruction in instructions {
        expand_one(
            instruction,
            &canonical_roots,
            workspace_root.as_deref(),
            workspace_fs,
            0,
            &mut seen,
            &mut visiting,
            &mut output,
        );
        if output.len() >= MAX_INSTRUCTION_FILES {
            break;
        }
    }
    limit_set(output)
}

#[allow(clippy::too_many_arguments)]
fn expand_one(
    mut instruction: Instruction,
    roots: &[PathBuf],
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn crate::tool::WorkspaceFs>,
    depth: usize,
    seen: &mut std::collections::HashSet<PathBuf>,
    visiting: &mut Vec<PathBuf>,
    output: &mut Vec<Instruction>,
) {
    if output.len() >= MAX_INSTRUCTION_FILES || depth > MAX_IMPORT_DEPTH {
        tracing::warn!(limit = MAX_IMPORT_DEPTH, "instruction import depth limit reached");
        return;
    }
    let canonical = instruction.path.canonicalize().unwrap_or_else(|_| instruction.path.clone());
    if visiting.contains(&canonical) {
        tracing::warn!(path = %canonical.display(), "instruction import cycle ignored");
        return;
    }
    if !seen.insert(canonical.clone()) {
        return;
    }
    visiting.push(canonical.clone());
    let (content, imports) = parse_imports(&instruction.content);
    instruction.content = content;
    if !instruction.content.trim().is_empty() {
        output.push(instruction.clone());
    }
    for relative in imports {
        if output.len() >= MAX_INSTRUCTION_FILES {
            break;
        }
        let Some(path) = resolve_import(&canonical, &relative, roots) else {
            tracing::warn!(source = %canonical.display(), import = %relative, "instruction import is outside approved roots");
            continue;
        };
        let Some(imported) = read_import(&path, workspace_root, workspace_fs) else {
            tracing::warn!(path = %path.display(), "instruction import could not be read");
            continue;
        };
        expand_one(
            imported,
            roots,
            workspace_root,
            workspace_fs,
            depth + 1,
            seen,
            visiting,
            output,
        );
    }
    visiting.pop();
}

fn parse_imports(content: &str) -> (String, Vec<String>) {
    let mut kept = String::with_capacity(content.len());
    let mut imports = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(IMPORT_PREFIX)
            && let Some(rest) = rest.strip_suffix(IMPORT_SUFFIX)
        {
            let value = rest.trim().trim_matches(['\'', '"']);
            if !value.is_empty() {
                imports.push(value.to_owned());
                continue;
            }
        }
        kept.push_str(line);
        kept.push('\n');
    }
    (kept.trim_end_matches('\n').to_owned(), imports)
}

fn resolve_import(source: &Path, relative: &str, roots: &[PathBuf]) -> Option<PathBuf> {
    let relative = Path::new(relative);
    if relative.is_absolute()
        || relative.components().any(|component| {
            matches!(
                component,
                std::path::Component::ParentDir
                    | std::path::Component::RootDir
                    | std::path::Component::Prefix(_)
            )
        })
    {
        return None;
    }
    let path = source.parent()?.join(relative).canonicalize().ok()?;
    if roots.iter().any(|root| path.starts_with(root)) && path.is_file() {
        Some(path)
    } else {
        None
    }
}

fn read_import(
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn crate::tool::WorkspaceFs>,
) -> Option<Instruction> {
    if let (Some(workspace_root), Some(workspace_fs)) = (workspace_root, workspace_fs)
        && let Ok(relative) = path.strip_prefix(workspace_root)
        && let Ok(relative) = crate::tool::WorkspacePath::new(relative)
        && let Ok(bytes) = workspace_fs.read_file(&relative)
    {
        if bytes.len() > MAX_INSTRUCTION_DOCUMENT_BYTES {
            return None;
        }
        let content = crate::util::bom::split(String::from_utf8(bytes).ok()?.trim()).text;
        return Some(Instruction {
            path: path.to_path_buf(),
            content,
            name: path.file_name()?.to_string_lossy().into_owned(),
        });
    }
    read(path)
}

fn read_content(path: &Path) -> Option<String> {
    let file = std::fs::File::open(path).ok()?;
    let mut bytes = Vec::new();
    file.take((MAX_INSTRUCTION_DOCUMENT_BYTES + 1) as u64).read_to_end(&mut bytes).ok()?;
    if bytes.len() > MAX_INSTRUCTION_DOCUMENT_BYTES {
        tracing::warn!(
            path = %path.display(),
            limit = MAX_INSTRUCTION_DOCUMENT_BYTES,
            "instruction file exceeds the byte limit"
        );
        return None;
    }
    String::from_utf8(bytes).ok()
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
    state: &dyn crate::log::State,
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
    state: &dyn crate::log::State,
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
    state: &dyn crate::log::State,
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
pub fn reset_epoch(session_id: &str, state: &dyn crate::log::State) -> crate::error::Result<()> {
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

#[must_use]
pub fn read(path: &Path) -> Option<Instruction> {
    let content = read_content(path)?;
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
    use crate::memory::Memory;

    struct InstructionWorkspaceFs(std::collections::HashMap<PathBuf, Vec<u8>>);

    impl crate::tool::WorkspaceFs for InstructionWorkspaceFs {
        fn metadata(
            &self,
            _path: &crate::tool::WorkspacePath,
        ) -> std::io::Result<crate::tool::WorkspaceMetadata> {
            Err(std::io::ErrorKind::Unsupported.into())
        }

        fn read_file(&self, path: &crate::tool::WorkspacePath) -> std::io::Result<Vec<u8>> {
            self.0.get(path.as_path()).cloned().ok_or_else(|| std::io::ErrorKind::NotFound.into())
        }

        fn read_dir(
            &self,
            _path: &crate::tool::WorkspacePath,
        ) -> std::io::Result<Vec<crate::tool::WorkspaceDirEntry>> {
            Err(std::io::ErrorKind::Unsupported.into())
        }

        fn create_dir_all(&self, _path: &crate::tool::WorkspacePath) -> std::io::Result<()> {
            Err(std::io::ErrorKind::Unsupported.into())
        }

        fn write_atomic(
            &self,
            _path: &crate::tool::WorkspacePath,
            _bytes: &[u8],
        ) -> std::io::Result<()> {
            Err(std::io::ErrorKind::Unsupported.into())
        }

        fn remove_file(&self, _path: &crate::tool::WorkspacePath) -> std::io::Result<()> {
            Err(std::io::ErrorKind::Unsupported.into())
        }

        fn rename(
            &self,
            _from: &crate::tool::WorkspacePath,
            _to: &crate::tool::WorkspacePath,
        ) -> std::io::Result<()> {
            Err(std::io::ErrorKind::Unsupported.into())
        }
    }

    #[test]
    fn workspace_discovery_uses_only_workspace_relative_instruction_names() {
        let fs = InstructionWorkspaceFs(std::collections::HashMap::from([(
            PathBuf::from("AGENTS.md"),
            b"\xef\xbb\xbfworkspace rules".to_vec(),
        )]));
        let root = Path::new("/session/workspace");

        let found = discover_in_workspace(&fs, root, &crate::identity::Identity::anonymous());

        assert_eq!(found.len(), 1);
        assert_eq!(found[0].path, root.join("AGENTS.md"));
        assert_eq!(found[0].content, "workspace rules");
    }

    #[test]
    fn automatic_discovery_stays_inside_the_workspace_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let nested = root.join("packages").join("app");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(root.join("AGENTS.md"), "root rules").unwrap();
        std::fs::write(nested.join("AGENTS.md"), "app rules").unwrap();
        std::fs::write(nested.join("CLAUDE.md"), "ignored").unwrap();

        let found = discover(&nested, &crate::identity::Identity::anonymous());
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].content, "app rules");
        assert_eq!(found[0].path, nested.join("AGENTS.md"));
    }

    #[test]
    fn configured_relative_instructions_resolve_from_materialized_asset_dirs() {
        let directory = tempfile::tempdir().unwrap();
        let project = directory.path().join("workspace");
        let assets = directory.path().join("config-assets");
        std::fs::create_dir(&project).unwrap();
        std::fs::create_dir_all(assets.join("guidance")).unwrap();
        std::fs::write(assets.join("guidance/guide.md"), "snapshotted guide").unwrap();
        let config = Config {
            instructions: vec!["guidance/guide.md".to_string()],
            dirs: vec![project, assets.clone()],
            ..Config::default()
        };

        let found = from_config(&config);

        assert_eq!(found.len(), 1);
        assert_eq!(found[0].path, assets.join("guidance/guide.md").canonicalize().unwrap());
        assert_eq!(found[0].content, "snapshotted guide");
    }

    #[test]
    fn configured_workspace_instructions_read_bytes_through_workspace_capability() {
        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::write(workspace.join("guide.md"), "host path bytes").unwrap();
        let workspace_fs = InstructionWorkspaceFs(std::collections::HashMap::from([(
            PathBuf::from("guide.md"),
            b"capability bytes".to_vec(),
        )]));
        let config = Config {
            instructions: vec!["guide.md".to_string()],
            dirs: vec![workspace.clone()],
            ..Config::default()
        };

        let found = from_config_with_workspace_fs(&config, &config.dirs, &workspace, &workspace_fs);

        assert_eq!(found.len(), 1);
        assert_eq!(found[0].content, "capability bytes");
    }

    #[cfg(unix)]
    #[test]
    fn configured_workspace_symlinks_use_internal_target_and_reject_external_target() {
        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        let outside = directory.path().join("outside");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(workspace.join("guide.md"), "host path bytes").unwrap();
        std::fs::write(outside.join("secret.md"), "external secret").unwrap();
        std::os::unix::fs::symlink("guide.md", workspace.join("internal-link.md")).unwrap();
        std::os::unix::fs::symlink(outside.join("secret.md"), workspace.join("external-link.md"))
            .unwrap();
        let workspace_fs = InstructionWorkspaceFs(std::collections::HashMap::from([(
            PathBuf::from("guide.md"),
            b"capability bytes".to_vec(),
        )]));
        let config = Config {
            instructions: vec!["internal-link.md".to_string(), "external-link.md".to_string()],
            dirs: vec![workspace.clone()],
            ..Config::default()
        };

        let found = from_config_with_workspace_fs(&config, &config.dirs, &workspace, &workspace_fs);

        assert_eq!(found.len(), 1);
        assert_eq!(found[0].path, workspace.join("guide.md").canonicalize().unwrap());
        assert_eq!(found[0].content, "capability bytes");
    }

    #[test]
    fn configured_instruction_file_read_is_bounded() {
        let directory = tempfile::tempdir().unwrap();
        let oversized = directory.path().join("oversized.md");
        std::fs::write(&oversized, vec![b'x'; MAX_INSTRUCTION_DOCUMENT_BYTES + 1]).unwrap();
        let config = Config {
            instructions: vec!["oversized.md".to_string()],
            dirs: vec![directory.path().to_path_buf()],
            ..Config::default()
        };

        assert!(from_config(&config).is_empty());
    }

    #[test]
    fn configured_instruction_globs_obey_a_total_byte_limit() {
        let directory = tempfile::tempdir().unwrap();
        let file_bytes = MAX_INSTRUCTION_SET_BYTES * 3 / 4;
        std::fs::write(directory.path().join("a.md"), vec![b'a'; file_bytes]).unwrap();
        std::fs::write(directory.path().join("b.md"), vec![b'b'; file_bytes]).unwrap();
        let config = Config {
            instructions: vec!["*.md".to_string()],
            dirs: vec![directory.path().to_path_buf()],
            ..Config::default()
        };

        let found = from_config(&config);

        assert_eq!(found.len(), 1);
        assert_eq!(found[0].content.len(), file_bytes);
    }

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

    #[test]
    fn configured_relative_instruction_parent_traversal_is_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        let outside = directory.path().join("outside");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("secret.md"), "outside content").unwrap();

        let config = Config {
            instructions: vec!["../outside/secret.md".to_string()],
            dirs: vec![workspace],
            ..Config::default()
        };

        assert!(from_config(&config).is_empty());
    }

    #[test]
    fn configured_absolute_instruction_paths_outside_config_dirs_are_rejected() {
        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        let outside = directory.path().join("outside");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let secret = outside.join("secret.md");
        std::fs::write(&secret, "outside content").unwrap();
        let config = Config {
            instructions: vec![secret.to_string_lossy().into_owned()],
            dirs: vec![workspace],
            ..Config::default()
        };

        assert!(from_config(&config).is_empty());
    }

    #[test]
    fn external_config_discovery_returns_only_exact_absolute_files_outside_roots() {
        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        let outside = directory.path().join("outside");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(&outside).unwrap();
        let internal = workspace.join("guide.md");
        let external = outside.join("guide.md");
        std::fs::write(&internal, "internal").unwrap();
        std::fs::write(&external, "external").unwrap();
        let config = Config {
            instructions: vec![
                internal.to_string_lossy().into_owned(),
                external.to_string_lossy().into_owned(),
                outside.join("*.md").to_string_lossy().into_owned(),
                "../outside/guide.md".to_string(),
            ],
            dirs: vec![workspace.clone()],
            ..Config::default()
        };

        assert_eq!(
            external_config_paths(&config, &[workspace]),
            vec![external.canonicalize().unwrap()]
        );
    }

    #[cfg(unix)]
    #[test]
    fn configured_relative_instruction_symlinks_cannot_escape_their_directory() {
        let directory = tempfile::tempdir().unwrap();
        let workspace = directory.path().join("workspace");
        let outside = directory.path().join("outside");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(outside.join("secret.md"), "outside content").unwrap();
        std::os::unix::fs::symlink(outside.join("secret.md"), workspace.join("external.md"))
            .unwrap();
        let config = Config {
            instructions: vec!["external.md".to_string()],
            dirs: vec![workspace],
            ..Config::default()
        };

        assert!(from_config(&config).is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn automatic_discovery_does_not_follow_a_link_outside_the_workspace() {
        let directory = tempfile::tempdir().unwrap();
        let parent = directory.path();
        let workspace = parent.join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::write(parent.join("AGENTS.md"), "parent rules").unwrap();
        std::os::unix::fs::symlink("../AGENTS.md", workspace.join("AGENTS.md")).unwrap();

        let found = discover(&workspace, &crate::identity::Identity::anonymous());

        assert!(found.is_empty());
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
            persist_delta("ses_1", &files, crate::memory::storage(&memory).state().as_ref())
                .unwrap(),
            "the first delta is a change"
        );
        let state = epoch("ses_1", crate::memory::storage(&memory).state().as_ref()).unwrap();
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
        persist_delta("ses_1", &files, crate::memory::storage(&memory).state().as_ref()).unwrap();

        let first_epoch =
            epoch("ses_1", crate::memory::storage(&memory).state().as_ref()).unwrap().epoch_id;
        for _ in 0..5 {
            assert!(
                !persist_delta("ses_1", &files, crate::memory::storage(&memory).state().as_ref())
                    .unwrap(),
                "a no-op step reported a change"
            );
        }
        assert_eq!(
            epoch("ses_1", crate::memory::storage(&memory).state().as_ref()).unwrap().epoch_id,
            first_epoch,
            "the epoch id churned without anything changing"
        );
        assert!(
            epoch("ses_1", crate::memory::storage(&memory).state().as_ref())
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
        persist_delta("ses_1", &both, crate::memory::storage(&memory).state().as_ref()).unwrap();

        // One file edited, the other not.
        let edited =
            vec![instruction("AGENTS.md", "use spaces"), instruction("CLAUDE.md", "be careful")];
        assert!(
            persist_delta("ses_1", &edited, crate::memory::storage(&memory).state().as_ref())
                .unwrap()
        );

        let state = epoch("ses_1", crate::memory::storage(&memory).state().as_ref()).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 1, "the untouched file left the baseline");
        assert_eq!(state.updated_blob_ids.len(), 1);
        assert_eq!(state.changed().len(), 1);
        assert!(!state.is_unchanged());

        // And it stays that way while the file stays edited.
        assert!(
            !persist_delta("ses_1", &edited, crate::memory::storage(&memory).state().as_ref())
                .unwrap()
        );
        let after = epoch("ses_1", crate::memory::storage(&memory).state().as_ref()).unwrap();
        assert_eq!(after.initial_blob_ids.len(), 1, "a settled edit must remain recorded");
        assert_eq!(after.changed().len(), 1);
    }

    /// A reset throws the baseline away; the next delta treats what is on disk as
    /// the new opening text rather than as a fresh set of edits.
    #[test]
    fn a_reset_makes_the_next_delta_an_opening_one_again() {
        let memory = memory();
        let files = vec![instruction("AGENTS.md", "use tabs")];
        persist_delta("ses_1", &files, crate::memory::storage(&memory).state().as_ref()).unwrap();
        reset_epoch("ses_1", crate::memory::storage(&memory).state().as_ref()).unwrap();
        assert!(
            epoch("ses_1", crate::memory::storage(&memory).state().as_ref())
                .unwrap()
                .initial_blob_ids
                .is_empty()
        );

        persist_delta("ses_1", &files, crate::memory::storage(&memory).state().as_ref()).unwrap();
        let state = epoch("ses_1", crate::memory::storage(&memory).state().as_ref()).unwrap();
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
        persist_delta("ses_1", &both, crate::memory::storage(&memory).state().as_ref()).unwrap();
        persist_delta(
            "ses_1",
            &[instruction("AGENTS.md", "use spaces"), instruction("CLAUDE.md", "be careful")],
            crate::memory::storage(&memory).state().as_ref(),
        )
        .unwrap();
        assert_eq!(
            epoch("ses_1", crate::memory::storage(&memory).state().as_ref())
                .unwrap()
                .changed()
                .len(),
            1
        );

        advance_epoch("ses_1", crate::memory::storage(&memory).state().as_ref(), render(&both))
            .unwrap();
        let state = epoch("ses_1", crate::memory::storage(&memory).state().as_ref()).unwrap();
        assert_eq!(state.initial_blob_ids.len(), 2);
        assert!(state.is_unchanged(), "a compaction is not a user edit");
        assert_eq!(state.frozen_update_text.as_deref(), Some(render(&both).as_str()));
    }

    #[test]
    fn imports_are_expanded_depth_first_and_directives_are_removed() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("AGENTS.md"),
            "root\n<!-- instruction: import nested/child.md -->\nafter",
        )
        .unwrap();
        std::fs::create_dir(root.path().join("nested")).unwrap();
        std::fs::write(
            root.path().join("nested/child.md"),
            "child\n<!-- instruction: import grandchild.md -->",
        )
        .unwrap();
        std::fs::write(root.path().join("nested/grandchild.md"), "grandchild").unwrap();

        let expanded = expand_imports(
            vec![read(&root.path().join("AGENTS.md")).unwrap()],
            &[root.path().to_path_buf()],
            None,
            None,
        );
        assert_eq!(expanded.len(), 3);
        assert_eq!(expanded[0].content, "root\nafter");
        assert_eq!(expanded[1].content, "child");
        assert_eq!(expanded[2].content, "grandchild");
    }

    #[test]
    fn imports_reject_traversal_and_cycles() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(
            root.path().join("one.md"),
            "one\n<!-- instruction: import two.md -->\n<!-- instruction: import ../outside.md -->",
        )
        .unwrap();
        std::fs::write(root.path().join("two.md"), "two\n<!-- instruction: import one.md -->")
            .unwrap();
        std::fs::write(root.path().join("outside.md"), "outside").unwrap();

        let expanded = expand_imports(
            vec![read(&root.path().join("one.md")).unwrap()],
            &[root.path().to_path_buf()],
            None,
            None,
        );
        assert_eq!(
            expanded.iter().map(|item| item.content.as_str()).collect::<Vec<_>>(),
            ["one", "two"]
        );
    }
}
