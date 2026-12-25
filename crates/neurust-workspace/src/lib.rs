//! Filesystem-backed project context discovery for Neurust hosts.
//!
//! The engine does not search a project implicitly. Add
//! [`FilesystemWorkspaceContext`] to a session manager when the host wants the
//! conventional instruction and skill discovery rules.

use neurust_core::command::{Command, CommandMeta};
use neurust_core::config::Config;
use neurust_core::identity::Identity;
use neurust_core::instructions::{self, Instruction};
use neurust_core::skill::Skill;
use neurust_core::tool::{WorkspaceFs, WorkspacePath};
use neurust_core::workspace::WorkspaceContextProvider;
use serde::Deserialize;
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

const MAX_SKILL_DOCUMENT_BYTES: usize = 4 * 1024 * 1024;
const MAX_SKILL_FRONTMATTER_BYTES: usize = 128 * 1024;
const MAX_INSTRUCTION_MATCHES: usize = 200;
const MAX_IMPORT_DEPTH: usize = 16;
const IMPORT_PREFIX: &str = "<!-- instruction: import ";
const IMPORT_SUFFIX: &str = " -->";

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct TomlSkillMetadata {
    name: Option<String>,
    description: Option<String>,
    tools: Vec<String>,
    autoinvoke: Option<bool>,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct YamlSkillMetadata {
    name: Option<String>,
    description: Option<String>,
    tools: Vec<String>,
    autoinvoke: Option<bool>,
}

struct ParsedSkill {
    name: Option<String>,
    description: Option<String>,
    tools: Vec<String>,
    autoinvoke: Option<bool>,
    instructions: String,
}

/// Loads one skill directory from ordinary filesystem paths.
#[must_use]
pub fn load_skill_directory(directory: &Path) -> Option<Skill> {
    load_skill_directory_with_capability(directory, None, None)
}

fn load_skill_directory_with_capability(
    directory: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Option<Skill> {
    let entry = ["SKILL.md", "skill.md", "index.md"]
        .into_iter()
        .map(|name| directory.join(name))
        .find(|path| is_regular_file(path, workspace_root, workspace_fs))?;
    let document = read_bounded_markdown(&entry, workspace_root, workspace_fs)?;
    let parsed = match parse_skill_document(&document) {
        Ok(parsed) => parsed,
        Err(error) => {
            tracing::warn!(path = %entry.display(), %error, "ignoring skill with invalid frontmatter");
            return None;
        }
    };

    if parsed.instructions.is_empty()
        && parsed.name.is_none()
        && parsed.description.is_none()
        && parsed.tools.is_empty()
    {
        return None;
    }
    let name = parsed
        .name
        .or_else(|| directory.file_name().map(|name| name.to_string_lossy().to_string()))
        .unwrap_or_else(|| "skill".to_string());
    let mut files = list_directory_files(directory, workspace_root, workspace_fs)?
        .into_iter()
        .filter(|path| path != &entry)
        .collect::<Vec<_>>();
    files.sort();
    Some(Skill {
        name,
        description: parsed.description.unwrap_or_default(),
        instructions: parsed.instructions,
        tools: parsed.tools,
        files,
        source: entry,
        autoinvoke: parsed.autoinvoke,
    })
}

fn read_bounded_markdown(
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Option<String> {
    let bytes = if uses_workspace_capability(path, workspace_root, workspace_fs) {
        let relative = workspace_relative(path, workspace_root, workspace_fs)?;
        let fs = workspace_fs?;
        if fs.metadata(&relative).ok()?.len > MAX_SKILL_DOCUMENT_BYTES as u64 {
            tracing::warn!(path = %path.display(), "ignoring oversized Markdown document");
            return None;
        }
        fs.read_file(&relative).ok()?
    } else {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .ok()?
            .take((MAX_SKILL_DOCUMENT_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .ok()?;
        bytes
    };
    if bytes.len() > MAX_SKILL_DOCUMENT_BYTES {
        tracing::warn!(path = %path.display(), "ignoring oversized Markdown document");
        return None;
    }
    String::from_utf8(bytes).ok()
}

fn workspace_relative(
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Option<WorkspacePath> {
    workspace_fs?;
    let relative = path.strip_prefix(workspace_root?).ok()?;
    WorkspacePath::new(relative).ok()
}

fn uses_workspace_capability(
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> bool {
    workspace_fs.is_some() && workspace_root.is_some_and(|root| path.starts_with(root))
}

fn is_regular_file(
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> bool {
    if uses_workspace_capability(path, workspace_root, workspace_fs) {
        let Some(relative) = workspace_relative(path, workspace_root, workspace_fs) else {
            return false;
        };
        return workspace_fs
            .and_then(|fs| fs.metadata(&relative).ok())
            .is_some_and(|metadata| metadata.kind == neurust_core::tool::WorkspaceEntryKind::File);
    }
    std::fs::symlink_metadata(path)
        .is_ok_and(|metadata| metadata.is_file() && !metadata.file_type().is_symlink())
}

fn list_skill_directories(
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Vec<PathBuf> {
    if uses_workspace_capability(path, workspace_root, workspace_fs) {
        let Some(relative) = workspace_relative(path, workspace_root, workspace_fs) else {
            return Vec::new();
        };
        let Some(fs) = workspace_fs else { return Vec::new() };
        return fs
            .read_dir(&relative)
            .unwrap_or_default()
            .into_iter()
            .filter(|entry| {
                entry.metadata.kind == neurust_core::tool::WorkspaceEntryKind::Directory
            })
            .map(|entry| path.join(entry.name))
            .collect();
    }
    let Ok(entries) = std::fs::read_dir(path) else { return Vec::new() };
    entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            std::fs::symlink_metadata(&path)
                .is_ok_and(|metadata| metadata.is_dir() && !metadata.file_type().is_symlink())
                .then_some(path)
        })
        .collect()
}

fn list_directory_files(
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Option<Vec<PathBuf>> {
    if uses_workspace_capability(path, workspace_root, workspace_fs) {
        let relative = workspace_relative(path, workspace_root, workspace_fs)?;
        let fs = workspace_fs?;
        return Some(
            fs.read_dir(&relative)
                .ok()?
                .into_iter()
                .filter(|entry| entry.metadata.kind == neurust_core::tool::WorkspaceEntryKind::File)
                .map(|entry| path.join(entry.name))
                .collect(),
        );
    }
    Some(
        std::fs::read_dir(path)
            .ok()?
            .flatten()
            .filter_map(|entry| {
                let path = entry.path();
                std::fs::symlink_metadata(&path)
                    .is_ok_and(|metadata| metadata.is_file() && !metadata.file_type().is_symlink())
                    .then_some(path)
            })
            .collect(),
    )
}

fn parse_skill_document(document: &str) -> Result<ParsedSkill, String> {
    let normalized = document.strip_prefix('\u{feff}').unwrap_or(document);
    let leading = normalized.trim_start_matches(['\n', '\r']);
    if leading.starts_with("+++") {
        let parsed = neurust_core::config::markdown::parse_toml(document);
        let metadata = parsed
            .data
            .deserialize::<TomlSkillMetadata>()
            .map_err(|_| "invalid TOML skill frontmatter".to_owned())?;
        return Ok(ParsedSkill {
            name: metadata.name,
            description: metadata.description,
            tools: metadata.tools,
            autoinvoke: metadata.autoinvoke,
            instructions: parsed.body,
        });
    }
    if !leading.starts_with("---\n") && !leading.starts_with("---\r\n") {
        return Ok(ParsedSkill {
            name: None,
            description: None,
            tools: Vec::new(),
            autoinvoke: None,
            instructions: normalized.trim().to_owned(),
        });
    }

    let (frontmatter, body) = split_frontmatter(leading, "---")?;
    if frontmatter.len() > MAX_SKILL_FRONTMATTER_BYTES {
        return Err("skill YAML frontmatter exceeds its size limit".into());
    }
    let metadata = if frontmatter.trim().is_empty() {
        YamlSkillMetadata::default()
    } else {
        serde_saphyr::from_str_with_options(frontmatter, yaml_options())
            .map_err(|_| "invalid YAML skill frontmatter".to_owned())?
    };
    Ok(ParsedSkill {
        name: metadata.name,
        description: metadata.description,
        tools: metadata.tools,
        autoinvoke: metadata.autoinvoke,
        instructions: body,
    })
}

fn split_frontmatter<'a>(document: &'a str, fence: &str) -> Result<(&'a str, String), String> {
    let (_, after_opening) =
        document.split_once('\n').ok_or("missing closing skill frontmatter fence")?;
    let mut offset = 0;
    for line in after_opening.split_inclusive('\n') {
        if line.trim_end_matches(['\n', '\r']).trim_end() == fence {
            return Ok((
                &after_opening[..offset],
                after_opening[offset + line.len()..].trim().to_owned(),
            ));
        }
        offset += line.len();
    }
    Err("missing closing skill frontmatter fence".into())
}

fn yaml_options() -> serde_saphyr::Options {
    serde_saphyr::options! {
        reject_unsupported_tags: true,
        budget: serde_saphyr::budget! {
            max_events: 8_192,
            max_aliases: 64,
            max_anchors: 64,
            max_recorded_anchor_events: 8_192,
            max_recorded_anchor_bytes: 128 * 1024,
            max_depth: 32,
            max_documents: 1,
            max_nodes: 4_096,
            max_total_scalar_bytes: 128 * 1024,
            max_merge_keys: 256,
        },
    }
}

/// Conventional filesystem discovery used by coding-oriented applications.
#[derive(Clone, Copy, Debug, Default)]
pub struct FilesystemWorkspaceContext;

fn instruction_from_bytes(path: &Path, bytes: Vec<u8>) -> Option<Instruction> {
    if bytes.len() > neurust_core::instructions::MAX_INSTRUCTION_DOCUMENT_BYTES {
        tracing::warn!(path = %path.display(), "instruction file exceeds the byte limit");
        return None;
    }
    let content = strip_instruction_bom(String::from_utf8(bytes).ok()?.trim());
    if content.is_empty() {
        return None;
    }
    Some(Instruction {
        path: path.to_path_buf(),
        content,
        name: path.file_name()?.to_string_lossy().into_owned(),
    })
}

fn strip_instruction_bom(text: &str) -> String {
    text.strip_prefix('\u{feff}').unwrap_or(text).to_owned()
}

fn read_instruction_within(
    root: &Path,
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Option<Instruction> {
    if let (Some(workspace_root), Some(workspace_fs)) = (workspace_root, workspace_fs)
        && root.starts_with(workspace_root)
    {
        if !path.starts_with(root) {
            return None;
        }
        let relative = WorkspacePath::new(path.strip_prefix(workspace_root).ok()?).ok()?;
        let metadata = workspace_fs.metadata(&relative).ok()?;
        if metadata.kind != neurust_core::tool::WorkspaceEntryKind::File
            || metadata.len > neurust_core::instructions::MAX_INSTRUCTION_DOCUMENT_BYTES as u64
        {
            return None;
        }
        return instruction_from_bytes(path, workspace_fs.read_file(&relative).ok()?);
    }

    let canonical_root = root.canonicalize().ok()?;
    let canonical_path = path.canonicalize().ok()?;
    if !canonical_path.starts_with(&canonical_root)
        || !std::fs::symlink_metadata(&canonical_path).ok()?.is_file()
    {
        return None;
    }
    let mut bytes = Vec::new();
    std::fs::File::open(&canonical_path)
        .ok()?
        .take((neurust_core::instructions::MAX_INSTRUCTION_DOCUMENT_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    instruction_from_bytes(&canonical_path, bytes)
}

fn workspace_glob_files(
    root: &Path,
    pattern: &str,
    workspace_root: &Path,
    workspace_fs: &dyn WorkspaceFs,
) -> Vec<PathBuf> {
    let Ok(root_relative) = root.strip_prefix(workspace_root) else { return Vec::new() };
    let Ok(root_capability) = WorkspacePath::new(root_relative) else { return Vec::new() };
    let Some(matcher) = instruction_matcher(pattern) else { return Vec::new() };
    let mut pending =
        std::collections::VecDeque::from([(root.to_path_buf(), root_capability, 0usize)]);
    let mut files = Vec::new();
    let mut ignore_files = Vec::new();
    let mut visited_entries = 0usize;
    while let Some((directory, relative, depth)) = pending.pop_front() {
        if depth > 64 || visited_entries >= 20_000 {
            break;
        }
        let Ok(entries) = workspace_fs.read_dir(&relative) else { continue };
        let mut entries = entries;
        entries.sort_by(|left, right| left.name.cmp(&right.name));
        for entry in entries {
            visited_entries += 1;
            if visited_entries > 20_000 {
                break;
            }
            let path = directory.join(&entry.name);
            if entry.name == ".gitignore" {
                let relative = path.strip_prefix(workspace_root).ok();
                if let Some(relative) =
                    relative.and_then(|relative| WorkspacePath::new(relative).ok())
                    && entry.metadata.len <= 1024 * 1024
                    && let Ok(bytes) = workspace_fs.read_file(&relative)
                    && bytes.len() <= 1024 * 1024
                    && let Ok(text) = String::from_utf8(bytes)
                {
                    ignore_files.push((path, text));
                }
                continue;
            }
            if entry.name.to_str().is_some_and(|name| name.starts_with('.')) {
                continue;
            }
            match entry.metadata.kind {
                neurust_core::tool::WorkspaceEntryKind::Directory => {
                    if let Ok(child) =
                        WorkspacePath::new(path.strip_prefix(workspace_root).unwrap_or(&path))
                    {
                        pending.push_back((path, child, depth + 1));
                    }
                }
                neurust_core::tool::WorkspaceEntryKind::File => {
                    let Ok(candidate) = path.strip_prefix(root) else { continue };
                    if matcher.is_match(candidate) {
                        files.push(path);
                    }
                }
                neurust_core::tool::WorkspaceEntryKind::Symlink
                | neurust_core::tool::WorkspaceEntryKind::Other => {}
            }
        }
    }
    files.sort();
    if !ignore_files.is_empty() {
        let mut builder = ignore::gitignore::GitignoreBuilder::new(workspace_root);
        for (path, contents) in ignore_files {
            for line in contents.lines() {
                let _ = builder.add_line(Some(path.clone()), line);
            }
        }
        if let Ok(ignore) = builder.build() {
            files.retain(|path| !ignore.matched_path_or_any_parents(path, false).is_ignore());
        }
    }
    files.truncate(MAX_INSTRUCTION_MATCHES);
    files
}

fn instruction_matcher(pattern: &str) -> Option<globset::GlobMatcher> {
    let normalized = pattern.trim_start_matches("./").replace('\\', "/");
    [normalized.clone(), format!("**/{normalized}")]
        .into_iter()
        .find_map(|candidate| globset::Glob::new(&candidate).ok())
        .map(|glob| glob.compile_matcher())
}

fn configured_instruction_matches(
    root: &Path,
    pattern: &str,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Vec<PathBuf> {
    if let (Some(workspace_root), Some(workspace_fs)) = (workspace_root, workspace_fs)
        && root.starts_with(workspace_root)
    {
        return workspace_glob_files(root, pattern, workspace_root, workspace_fs);
    }

    let Some(matcher) = instruction_matcher(pattern) else { return Vec::new() };
    ignore::WalkBuilder::new(root)
        .hidden(true)
        .git_ignore(true)
        .require_git(false)
        .follow_links(false)
        .max_depth(None)
        .build()
        .filter_map(Result::ok)
        .filter(|entry| entry.file_type().is_some_and(|kind| kind.is_file()))
        .filter(|entry| {
            entry.path() != root
                && matcher.is_match(entry.path().strip_prefix(root).unwrap_or(entry.path()))
        })
        .take(MAX_INSTRUCTION_MATCHES)
        .map(|entry| entry.into_path())
        .collect()
}

fn load_configured_instructions(
    config: &Config,
    roots: &[PathBuf],
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Vec<Instruction> {
    let mut found = Vec::new();
    'entries: for entry in &config.instructions {
        let path = Path::new(entry);
        let wildcard = entry.contains('*') || entry.contains('?') || entry.contains('[');
        if path.is_absolute() && !wildcard {
            for root in roots.iter().rev() {
                if let Some(instruction) =
                    read_instruction_within(root, path, workspace_root, workspace_fs)
                {
                    if !instructions::append_bounded(&mut found, instruction) {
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
        for root in roots.iter().rev() {
            let (search_root, pattern) = if path.is_absolute() {
                let Ok(relative) = path.strip_prefix(root) else { continue };
                (root.as_path(), relative.to_string_lossy().into_owned())
            } else {
                (root.as_path(), entry.clone())
            };
            if wildcard {
                let matches = configured_instruction_matches(
                    search_root,
                    &pattern,
                    workspace_root,
                    workspace_fs,
                );
                if matches.is_empty() {
                    continue;
                }
                for matched in matches {
                    if let Some(instruction) =
                        read_instruction_within(search_root, &matched, workspace_root, workspace_fs)
                        && !instructions::append_bounded(&mut found, instruction)
                    {
                        break 'entries;
                    }
                }
                break;
            }
            if let Some(instruction) =
                read_instruction_within(root, &root.join(entry), workspace_root, workspace_fs)
            {
                if !instructions::append_bounded(&mut found, instruction) {
                    break 'entries;
                }
                break;
            }
        }
    }
    found
}

fn external_config_instruction_paths(config: &Config, roots: &[PathBuf]) -> Vec<PathBuf> {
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

fn read_external_instruction(path: &Path) -> Option<Instruction> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .ok()?
        .take((neurust_core::instructions::MAX_INSTRUCTION_DOCUMENT_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    instruction_from_bytes(path, bytes)
}

fn expand_instruction_imports(
    instructions: Vec<Instruction>,
    roots: &[PathBuf],
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Vec<Instruction> {
    let canonical_roots = roots.to_vec();
    let mut output = Vec::new();
    let mut seen = HashSet::new();
    let mut visiting = Vec::new();
    for instruction in instructions {
        expand_instruction(
            instruction,
            &canonical_roots,
            workspace_root,
            workspace_fs,
            0,
            &mut seen,
            &mut visiting,
            &mut output,
        );
        if output.len() >= neurust_core::instructions::MAX_INSTRUCTION_FILES {
            break;
        }
    }
    instructions::limit_set(output)
}

#[allow(clippy::too_many_arguments)]
fn expand_instruction(
    mut instruction: Instruction,
    roots: &[PathBuf],
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
    depth: usize,
    seen: &mut HashSet<PathBuf>,
    visiting: &mut Vec<PathBuf>,
    output: &mut Vec<Instruction>,
) {
    if output.len() >= neurust_core::instructions::MAX_INSTRUCTION_FILES || depth > MAX_IMPORT_DEPTH
    {
        return;
    }
    let canonical = if workspace_root.is_some_and(|root| instruction.path.starts_with(root)) {
        instruction.path.clone()
    } else {
        instruction.path.canonicalize().unwrap_or_else(|_| instruction.path.clone())
    };
    if visiting.contains(&canonical) || !seen.insert(canonical.clone()) {
        return;
    }
    visiting.push(canonical.clone());
    let (content, imports) = parse_instruction_imports(&instruction.content);
    instruction.content = content;
    if !instruction.content.trim().is_empty() {
        output.push(instruction.clone());
    }
    for relative in imports {
        if output.len() >= neurust_core::instructions::MAX_INSTRUCTION_FILES {
            break;
        }
        let Some(path) =
            resolve_instruction_import(&canonical, &relative, roots, workspace_root, workspace_fs)
        else {
            continue;
        };
        let Some(imported) = roots
            .iter()
            .find_map(|root| read_instruction_within(root, &path, workspace_root, workspace_fs))
        else {
            continue;
        };
        expand_instruction(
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

fn parse_instruction_imports(content: &str) -> (String, Vec<String>) {
    let mut kept = String::with_capacity(content.len());
    let mut imports = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(value) =
            trimmed.strip_prefix(IMPORT_PREFIX).and_then(|rest| rest.strip_suffix(IMPORT_SUFFIX))
        {
            let value = value.trim().trim_matches(['\'', '"']);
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

fn resolve_instruction_import(
    source: &Path,
    relative: &str,
    roots: &[PathBuf],
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Option<PathBuf> {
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
    let candidate = source.parent()?.join(relative);
    if let (Some(workspace_root), Some(workspace_fs)) = (workspace_root, workspace_fs)
        && candidate.starts_with(workspace_root)
        && roots.iter().any(|root| candidate.starts_with(root))
    {
        let relative = WorkspacePath::new(candidate.strip_prefix(workspace_root).ok()?).ok()?;
        let metadata = workspace_fs.metadata(&relative).ok()?;
        return (metadata.kind == neurust_core::tool::WorkspaceEntryKind::File)
            .then_some(candidate);
    }
    let candidate = candidate.canonicalize().ok()?;
    (roots.iter().any(|root| root.canonicalize().is_ok_and(|root| candidate.starts_with(root)))
        && candidate.is_file())
    .then_some(candidate)
}

impl WorkspaceContextProvider for FilesystemWorkspaceContext {
    fn discover_configured_instructions(
        &self,
        config: &Config,
        asset_roots: &[PathBuf],
        workspace_root: Option<&Path>,
        workspace_fs: Option<&dyn WorkspaceFs>,
    ) -> Vec<Instruction> {
        load_configured_instructions(config, asset_roots, workspace_root, workspace_fs)
    }

    fn external_instruction_paths(&self, config: &Config, asset_roots: &[PathBuf]) -> Vec<PathBuf> {
        external_config_instruction_paths(config, asset_roots)
    }

    fn read_external_instruction(&self, path: &Path) -> Option<Instruction> {
        read_external_instruction(path)
    }

    fn expand_instruction_imports(
        &self,
        instructions: Vec<Instruction>,
        asset_roots: &[PathBuf],
        workspace_root: Option<&Path>,
        workspace_fs: Option<&dyn WorkspaceFs>,
    ) -> Vec<Instruction> {
        expand_instruction_imports(instructions, asset_roots, workspace_root, workspace_fs)
    }

    fn discover_skills(
        &self,
        cwd: &Path,
        workspace_root: &Path,
        identity: &Identity,
        asset_roots: &[PathBuf],
        workspace_fs: Option<&dyn WorkspaceFs>,
    ) -> Vec<Skill> {
        let mut roots = vec![cwd.to_path_buf(), workspace_root.to_path_buf()];
        roots.extend(asset_roots.iter().cloned());

        let mut seen = HashSet::new();
        let mut skills = Vec::new();
        for root in roots {
            for directory in [root.join("skills"), root.join(identity.project_dir()).join("skills")]
            {
                let mut directories =
                    list_skill_directories(&directory, Some(workspace_root), workspace_fs);
                directories.sort();
                for directory in directories {
                    if let Some(skill) = load_skill_directory_with_capability(
                        &directory,
                        Some(workspace_root),
                        workspace_fs,
                    ) && seen.insert(skill.name.clone())
                    {
                        skills.push(skill);
                    }
                }
            }
        }
        skills
    }

    fn discover_project_instructions(
        &self,
        cwd: &Path,
        workspace_root: &Path,
        identity: &Identity,
        workspace_fs: Option<&dyn WorkspaceFs>,
    ) -> Vec<Instruction> {
        let names = instruction_names(identity);
        for name in names {
            let instruction = match workspace_fs {
                Some(fs) => {
                    let Ok(relative) = WorkspacePath::new(&name) else { continue };
                    if let Ok(metadata) = fs.metadata(&relative)
                        && metadata.len > 4 * 1024 * 1024
                    {
                        continue;
                    }
                    let Ok(bytes) = fs.read_file(&relative) else { continue };
                    if bytes.len() > 4 * 1024 * 1024 {
                        continue;
                    }
                    let Ok(text) = String::from_utf8(bytes) else { continue };
                    let content = strip_instruction_bom(text.trim());
                    (!content.is_empty()).then(|| Instruction {
                        path: workspace_root.join(&name),
                        name,
                        content,
                    })
                }
                None => discover_local_instruction(cwd, identity),
            };
            if let Some(instruction) = instruction {
                return vec![instruction];
            }
        }
        Vec::new()
    }
}

fn instruction_names(identity: &Identity) -> [String; 3] {
    [
        "AGENTS.md".to_owned(),
        format!("{}.md", identity.name().to_uppercase()),
        "CLAUDE.md".to_owned(),
    ]
}

fn discover_local_instruction(cwd: &Path, identity: &Identity) -> Option<Instruction> {
    for name in instruction_names(identity) {
        let path = cwd.join(&name);
        let Ok(metadata) = std::fs::symlink_metadata(&path) else { continue };
        if metadata.file_type().is_symlink() || !metadata.is_file() {
            continue;
        }
        if let Some(instruction) = read_external_instruction(&path) {
            return Some(instruction);
        }
    }
    None
}

/// Finds user-defined commands in the workspace and additional host-selected
/// roots. The closest workspace command wins on a duplicate name.
#[must_use]
pub fn discover_commands(
    cwd: &Path,
    workspace_root: &Path,
    identity: &Identity,
    additional_roots: &[PathBuf],
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Vec<neurust_core::command::Command> {
    let mut roots = vec![cwd.to_path_buf(), workspace_root.to_path_buf()];
    roots.extend(additional_roots.iter().cloned());

    let mut seen = HashSet::new();
    let mut commands = Vec::new();
    for root in roots {
        for command in load_commands_from_root(&root, identity, workspace_root, workspace_fs) {
            if seen.insert(command.name.clone()) {
                commands.push(command);
            }
        }
    }
    commands
}

fn load_commands_from_root(
    root: &Path,
    identity: &Identity,
    workspace_root: &Path,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Vec<Command> {
    let directories = [
        root.join("commands"),
        root.join("command"),
        root.join(identity.project_dir()).join("commands"),
    ];
    let mut seen = HashSet::new();
    let mut commands = Vec::new();
    for base in directories {
        let mut found = Vec::new();
        walk_commands(&base, &base, workspace_root, workspace_fs, &mut found);
        found.sort_by(|left, right: &Command| left.name.cmp(&right.name));
        for command in found {
            if seen.insert(command.name.clone()) {
                commands.push(command);
            }
        }
    }
    commands
}

fn walk_commands(
    base: &Path,
    directory: &Path,
    workspace_root: &Path,
    workspace_fs: Option<&dyn WorkspaceFs>,
    found: &mut Vec<Command>,
) {
    let mut paths = list_command_children(directory, Some(workspace_root), workspace_fs);
    paths.sort_by(|left, right| left.0.cmp(&right.0));
    for (path, kind) in paths {
        if kind == neurust_core::tool::WorkspaceEntryKind::Directory {
            walk_commands(base, &path, workspace_root, workspace_fs, found);
            continue;
        }
        if kind != neurust_core::tool::WorkspaceEntryKind::File
            || path.extension().and_then(std::ffi::OsStr::to_str) != Some("md")
        {
            continue;
        }
        let Some(name) = command_name(base, &path) else { continue };
        if let Some(command) = load_command_file(&name, &path, Some(workspace_root), workspace_fs) {
            found.push(command);
        }
    }
}

fn list_command_children(
    directory: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Vec<(PathBuf, neurust_core::tool::WorkspaceEntryKind)> {
    if uses_workspace_capability(directory, workspace_root, workspace_fs) {
        let Some(relative) = workspace_relative(directory, workspace_root, workspace_fs) else {
            return Vec::new();
        };
        let Some(fs) = workspace_fs else { return Vec::new() };
        return fs
            .read_dir(&relative)
            .unwrap_or_default()
            .into_iter()
            .map(|entry| (directory.join(entry.name), entry.metadata.kind))
            .collect();
    }
    let Ok(entries) = std::fs::read_dir(directory) else { return Vec::new() };
    entries
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let metadata = std::fs::symlink_metadata(&path).ok()?;
            if metadata.file_type().is_symlink() {
                return None;
            }
            let kind = if metadata.is_dir() {
                neurust_core::tool::WorkspaceEntryKind::Directory
            } else if metadata.is_file() {
                neurust_core::tool::WorkspaceEntryKind::File
            } else {
                neurust_core::tool::WorkspaceEntryKind::Other
            };
            Some((path, kind))
        })
        .collect()
}

fn command_name(base: &Path, path: &Path) -> Option<String> {
    let relative = path.strip_prefix(base).ok()?;
    let with_suffix = relative.to_string_lossy().replace('\\', "/");
    let name = with_suffix.strip_suffix(".md")?;
    (!name.is_empty()).then(|| name.to_owned())
}

fn load_command_file(
    name: &str,
    path: &Path,
    workspace_root: Option<&Path>,
    workspace_fs: Option<&dyn WorkspaceFs>,
) -> Option<Command> {
    let text = read_bounded_markdown(path, workspace_root, workspace_fs)?;
    let parsed = neurust_core::config::markdown::parse_toml(&text);
    let metadata: CommandMeta = match parsed.data.deserialize() {
        Ok(metadata) => metadata,
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "ignoring command with invalid frontmatter");
            return None;
        }
    };
    let template = parsed.body.trim().to_owned();
    if template.is_empty() {
        return None;
    }
    Some(Command {
        name: name.to_owned(),
        description: metadata.description.unwrap_or_default(),
        template,
        agent: metadata.agent,
        model: metadata.model,
        subagent: metadata.subagent.unwrap_or(false),
        source: path.to_path_buf(),
    })
}

#[cfg(test)]
mod tests {
    use super::{FilesystemWorkspaceContext, WorkspaceContextProvider, discover_commands};
    use neurust_core::config::Config;
    use neurust_core::identity::Identity;
    use neurust_core::instructions::Instruction;
    use neurust_core::tool::{
        WorkspaceDirEntry, WorkspaceEntryKind, WorkspaceFs, WorkspaceMetadata, WorkspacePath,
    };
    use std::collections::HashMap;
    use std::io;
    use std::path::PathBuf;

    struct MemoryFs(HashMap<PathBuf, Vec<u8>>);
    impl WorkspaceFs for MemoryFs {
        fn metadata(&self, path: &WorkspacePath) -> io::Result<WorkspaceMetadata> {
            if let Some(bytes) = self.0.get(path.as_path()) {
                return Ok(WorkspaceMetadata {
                    kind: WorkspaceEntryKind::File,
                    len: bytes.len() as u64,
                });
            }
            self.0
                .keys()
                .any(|candidate| candidate.starts_with(path.as_path()))
                .then_some(WorkspaceMetadata { kind: WorkspaceEntryKind::Directory, len: 0 })
                .ok_or_else(|| io::ErrorKind::NotFound.into())
        }
        fn read_file(&self, path: &WorkspacePath) -> io::Result<Vec<u8>> {
            self.0.get(path.as_path()).cloned().ok_or_else(|| io::ErrorKind::NotFound.into())
        }
        fn read_dir(&self, path: &WorkspacePath) -> io::Result<Vec<WorkspaceDirEntry>> {
            let mut entries = HashMap::new();
            for candidate in self.0.keys() {
                let Ok(relative) = candidate.strip_prefix(path.as_path()) else { continue };
                let Some(name) =
                    relative.components().next().map(|component| component.as_os_str())
                else {
                    continue;
                };
                let name = name.to_os_string();
                let child = path.as_path().join(&name);
                let metadata = if self.0.contains_key(&child) {
                    WorkspaceMetadata {
                        kind: WorkspaceEntryKind::File,
                        len: self.0[&child].len() as u64,
                    }
                } else {
                    WorkspaceMetadata { kind: WorkspaceEntryKind::Directory, len: 0 }
                };
                entries.insert(name, metadata);
            }
            Ok(entries
                .into_iter()
                .map(|(name, metadata)| WorkspaceDirEntry { name, metadata })
                .collect())
        }
        fn create_dir_all(&self, _path: &WorkspacePath) -> io::Result<()> {
            Err(io::ErrorKind::Unsupported.into())
        }
        fn write_atomic(&self, _path: &WorkspacePath, _bytes: &[u8]) -> io::Result<()> {
            Err(io::ErrorKind::Unsupported.into())
        }
        fn remove_file(&self, _path: &WorkspacePath) -> io::Result<()> {
            Err(io::ErrorKind::Unsupported.into())
        }
        fn rename(&self, _from: &WorkspacePath, _to: &WorkspacePath) -> io::Result<()> {
            Err(io::ErrorKind::Unsupported.into())
        }
    }

    #[test]
    fn configured_instruction_files_are_loaded_by_the_optional_workspace_adapter() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().join("assets");
        std::fs::create_dir_all(root.join("guides")).unwrap();
        std::fs::write(root.join("guides/agent.md"), "asset instructions").unwrap();
        let config =
            Config { instructions: vec!["guides/agent.md".to_owned()], ..Config::default() };

        let found = FilesystemWorkspaceContext.discover_configured_instructions(
            &config,
            std::slice::from_ref(&root),
            None,
            None,
        );

        assert_eq!(found.len(), 1);
        assert_eq!(found[0].content, "asset instructions");
        assert!(found[0].path.ends_with("guides/agent.md"));
    }

    #[test]
    fn workspace_instruction_globs_use_only_capability_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().to_path_buf();
        std::fs::create_dir_all(root.join("nested")).unwrap();
        std::fs::write(root.join("nested/guide.md"), "host path contents").unwrap();
        let fs = MemoryFs(HashMap::from([
            (PathBuf::from("root.md"), b"capability root".to_vec()),
            (PathBuf::from("nested/guide.md"), b"capability nested".to_vec()),
            (PathBuf::from("nested/keep.md"), b"capability kept".to_vec()),
            (PathBuf::from("nested/.gitignore"), b"guide.md\n".to_vec()),
        ]));
        let config = Config { instructions: vec!["**/*.md".to_owned()], ..Config::default() };

        let found = FilesystemWorkspaceContext.discover_configured_instructions(
            &config,
            std::slice::from_ref(&root),
            Some(&root),
            Some(&fs),
        );

        assert_eq!(
            found.iter().map(|item| item.content.as_str()).collect::<Vec<_>>(),
            ["capability kept", "capability root"]
        );
    }

    #[test]
    fn instruction_imports_are_expanded_through_the_workspace_capability() {
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path().to_path_buf();
        let fs = MemoryFs(HashMap::from([
            (
                PathBuf::from("AGENTS.md"),
                b"root\n<!-- instruction: import nested/child.md -->\nafter".to_vec(),
            ),
            (PathBuf::from("nested/child.md"), b"child".to_vec()),
        ]));
        let source = Instruction {
            path: root.join("AGENTS.md"),
            content: "root\n<!-- instruction: import nested/child.md -->\nafter".to_owned(),
            name: "AGENTS.md".to_owned(),
        };

        let expanded = FilesystemWorkspaceContext.expand_instruction_imports(
            vec![source],
            std::slice::from_ref(&root),
            Some(&root),
            Some(&fs),
        );

        assert_eq!(expanded.len(), 2);
        assert_eq!(expanded[0].content, "root\nafter");
        assert_eq!(expanded[1].content, "child");
    }

    #[test]
    fn workspace_context_discovers_skills_and_commands_with_workspace_precedence() {
        let workspace = tempfile::tempdir().unwrap();
        let host = tempfile::tempdir().unwrap();
        let identity = Identity::anonymous();
        std::fs::create_dir_all(workspace.path().join("skills/shared")).unwrap();
        std::fs::create_dir_all(host.path().join("skills/shared")).unwrap();
        std::fs::create_dir_all(host.path().join("skills/host-only")).unwrap();
        std::fs::create_dir_all(workspace.path().join("commands")).unwrap();
        std::fs::create_dir_all(host.path().join("commands")).unwrap();
        std::fs::write(
            workspace.path().join("skills/shared/SKILL.md"),
            "+++\nname = 'shared'\n+++\nWorkspace skill.",
        )
        .unwrap();
        std::fs::write(
            host.path().join("skills/shared/SKILL.md"),
            "+++\nname = 'shared'\n+++\nHost duplicate.",
        )
        .unwrap();
        std::fs::write(
            host.path().join("skills/host-only/SKILL.md"),
            "+++\nname = 'host-only'\n+++\nHost skill.",
        )
        .unwrap();
        std::fs::write(
            workspace.path().join("commands/shared.md"),
            "+++\ndescription = 'workspace command'\n+++\nWorkspace prompt.",
        )
        .unwrap();
        std::fs::write(
            host.path().join("commands/shared.md"),
            "+++\ndescription = 'host command'\n+++\nHost prompt.",
        )
        .unwrap();
        std::fs::write(
            host.path().join("commands/host-only.md"),
            "+++\ndescription = 'host command'\n+++\nHost prompt.",
        )
        .unwrap();

        let provider = FilesystemWorkspaceContext;
        let roots = vec![host.path().to_path_buf()];
        let skills =
            provider.discover_skills(workspace.path(), workspace.path(), &identity, &roots, None);
        assert_eq!(
            skills.iter().map(|skill| skill.name.as_str()).collect::<Vec<_>>(),
            ["shared", "host-only"]
        );
        assert!(skills[0].instructions.contains("Workspace skill."));

        let commands =
            discover_commands(workspace.path(), workspace.path(), &identity, &roots, None);
        assert_eq!(
            commands.iter().map(|command| command.name.as_str()).collect::<Vec<_>>(),
            ["shared", "host-only"]
        );
        assert!(commands[0].template.contains("Workspace prompt."));
    }

    #[test]
    fn project_instruction_discovery_uses_the_host_workspace_capability() {
        let workspace = tempfile::tempdir().unwrap();
        std::fs::write(workspace.path().join("AGENTS.md"), "host path must not be read").unwrap();
        std::fs::create_dir_all(workspace.path().join("commands")).unwrap();
        std::fs::write(workspace.path().join("commands/rules.md"), "host command").unwrap();
        let fs = MemoryFs(HashMap::from([
            (PathBuf::from("AGENTS.md"), b"capability-backed rules".to_vec()),
            (
                PathBuf::from("commands/rules.md"),
                b"+++\ndescription = 'From capability'\n+++\ncapability command".to_vec(),
            ),
        ]));
        let found = FilesystemWorkspaceContext.discover_project_instructions(
            workspace.path(),
            workspace.path(),
            &Identity::anonymous(),
            Some(&fs),
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].content, "capability-backed rules");

        let commands = discover_commands(
            workspace.path(),
            workspace.path(),
            &Identity::anonymous(),
            &[],
            Some(&fs),
        );
        assert_eq!(commands.len(), 1);
        assert_eq!(commands[0].template, "capability command");
    }

    #[test]
    fn workspace_skills_are_read_only_through_the_host_capability() {
        let workspace = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(workspace.path().join("skills/private")).unwrap();
        std::fs::write(workspace.path().join("skills/private/SKILL.md"), "host path content")
            .unwrap();
        let fs = MemoryFs(HashMap::from([(
            PathBuf::from("skills/private/SKILL.md"),
            b"+++\nname = 'private'\n+++\ncapability content".to_vec(),
        )]));

        let found = FilesystemWorkspaceContext.discover_skills(
            workspace.path(),
            workspace.path(),
            &Identity::anonymous(),
            &[],
            Some(&fs),
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].instructions, "capability content");
    }

    #[test]
    fn third_party_yaml_skill_frontmatter_accepts_unknown_fields() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("SKILL.md"),
            "---\nname: release\ndescription: Cut a release\nlicense: MIT\nmetadata: {owner: tools}\n---\nTag it.\n",
        )
        .unwrap();
        let skill = super::load_skill_directory(directory.path()).unwrap();
        assert_eq!(skill.name, "release");
        assert_eq!(skill.description, "Cut a release");
        assert_eq!(skill.instructions, "Tag it.");
    }

    #[test]
    fn native_skill_toml_rejects_unknown_fields() {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory.path().join("SKILL.md"),
            "+++\nname = 'release'\nunknown_key = true\n+++\nTag it.\n",
        )
        .unwrap();
        assert!(super::load_skill_directory(directory.path()).is_none());
    }

    #[test]
    fn skill_loader_rejects_non_mapping_yaml_and_oversized_documents() {
        let directory = tempfile::tempdir().unwrap();
        let skill_path = directory.path().join("SKILL.md");
        std::fs::write(&skill_path, "---\n42\n---\nTag it.\n").unwrap();
        assert!(super::load_skill_directory(directory.path()).is_none());

        std::fs::write(
            &skill_path,
            format!("---\nname: release\n---\n{}", "x".repeat(4 * 1024 * 1024)),
        )
        .unwrap();
        assert!(super::load_skill_directory(directory.path()).is_none());
    }

    #[test]
    fn skill_directory_fallback_and_sibling_files_are_deterministic() {
        let directory = tempfile::tempdir().unwrap();
        let skill_dir = directory.path().join("release");
        std::fs::create_dir_all(&skill_dir).unwrap();
        std::fs::write(skill_dir.join("SKILL.md"), "Run the release steps.\n").unwrap();
        std::fs::write(skill_dir.join("z.md"), "Z reference").unwrap();
        std::fs::write(skill_dir.join("a.md"), "A reference").unwrap();
        let skill = super::load_skill_directory(&skill_dir).unwrap();
        assert_eq!(skill.name, "release");
        assert_eq!(skill.instructions, "Run the release steps.");
        assert!(skill.files[0].ends_with("a.md"));
        assert!(skill.files[1].ends_with("z.md"));
    }

    #[test]
    fn command_discovery_skips_invalid_metadata_and_empty_templates() {
        let workspace = tempfile::tempdir().unwrap();
        let commands = workspace.path().join("commands");
        std::fs::create_dir_all(&commands).unwrap();
        std::fs::write(
            commands.join("invalid.md"),
            "+++\nunknown_field = true\n+++\nShould be skipped.\n",
        )
        .unwrap();
        std::fs::write(commands.join("empty.md"), "+++\ndescription = 'Empty'\n+++\n").unwrap();
        std::fs::write(commands.join("valid.md"), "+++\ndescription = 'Valid'\n+++\nRun it.\n")
            .unwrap();

        let found = discover_commands(
            workspace.path(),
            workspace.path(),
            &Identity::anonymous(),
            &[],
            None,
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "valid");
        assert_eq!(found[0].description, "Valid");
    }
}
