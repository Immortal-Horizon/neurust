use super::{ToolContext, workspace_capability_path};
use crate::util::GlobOptions;
use neurust_core::error::{Error, Result};
use neurust_core::tool::{WorkspaceEntryKind, WorkspacePath};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub(crate) struct Entry {
    pub(crate) path: PathBuf,
    pub(crate) kind: WorkspaceEntryKind,
}

fn append_ignore_sources(
    workspace_fs: &dyn neurust_core::tool::WorkspaceFs,
    relative_dir: &Path,
    display_dir: &Path,
    sources: &mut Vec<(PathBuf, String)>,
) {
    for name in [".ignore", ".gitignore"] {
        let Ok(path) = WorkspacePath::new(relative_dir.join(name)) else { continue };
        let Ok(bytes) = workspace_fs.read_file(&path) else { continue };
        let Ok(contents) = String::from_utf8(bytes) else { continue };
        let display_path = display_dir.join(name);
        sources.extend(contents.lines().map(|line| (display_path.clone(), line.to_owned())));
    }
}

/// Enumerate a workspace subtree through its injected filesystem capability.
/// Paths in the result are presentation-only paths rooted at `workspace_root`.
pub(crate) fn enumerate(
    ctx: &ToolContext,
    root: &Path,
    options: &GlobOptions,
    tool: &'static str,
) -> Result<Vec<Entry>> {
    let workspace_fs = ctx
        .workspace_fs
        .as_ref()
        .ok_or_else(|| Error::tool(tool, "workspace filesystem capability is unavailable"))?;
    let relative_root = workspace_capability_path(ctx, root, tool)?;
    let root_metadata = workspace_fs
        .metadata(&relative_root)
        .map_err(|error| Error::tool(tool, format!("cannot inspect search root: {error}")))?;
    if neurust_core::tool::worker::sensitive_workspace_path(relative_root.as_path()) {
        return Ok(Vec::new());
    }
    if root_metadata.kind != WorkspaceEntryKind::Directory {
        return Ok(vec![Entry { path: root.to_path_buf(), kind: root_metadata.kind }]);
    }

    let mut entries = Vec::new();
    let mut ignore_sources = Vec::new();
    if options.respect_gitignore
        && let Some(parent) = relative_root.as_path().parent()
    {
        let mut ancestors: Vec<_> = parent.ancestors().map(Path::to_path_buf).collect();
        ancestors.reverse();
        for directory in ancestors {
            append_ignore_sources(
                workspace_fs.as_ref(),
                &directory,
                &ctx.workspace_root.join(&directory),
                &mut ignore_sources,
            );
        }
    }
    let mut stack = vec![(relative_root.clone(), root.to_path_buf(), 0_usize)];
    while let Some((relative_dir, display_dir, depth)) = stack.pop() {
        if options.max_depth.is_some_and(|maximum| depth >= maximum) {
            continue;
        }
        if options.respect_gitignore {
            append_ignore_sources(
                workspace_fs.as_ref(),
                relative_dir.as_path(),
                &display_dir,
                &mut ignore_sources,
            );
        }

        let children = match workspace_fs.read_dir(&relative_dir) {
            Ok(children) => children,
            Err(_) if relative_dir == relative_root => {
                return Err(Error::tool(
                    tool,
                    format!("cannot list search root {}", root.display()),
                ));
            }
            Err(_) => continue,
        };
        for child in children {
            let name = child.name;
            let hidden = name.to_string_lossy().starts_with('.');
            let is_ignore_file = name == ".gitignore" || name == ".ignore";
            if hidden && !options.include_hidden && !is_ignore_file {
                continue;
            }
            let relative_path = relative_dir.as_path().join(&name);
            let display_path = display_dir.join(&name);
            if neurust_core::tool::worker::sensitive_workspace_path(&relative_path) {
                continue;
            }
            let kind = child.metadata.kind;
            entries.push(Entry { path: display_path.clone(), kind });
            if kind == WorkspaceEntryKind::Directory
                && options.max_depth.is_none_or(|maximum| depth < maximum)
            {
                let Ok(relative_path) = WorkspacePath::new(relative_path) else { continue };
                stack.push((relative_path, display_path, depth + 1));
            }
        }
    }

    if !options.respect_gitignore || ignore_sources.is_empty() {
        return Ok(entries);
    }
    let mut builder = ignore::gitignore::GitignoreBuilder::new(&ctx.workspace_root);
    for (source, line) in ignore_sources {
        let _ = builder.add_line(Some(source), &line);
    }
    let matcher = builder.build().map_err(|error| {
        Error::tool(tool, format!("cannot compile workspace ignore rules: {error}"))
    })?;
    entries.retain(|entry| {
        let is_dir = entry.kind == WorkspaceEntryKind::Directory;
        !matcher.matched_path_or_any_parents(&entry.path, is_dir).is_ignore()
    });
    Ok(entries)
}
