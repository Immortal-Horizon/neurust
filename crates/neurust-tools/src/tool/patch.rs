//! `patch`: apply a multi-file patch in one call.
//!
//! A model changing one line should not reproduce a 400-line file: that spends
//! output budget and risks every line it did not mean to touch. The patch format
//! is in every model's training data, where `write` and `edit` are not.
//!
//! ## All or nothing
//!
//! Every hunk resolves against the filesystem before anything is written, so a
//! patch that fails on its third file leaves the first untouched. Within a file,
//! all chunks resolve first and the file is written once.
//!
//! ## Parsing before permissions
//!
//! [`crate::util::patch::parse`] is pure, so `permission_resources` and
//! `boundary_paths` can name every file a patch touches before it is allowed to
//! touch any of them. A parse failure returns nothing, which fails closed: the
//! patch fails in `execute` before any filesystem access.
//!
//! ## No model-specific tool hiding
//!
//! The reference hides `edit` and `write` from models whose id contains `gpt-`,
//! and hides `patch` from the rest. That keys on a substring of a model id a
//! host cannot enumerate, and a user's rule for `edit` would never be consulted
//! if the tool is absent. Offering all three costs a turn of choosing, which is
//! visible and recoverable.

use super::{Tool, ToolContext, ToolOutput, object_schema, resolve_path};
use crate::util::patch::{self, Hunk};
use futures_util::future::BoxFuture;
use neurust_core::error::{Error, Result};
use serde_json::{Value, json};
use std::fmt::Write;
use std::path::{Path, PathBuf};

pub struct PatchTool {
    formatter: super::formatter::Config,
}

impl PatchTool {
    #[must_use]
    pub fn new(formatter: super::formatter::Config) -> Self {
        PatchTool { formatter }
    }
}

/// One file's outcome, resolved and ready to write.
struct Prepared {
    kind: &'static str,
    /// The path as the model wrote it, for reporting.
    path: String,
    target: PathBuf,
    /// Where the content ends up, which differs from `target` for a move.
    destination: PathBuf,
    /// `None` for a delete.
    content: Option<String>,
    before: String,
    before_bom: bool,
    /// For a move: the file that has to go away afterwards.
    remove: Option<PathBuf>,
    /// Whether this file ends up written with a UTF-8 marker.
    bom: bool,
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct ReviewRestoreEntry {
    path: String,
    expected_after_exists: bool,
    expected_after: String,
    expected_after_bom: bool,
    before_exists: bool,
    before: String,
    before_bom: bool,
}

struct StagedRestore {
    path: String,
    target: PathBuf,
    before_exists: bool,
    before_bytes: Vec<u8>,
    original_bytes: Option<Vec<u8>>,
}

/// The paths a patch text names, whether or not it parses.
///
/// Never fails. The two callers that want paths, the permission layer and the
/// boundary check, both run before `execute`, and neither can ask the model to
/// fix its patch text at that point.
fn paths_of(patch_text: &str) -> Vec<String> {
    let Ok(hunks) = patch::parse(patch_text) else { return Vec::new() };
    let mut paths: Vec<String> = Vec::new();
    for hunk in &hunks {
        // Both ends, because a move writes the destination and removes the
        // source. Deduplicated, because for every other hunk they are the same
        // path and a rule checked twice is a rule that looks like it needs two.
        for path in [hunk.path(), hunk.destination()] {
            if !paths.iter().any(|seen| seen == path) {
                paths.push(path.to_string());
            }
        }
    }
    paths
}

fn review_restore_paths(input: &Value) -> Option<Vec<String>> {
    let entries = input.get("reviewRestore")?.as_array()?;
    Some(
        entries
            .iter()
            .filter_map(|entry| entry.get("path").and_then(Value::as_str).map(str::to_owned))
            .collect(),
    )
}

fn execute_review_restore(ctx: &ToolContext, input: &Value) -> Result<ToolOutput> {
    let entries: Vec<ReviewRestoreEntry> =
        serde_json::from_value(input.get("reviewRestore").cloned().unwrap_or(Value::Null))
            .map_err(|error| {
                Error::tool("patch", format!("invalid review restore request: {error}"))
            })?;
    if entries.is_empty() || entries.len() > 256 {
        return Err(Error::tool("patch", "review restore must name 1–256 files"));
    }

    let mut seen = std::collections::HashSet::with_capacity(entries.len());
    let mut staged = Vec::with_capacity(entries.len());
    for entry in entries {
        let relative = Path::new(&entry.path);
        let capability_path =
            neurust_core::tool::WorkspacePath::new(relative).map_err(|error| {
                Error::tool("patch", format!("{}: invalid workspace path: {error}", entry.path))
            })?;
        if !seen.insert(capability_path.clone()) {
            return Err(Error::tool("patch", format!("{}: duplicate restore path", entry.path)));
        }
        if !entry.before_exists && (!entry.before.is_empty() || entry.before_bom) {
            return Err(Error::tool(
                "patch",
                format!("{}: absent pre-turn file has contents", entry.path),
            ));
        }
        if !entry.expected_after_exists
            && (!entry.expected_after.is_empty() || entry.expected_after_bom)
        {
            return Err(Error::tool(
                "patch",
                format!("{}: absent post-turn file has contents", entry.path),
            ));
        }

        let target = resolve_path(&ctx.cwd, ctx.identity.paths().home(), &entry.path);
        let original_bytes = read_restore_bytes(ctx, &target)?;
        match (&original_bytes, entry.expected_after_exists) {
            (None, false) => {}
            (None, true) => {
                return Err(Error::tool("patch", format!("{}: file is missing", entry.path)));
            }
            (Some(_), false) => {
                return Err(Error::tool(
                    "patch",
                    format!("{}: file exists but should be absent", entry.path),
                ));
            }
            (Some(bytes), true) => {
                let current = std::str::from_utf8(bytes).map_err(|_| {
                    Error::tool("patch", format!("{}: current file is not UTF-8", entry.path))
                })?;
                let current = crate::util::bom::split(current);
                if current.text != entry.expected_after || current.bom != entry.expected_after_bom {
                    return Err(Error::tool(
                        "patch",
                        format!(
                            "{}: current file differs from the recorded post-turn contents",
                            entry.path
                        ),
                    ));
                }
            }
        }
        let before_bytes = if entry.before_exists {
            crate::util::bom::join(&entry.before, entry.before_bom).into_bytes()
        } else {
            Vec::new()
        };
        staged.push(StagedRestore {
            path: entry.path,
            target,
            before_exists: entry.before_exists,
            before_bytes,
            original_bytes,
        });
    }

    let mut applied = Vec::with_capacity(staged.len());
    for (index, change) in staged.iter().enumerate() {
        let result = apply_restore(ctx, change.before_exists, &change.target, &change.before_bytes);
        if let Err(error) = result {
            let rollback_errors = staged[..=index]
                .iter()
                .rev()
                .filter_map(|completed| {
                    restore_original(ctx, completed)
                        .err()
                        .map(|rollback| format!("{}: {rollback}", completed.path))
                })
                .collect::<Vec<_>>();
            let rollback = if rollback_errors.is_empty() {
                String::new()
            } else {
                format!("; rollback failures: {}", rollback_errors.join("; "))
            };
            return Err(Error::tool(
                "patch",
                format!("{}: restore failed: {error}{rollback}", change.path),
            ));
        }
        applied.push(change.path.clone());
    }

    Ok(ToolOutput {
        text: format!("Restored {} file(s) to their pre-turn state.", applied.len()),
        attachments: Vec::new(),
        metadata: json!({"reviewRestore": true, "restored": applied}),
    })
}

fn read_restore_bytes(ctx: &ToolContext, target: &Path) -> Result<Option<Vec<u8>>> {
    if let Some(workspace_fs) = &ctx.workspace_fs {
        let path = super::workspace_capability_path(ctx, target, "patch")?;
        match workspace_fs.read_file(&path) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::tool("patch", error.to_string())),
        }
    } else {
        match std::fs::read(target) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(Error::tool("patch", error.to_string())),
        }
    }
}

fn apply_restore(ctx: &ToolContext, exists: bool, target: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(workspace_fs) = &ctx.workspace_fs {
        let path = super::workspace_capability_path(ctx, target, "patch")?;
        if exists {
            workspace_fs
                .write_atomic(&path, bytes)
                .map_err(|error| Error::tool("patch", error.to_string()))
        } else {
            match workspace_fs.remove_file(&path) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(error) => Err(Error::tool("patch", error.to_string())),
            }
        }
    } else if exists {
        crate::util::bom::write(
            target,
            &crate::util::bom::Bom::new(
                std::str::from_utf8(bytes)
                    .map_err(|error| Error::tool("patch", error.to_string()))?,
                bytes.starts_with(&crate::util::bom::BYTES),
            ),
        )
        .map_err(|error| Error::tool("patch", error.to_string()))
    } else {
        match std::fs::remove_file(target) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(Error::tool("patch", error.to_string())),
        }
    }
}

fn restore_original(ctx: &ToolContext, staged: &StagedRestore) -> Result<()> {
    match &staged.original_bytes {
        Some(bytes) => {
            if let Some(workspace_fs) = &ctx.workspace_fs {
                let path = super::workspace_capability_path(ctx, &staged.target, "patch")?;
                workspace_fs
                    .write_atomic(&path, bytes)
                    .map_err(|error| Error::tool("patch", error.to_string()))
            } else {
                std::fs::write(&staged.target, bytes)
                    .map_err(|error| Error::tool("patch", error.to_string()))
            }
        }
        None => apply_restore(ctx, false, &staged.target, &[]),
    }
}

impl Tool for PatchTool {
    fn name(&self) -> &'static str {
        "patch"
    }

    fn worker_spec(&self) -> Option<neurust_core::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::PATCH,
            serde_json::json!({"formatter": self.formatter}),
            neurust_core::tool::worker::WorkspaceAccess::ReadWrite,
            512 * 1024 * 1024,
            16,
            2 * 1024 * 1024,
            30_000,
            120_000,
        ))
    }

    fn workspace_write_paths(&self, ctx: &ToolContext, input: &Value) -> Vec<PathBuf> {
        self.boundary_paths(ctx, input)
    }

    fn network_access(
        &self,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> neurust_core::tool::NetworkAccess {
        neurust_core::tool::NetworkAccess::None
    }

    fn description(&self) -> &'static str {
        "Apply a patch adding, updating, moving and deleting files in one call. \
         Prefer this over `write` for any change that is not a whole new file: \
         rewriting a large file to change one line wastes output and risks every \
         line you did not mean to touch.\n\n\
         patchText is a file-oriented diff:\n\n\
         *** Begin Patch\n\
         *** Add File: new.txt          every following line starts with `+`\n\
         *** Update File: src/app.rs    optionally followed by `*** Move to: ...`\n\
         @@ context line                a chunk separator, optionally naming where to look\n\
         \x20unchanged line               a leading space\n\
         -removed line\n\
         +added line\n\
         *** End of File                only when the change is at the end of the file\n\
         *** Delete File: obsolete.txt  no body\n\
         *** End Patch\n\n\
         Example:\n\
         *** Begin Patch\n\
         *** Update File: src/app.py\n\
         *** Move to: src/main.py\n\
         @@ def greet():\n\
         -print(\"Hi\")\n\
         +print(\"Hello, world!\")\n\
         *** Delete File: obsolete.txt\n\
         *** End Patch"
    }

    fn guidance(&self) -> &'static str {
        "Apply a patch to add, update, move and delete several files in one call. \
         Prefer it to `write` for anything that is not a brand new file — \
         reproducing a whole file to change one line wastes output and risks \
         every line you did not mean to touch."
    }

    /// Gated as `edit`, not as `patch`.
    ///
    /// So one permission rule covers all three ways of changing a file. A user
    /// who allowed `edit` and then denies `patch` has to learn that `patch` is
    /// `edit` under another name, and a user who allowed `patch` has been
    /// silently given a way to rewrite files that their rules never mentioned.
    fn permission_action(&self) -> &'static str {
        "edit"
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "patchText": {
                    "type": "string",
                    "description": "The full patch text: *** Begin Patch, one or more file sections, *** End Patch."
                }
            }),
            &["patchText"],
        )
    }

    fn permission_resources(&self, ctx: &ToolContext, input: &Value) -> Vec<String> {
        if let Some(paths) = review_restore_paths(input) {
            return paths.iter().map(|path| super::path_resource(ctx, path)).collect();
        }
        input
            .get("patchText")
            .and_then(Value::as_str)
            .map(|text| paths_of(text).iter().map(|path| super::path_resource(ctx, path)).collect())
            .unwrap_or_default()
    }

    fn boundary_paths(&self, ctx: &ToolContext, input: &Value) -> Vec<PathBuf> {
        if let Some(paths) = review_restore_paths(input) {
            return paths
                .iter()
                .map(|path| resolve_path(&ctx.cwd, ctx.identity.paths().home(), path))
                .collect();
        }
        input
            .get("patchText")
            .and_then(Value::as_str)
            .map(|text| {
                paths_of(text)
                    .iter()
                    .map(|path| resolve_path(&ctx.cwd, ctx.identity.paths().home(), path))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            if input.get("reviewRestore").is_some() {
                return execute_review_restore(ctx, &input);
            }
            let text = super::required_param("patch", &input, "patchText")?;
            let hunks = patch::parse(&text).map_err(|err| Error::tool("patch", err.message()))?;
            if hunks.is_empty() {
                return Err(Error::tool(
                    "patch",
                    "patch rejected: empty patch. A patch must name at least one file.".to_string(),
                ));
            }

            // Two hunks against one file compose: the second sees the first's
            // result. Reading the file once per hunk would make a patch's hunks
            // order-dependent on which one ran first, and a model that writes
            // "rename then edit" would get whichever order the file happened to
            // be in.
            let mut staged: Vec<Prepared> = Vec::with_capacity(hunks.len());
            let mut written: Vec<(PathBuf, String)> = Vec::new();

            for hunk in &hunks {
                let target = resolve_path(&ctx.cwd, ctx.identity.paths().home(), hunk.path());
                let destination = match &hunk {
                    Hunk::Update { move_to: Some(destination), .. } => {
                        resolve_path(&ctx.cwd, ctx.identity.paths().home(), destination)
                    }
                    _ => target.clone(),
                };
                if ctx.workspace_fs.is_some() {
                    super::workspace_capability_path(ctx, &target, "patch")?;
                    super::workspace_capability_path(ctx, &destination, "patch")?;
                }

                let (content, before, before_bom, remove, bom) = match hunk {
                    Hunk::Add { contents, .. } => {
                        let incoming = crate::util::bom::split(contents);
                        let content = if incoming.text.is_empty() || incoming.text.ends_with('\n') {
                            incoming.text.clone()
                        } else {
                            format!("{}\n", incoming.text)
                        };
                        // A new file has no marker of its own, so one in the
                        // patch is the only way to ask for it.
                        (Some(content), String::new(), false, None, incoming.bom)
                    }
                    Hunk::Delete { .. } => {
                        let original = read_required(ctx, "delete", &target)?;
                        (None, original.text, original.bom, None, original.bom)
                    }
                    Hunk::Update { chunks, move_to, .. } => {
                        let original = match written.iter().find(|(path, _)| path == &target) {
                            Some((_, content)) => {
                                crate::util::bom::Bom::new(content.clone(), false)
                            }
                            None => read_required(ctx, "update", &target)?,
                        };
                        // Derived against text with no marker in it. Its matcher
                        // is line-anchored, so a marker on line 1 made every
                        // chunk touching line 1 unmatchable, and the error said
                        // "Failed to expected lines", naming neither the marker
                        // nor line 1.
                        let derived = patch::derive(hunk.path(), &original.text, chunks)
                            .map_err(|err| Error::tool("patch", err.message()))?;
                        let bom = original.bom || derived.starts_with(crate::util::bom::MARK);
                        (
                            Some(derived),
                            original.text,
                            original.bom,
                            move_to.as_ref().map(|_| target.clone()),
                            bom,
                        )
                    }
                };

                if let Some(content) = &content {
                    written.push((target.clone(), content.clone()));
                }
                staged.push(Prepared {
                    kind: match hunk {
                        Hunk::Add { .. } => "add",
                        Hunk::Delete { .. } => "delete",
                        Hunk::Update { .. } => "update",
                    },
                    path: hunk.path().to_string(),
                    target,
                    destination,
                    content,
                    before,
                    before_bom,
                    remove,
                    bom,
                });
            }

            // Everything resolved. From here a failure is a real I/O failure,
            // and the message names what had already landed, because by then
            // some of it has, and the model has to know which.
            let mut applied: Vec<(&'static str, String, String)> = Vec::with_capacity(staged.len());
            for change in &staged {
                let landed = |result: std::result::Result<(), String>| -> Result<()> {
                    result.map_err(|err| {
                        let done: Vec<String> = applied
                            .iter()
                            .map(|(kind, path, _)| format!("{kind} {path}"))
                            .collect();
                        Error::tool(
                            "patch",
                            format!(
                                "{}: {err}{}",
                                change.path,
                                if done.is_empty() {
                                    String::new()
                                } else {
                                    format!(". Completed before failure: {}", done.join(", "))
                                }
                            ),
                        )
                    })
                };

                match &change.content {
                    None => {
                        if let Some(workspace_fs) = &ctx.workspace_fs {
                            let path =
                                super::workspace_capability_path(ctx, &change.target, "patch")?;
                            landed(workspace_fs.remove_file(&path).map_err(|err| err.to_string()))?;
                        } else {
                            landed(
                                std::fs::remove_file(&change.target).map_err(|err| err.to_string()),
                            )?;
                        }
                    }
                    Some(content) => {
                        // A new file's directory is not there yet, and this is the
                        // same "Completed before failure" report: by this point
                        // earlier hunks are on disk whether or not this one lands.
                        let marked = crate::util::bom::Bom::new(content.clone(), change.bom);
                        if let Some(workspace_fs) = &ctx.workspace_fs {
                            let destination = super::workspace_capability_path(
                                ctx,
                                &change.destination,
                                "patch",
                            )?;
                            if let Some(parent) = destination.as_path().parent()
                                && !parent.as_os_str().is_empty()
                            {
                                let parent = neurust_core::tool::WorkspacePath::new(parent)
                                    .map_err(|err| Error::tool("patch", err.to_string()))?;
                                landed(
                                    workspace_fs
                                        .create_dir_all(&parent)
                                        .map_err(|err| err.to_string()),
                                )?;
                            }
                            landed(
                                workspace_fs
                                    .write_atomic(
                                        &destination,
                                        crate::util::bom::join(&marked.text, marked.bom).as_bytes(),
                                    )
                                    .map_err(|err| err.to_string()),
                            )?;
                        } else {
                            if let Some(parent) = change.destination.parent() {
                                landed(
                                    std::fs::create_dir_all(parent).map_err(|err| err.to_string()),
                                )?;
                            }
                            landed(
                                crate::util::bom::write(&change.destination, &marked)
                                    .map_err(|err| err.to_string()),
                            )?;
                        }
                        // A move writes the destination *and* removes the source.
                        // Reported distinctly, because the two leave different
                        // states: a duplicate file versus a lost one.
                        if let Some(remove) = &change.remove {
                            let remove_result = if let Some(workspace_fs) = &ctx.workspace_fs {
                                super::workspace_capability_path(ctx, remove, "patch")
                                    .and_then(|path| {
                                        workspace_fs
                                            .remove_file(&path)
                                            .map_err(|err| Error::tool("patch", err.to_string()))
                                    })
                                    .map_err(|err| err.to_string())
                            } else {
                                std::fs::remove_file(remove).map_err(|err| err.to_string())
                            };
                            landed(remove_result.map_err(|err| {
                                format!(
                                    "wrote {} but failed to remove {}: {err}",
                                    super::display_path(&ctx.workspace_root, &change.destination),
                                    super::display_path(&ctx.workspace_root, remove)
                                )
                            }))?;
                        }
                    }
                }
                applied.push((
                    change.kind,
                    change.path.clone(),
                    change.destination.to_string_lossy().into_owned(),
                ));
            }

            let mut files = Vec::with_capacity(staged.len());
            for change in &staged {
                let Some(content) = &change.content else {
                    files.push(json!({
                        "path": change.path,
                        "kind": change.kind,
                        "moveTo": change.remove.as_ref().map(|_| super::display_path(&ctx.workspace_root, &change.destination)),
                        "bom": change.bom,
                        "beforeBom": change.before_bom,
                        "afterBom": false,
                        "before": change.before,
                        "after": "",
                    }));
                    continue;
                };
                let formatted = if ctx.workspace_fs.is_none() {
                    super::formatter::format_file(
                        &self.formatter,
                        &change.destination,
                        &ctx.workspace_root,
                        change.bom,
                    )
                } else {
                    None
                };
                files.push(json!({
                    "path": change.path,
                    "absolutePath": change.destination.to_string_lossy(),
                    "kind": change.kind,
                    "moveTo": change.remove.as_ref().map(|_| super::display_path(&ctx.workspace_root, &change.destination)),
                    "bom": change.bom,
                    "beforeBom": change.before_bom,
                    "afterBom": change.bom,
                    "before": change.before,
                    // Split, for the same reason as the other two tools: the
                    // pair is rendered as a diff, and a marker on one side only
                    // would show line 1 as changed by an edit that did not
                    // touch it.
                    "after": crate::util::bom::split(
                        formatted.as_ref().map_or(content.as_str(), |f| f.content.as_str())
                    ).text,
                    "formatted": formatted.as_ref().map(|f| f.name),
                }));
            }

            // The transcript's diff view reads `path`/`before`/`after` off the
            // top level, and it is a one-file view. A patch that touched four
            // files has no single diff, and promoting one of the four to fill
            // the slot would show a real diff for the wrong file, which reads
            // as "this is what changed" for a call that changed four things.
            // So the pair is only there when it is true, and `files` always is.
            let mut metadata = json!({"files": &files, "count": files.len()});
            if let [only] = files.as_slice() {
                metadata["path"] = only["path"].clone();
                metadata["absolutePath"] = only["absolutePath"].clone();
                metadata["before"] = only["before"].clone();
                metadata["after"] = only["after"].clone();
                metadata["kind"] = only["kind"].clone();
                metadata["beforeBom"] = only["beforeBom"].clone();
                metadata["afterBom"] = only["afterBom"].clone();
            }

            let mut text = render(&applied, &files);
            if ctx.workspace_fs.is_some() && !self.formatter.is_off() {
                text.push_str(
                    "\nConfigured formatter skipped: no capability-safe formatter worker is available.",
                );
            }
            Ok(ToolOutput { text, attachments: Vec::new(), metadata })
        })
    }
}

/// Reads a file a hunk needs to exist, with any marker split off.
///
/// Splitting here rather than at the call site is what keeps the marker out of
/// every line-anchored comparison downstream, which is the whole failure: the
/// marker is not whitespace, so a line carrying it never equalled the model's
/// version of that line no matter how far the matcher was willing to relax.
fn read_required(ctx: &ToolContext, action: &str, path: &Path) -> Result<crate::util::bom::Bom> {
    let read = if let Some(workspace_fs) = &ctx.workspace_fs {
        let capability_path = super::workspace_capability_path(ctx, path, "patch")?;
        workspace_fs.read_file(&capability_path).and_then(|bytes| {
            String::from_utf8(bytes).map_err(|err| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, err.to_string())
            })
        })
    } else {
        std::fs::read_to_string(path)
    };
    read.map(|text| crate::util::bom::split(&text)).map_err(|err| {
        Error::tool(
            "patch",
            format!("patch verification failed: Failed to {action} {}: {err}", path.display()),
        )
    })
}

/// What the model is told.
///
/// One line per file with the letter for what happened, matching the reference,
/// a model that has read one patch result can read the other. Then the paths,
/// because the model has just been told a thing happened and its next move is
/// almost always to read one of them back.
fn render(applied: &[(&'static str, String, String)], files: &[Value]) -> String {
    let mut out = String::from("Success. Updated the following files:");
    for (kind, path, _) in applied {
        let letter = match *kind {
            "add" => 'A',
            "delete" => 'D',
            _ => 'M',
        };
        write!(out, "\n{letter} {path}").ok();
    }
    let reformatted: Vec<&str> =
        files.iter().filter_map(|file| file.get("formatted").and_then(Value::as_str)).collect();
    if !reformatted.is_empty() {
        write!(
            out,
            "\nReformatted by {} — the files on disk differ from the patch above.",
            reformatted.join(", ")
        )
        .ok();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust_core::tool::WorkspaceFs;

    fn context(root: &Path) -> ToolContext {
        let identity = std::sync::Arc::new(neurust_core::identity::Identity::anonymous());
        ToolContext {
            session_id: "ses_patch".into(),
            message_id: "msg_patch".into(),
            call_id: "call_patch".into(),
            agent: neurust_core::agent::Agent::fallback(),
            cwd: root.to_path_buf(),
            workspace_root: root.to_path_buf(),
            workspace_fs: None,
            bus: neurust_core::bus::Bus::new(8),
            permissions: None,
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            identity,
        }
    }

    #[tokio::test]
    async fn patch_metadata_names_the_resolved_write_target() {
        let workspace = tempfile::tempdir().expect("workspace");
        let output = PatchTool::new(Default::default())
            .execute(
                &context(workspace.path()),
                json!({
                    "patchText": "*** Begin Patch\n*** Add File: src/main.rs\n+fn main() {}\n*** End Patch"
                }),
            )
            .await
            .expect("patch applies");
        let target = workspace.path().join("src/main.rs");
        let file_target = PathBuf::from(
            output.metadata["files"][0]["absolutePath"].as_str().expect("file target"),
        );
        let single_target =
            PathBuf::from(output.metadata["absolutePath"].as_str().expect("single-file target"));
        assert_eq!(file_target.canonicalize().unwrap(), target.canonicalize().unwrap());
        assert_eq!(single_target.canonicalize().unwrap(), target.canonicalize().unwrap());
    }

    #[tokio::test]
    async fn patch_reads_and_writes_through_the_workspace_capability() {
        let workspace = tempfile::tempdir().expect("workspace");
        let workspace_fs =
            std::sync::Arc::new(crate::tool::read::tests::MemoryWorkspaceFs::with_file(
                "src/main.rs",
                b"fn main() {}\n".to_vec(),
            ));
        let mut context = context(workspace.path());
        context.workspace_fs = Some(workspace_fs.clone());

        PatchTool::new(Default::default())
            .execute(
                &context,
                json!({
                    "patchText": "*** Begin Patch\n*** Update File: src/main.rs\n@@\n-fn main() {}\n+fn main() { println!(\"ok\"); }\n*** End Patch"
                }),
            )
            .await
            .expect("capability patch applies");

        assert_eq!(workspace_fs.file("src/main.rs"), b"fn main() { println!(\"ok\"); }\n");
        assert!(!workspace.path().join("src/main.rs").exists());
    }

    #[tokio::test]
    async fn capability_patch_rejects_paths_outside_its_root() {
        let workspace = tempfile::tempdir().expect("workspace");
        let workspace_fs =
            std::sync::Arc::new(crate::tool::read::tests::MemoryWorkspaceFs::with_file(
                "main.rs",
                b"fn main() {}\n".to_vec(),
            ));
        let mut context = context(workspace.path());
        context.workspace_fs = Some(workspace_fs.clone());

        let error = PatchTool::new(Default::default())
            .execute(
                &context,
                json!({
                    "patchText": "*** Begin Patch\n*** Update File: ../outside.rs\n@@\n-fn main() {}\n+fn main() { println!(\"no\"); }\n*** End Patch"
                }),
            )
            .await
            .expect_err("capability rejects parent traversal");

        assert!(error.to_string().contains("outside the workspace capability"));
        assert_eq!(workspace_fs.file("main.rs"), b"fn main() {}\n");
    }

    #[tokio::test]
    async fn review_restore_validates_the_entire_batch_before_writing() {
        let workspace = tempfile::tempdir().expect("workspace");
        let workspace_fs =
            std::sync::Arc::new(crate::tool::read::tests::MemoryWorkspaceFs::with_files([
                (PathBuf::from("one.txt"), b"after one".to_vec()),
                (PathBuf::from("two.txt"), b"changed elsewhere".to_vec()),
            ]));
        let mut context = context(workspace.path());
        context.workspace_fs = Some(workspace_fs.clone());

        let error = PatchTool::new(Default::default())
            .execute(
                &context,
                json!({"reviewRestore": [
                    {
                        "path": "one.txt",
                        "expected_after_exists": true,
                        "expected_after": "after one",
                        "expected_after_bom": false,
                        "before_exists": true,
                        "before": "before one",
                        "before_bom": false
                    },
                    {
                        "path": "two.txt",
                        "expected_after_exists": true,
                        "expected_after": "after two",
                        "expected_after_bom": false,
                        "before_exists": true,
                        "before": "before two",
                        "before_bom": false
                    }
                ]}),
            )
            .await
            .expect_err("second file conflicts");

        assert!(error.to_string().contains("differs from the recorded post-turn contents"));
        assert_eq!(workspace_fs.file("one.txt"), b"after one");
        assert_eq!(workspace_fs.file("two.txt"), b"changed elsewhere");
    }

    #[tokio::test]
    async fn review_restore_reverses_created_and_deleted_empty_files() {
        let workspace = tempfile::tempdir().expect("workspace");
        let workspace_fs = std::sync::Arc::new(
            crate::tool::read::tests::MemoryWorkspaceFs::with_file("created.txt", Vec::new()),
        );
        let mut context = context(workspace.path());
        context.workspace_fs = Some(workspace_fs.clone());

        let output = PatchTool::new(Default::default())
            .execute(
                &context,
                json!({"reviewRestore": [
                    {
                        "path": "created.txt",
                        "expected_after_exists": true,
                        "expected_after": "",
                        "expected_after_bom": false,
                        "before_exists": false,
                        "before": "",
                        "before_bom": false
                    },
                    {
                        "path": "deleted.txt",
                        "expected_after_exists": false,
                        "expected_after": "",
                        "expected_after_bom": false,
                        "before_exists": true,
                        "before": "",
                        "before_bom": true
                    }
                ]}),
            )
            .await
            .expect("restore applies");

        let created = neurust_core::tool::WorkspacePath::new("created.txt").unwrap();
        let deleted = neurust_core::tool::WorkspacePath::new("deleted.txt").unwrap();
        assert_eq!(
            workspace_fs.read_file(&created).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );
        assert_eq!(workspace_fs.read_file(&deleted).unwrap(), crate::util::bom::BYTES);
        assert_eq!(output.metadata["restored"].as_array().unwrap().len(), 2);
    }
}
