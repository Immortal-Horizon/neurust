//! `patch` — apply a multi-file patch in one call.
//!
//! ## Why this exists when `write` and `edit` already do the job
//!
//! Because the most expensive mistake a model makes is reproducing a whole file
//! to change one line. It spends the output budget it did not have, and it risks
//! every line it did not mean to touch — in a 400-line file, 399 lines of it are
//! guesswork. The patch format is in every model's training data; `write` and
//! `edit` are not, because they are ours.
//!
//! So this is not a fourth way to change a file. It is the way a model would
//! have changed it if we had not given it another way.
//!
//! ## All or nothing
//!
//! Every hunk is resolved against the filesystem *before* anything is written.
//! A patch that adds a file and then fails to find its context in the third
//! file must not leave the first file written: the model then has to work out
//! which half of its patch landed, from a tool result that only says "error",
//! and the honest answer is usually "re-read everything".
//!
//! The same shape holds within one file — all chunks resolve first, then the
//! file is written once. There is no intermediate state a later chunk's failure
//! could leave behind.
//!
//! ## Parsing happens before permissions
//!
//! [`crate::util::patch::parse`] is pure, which is what lets `permission_resources` and
//! `boundary_paths` name every file the patch touches before it is allowed to
//! touch any of them. A tool whose payload had to be parsed to know what it
//! would do, and could not be parsed without already having done it, would be a
//! tool that asks permission for one file and writes to another.
//!
//! On a parse failure those two methods return nothing, which means no boundary
//! check and a check against everything. That is the unsafe direction, and it is
//! unreachable: a patch that does not parse fails in `execute` before any
//! filesystem access, so the tool has done nothing by the time the boundary
//! check would have mattered.
//!
//! ## The one reference behaviour deliberately not copied
//!
//! The reference hides `edit` and `write` from models whose id contains `gpt-`,
//! and hides `patch` from everything else, so a model is offered exactly one way
//! to change a file. It is a reasonable heuristic — those models are trained on
//! this exact format — and it is keyed on a substring of a model id this
//! project cannot enumerate. Two consequences here rather than there: a provider
//! naming its models `gpt-5` for reasons of its own would silently lose its
//! editing tools, and a user who wrote a permission rule for `edit` would find
//! it never consulted, because the tool it names is not in the list.
//!
//! Offering three ways to change a file costs the model a turn of choosing. That
//! is recoverable and visible; silently removing a capability is neither.

use super::{Tool, ToolContext, ToolOutput, object_schema, resolve_path};
use crate::util::patch::{self, Hunk};
use futures_util::future::BoxFuture;
use picogent_engine::error::{Error, Result};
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
    /// For a move: the file that has to go away afterwards.
    remove: Option<PathBuf>,
    /// Whether this file ends up written with a UTF-8 marker.
    bom: bool,
}

/// The paths a patch text names, whether or not it parses.
///
/// Never fails. The two callers that want paths — the permission layer and the
/// boundary check — both run before `execute`, and neither can ask the model to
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

impl Tool for PatchTool {
    fn name(&self) -> &'static str {
        "patch"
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
        input
            .get("patchText")
            .and_then(Value::as_str)
            .map(|text| paths_of(text).iter().map(|path| super::path_resource(ctx, path)).collect())
            .unwrap_or_default()
    }

    fn boundary_paths(&self, ctx: &ToolContext, input: &Value) -> Vec<PathBuf> {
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

                let (content, before, remove, bom) = match hunk {
                    Hunk::Add { contents, .. } => {
                        let incoming = crate::util::bom::split(contents);
                        let content = if incoming.text.is_empty() || incoming.text.ends_with('\n') {
                            incoming.text.clone()
                        } else {
                            format!("{}\n", incoming.text)
                        };
                        // A new file has no marker of its own, so one in the
                        // patch is the only way to ask for it.
                        (Some(content), String::new(), None, incoming.bom)
                    }
                    Hunk::Delete { .. } => {
                        let original = read_required("delete", &target)?;
                        (None, original.text, None, original.bom)
                    }
                    Hunk::Update { chunks, move_to, .. } => {
                        let original = match written.iter().find(|(path, _)| path == &target) {
                            Some((_, content)) => {
                                crate::util::bom::Bom::new(content.clone(), false)
                            }
                            None => read_required("update", &target)?,
                        };
                        // Derived against text with no marker in it. Its matcher
                        // is line-anchored, so a marker on line 1 made every
                        // chunk touching line 1 unmatchable — and the error said
                        // "Failed to expected lines", naming neither the marker
                        // nor line 1.
                        let derived = patch::derive(hunk.path(), &original.text, chunks)
                            .map_err(|err| Error::tool("patch", err.message()))?;
                        let bom = original.bom || derived.starts_with(crate::util::bom::MARK);
                        (
                            Some(derived),
                            original.text,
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
                    remove,
                    bom,
                });
            }

            // Everything resolved. From here a failure is a real I/O failure,
            // and the message names what had already landed — because by then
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
                        landed(std::fs::remove_file(&change.target).map_err(|err| err.to_string()))?
                    }
                    Some(content) => {
                        // A new file's directory is not there yet, and this is the
                        // same "Completed before failure" report: by this point
                        // earlier hunks are on disk whether or not this one lands.
                        if let Some(parent) = change.destination.parent() {
                            landed(std::fs::create_dir_all(parent).map_err(|err| err.to_string()))?;
                        }
                        let marked = crate::util::bom::Bom::new(content.clone(), change.bom);
                        landed(
                            crate::util::bom::write(&change.destination, &marked)
                                .map_err(|err| err.to_string()),
                        )?;
                        // A move writes the destination *and* removes the source.
                        // Reported distinctly, because the two leave different
                        // states: a duplicate file versus a lost one.
                        if let Some(remove) = &change.remove {
                            landed(std::fs::remove_file(remove).map_err(|err| {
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
                        "bom": change.bom,
                        "before": change.before,
                        "after": "",
                    }));
                    continue;
                };
                let formatted = super::formatter::format_file(
                    &self.formatter,
                    &change.destination,
                    &ctx.workspace_root,
                    change.bom,
                );
                files.push(json!({
                    "path": change.path,
                    "kind": change.kind,
                    "bom": change.bom,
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
            // the slot would show a real diff for the wrong file — which reads
            // as "this is what changed" for a call that changed four things.
            // So the pair is only there when it is true, and `files` always is.
            let mut metadata = json!({"files": &files, "count": files.len()});
            if let [only] = files.as_slice() {
                metadata["path"] = only["path"].clone();
                metadata["before"] = only["before"].clone();
                metadata["after"] = only["after"].clone();
                metadata["kind"] = only["kind"].clone();
            }

            Ok(ToolOutput { text: render(&applied, &files), attachments: Vec::new(), metadata })
        })
    }
}

/// Reads a file a hunk needs to exist, with any marker split off.
///
/// Splitting here rather than at the call site is what keeps the marker out of
/// every line-anchored comparison downstream, which is the whole failure: the
/// marker is not whitespace, so a line carrying it never equalled the model's
/// version of that line no matter how far the matcher was willing to relax.
fn read_required(action: &str, path: &Path) -> Result<crate::util::bom::Bom> {
    crate::util::bom::read(path).map_err(|err| {
        Error::tool(
            "patch",
            format!("patch verification failed: Failed to {action} {}: {err}", path.display()),
        )
    })
}

/// What the model is told.
///
/// One line per file with the letter for what happened, matching the reference —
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
