//! `read`: print a file with line numbers, or list a directory.

use super::{Tool, ToolContext, ToolOutput, display_path, object_schema, ok, resolve_path};
use futures_util::future::BoxFuture;
use neurust_core::error::{Error, Result};
use serde_json::{Value, json};
use std::fmt::Write;
use std::path::{Path, PathBuf};

const MAX_LINES: usize = 2000;
const MAX_BYTES: usize = 128 * 1024;
const DEFAULT_DIR_LIMIT: usize = 400;

pub struct ReadTool;

impl Tool for ReadTool {
    fn name(&self) -> &'static str {
        "read"
    }

    fn worker_spec(&self) -> Option<neurust_core::tool::worker::WorkerSpec> {
        Some(crate::worker::spec(
            crate::worker::READ,
            Value::Null,
            neurust_core::tool::worker::WorkspaceAccess::ReadOnly,
            256 * 1024 * 1024,
            1,
            4 * 1024 * 1024,
            30_000,
            120_000,
        ))
    }

    fn network_access(
        &self,
        _ctx: &ToolContext,
        _input: &Value,
    ) -> neurust_core::tool::NetworkAccess {
        neurust_core::tool::NetworkAccess::None
    }

    fn description(&self) -> &'static str {
        "Read a file from the workspace. Text files are returned with line numbers; images and PDFs are returned as attachments; directories are listed."
    }

    fn guidance(&self) -> &'static str {
        "Read a file (with line numbers) or list a directory. Use offset/limit to page through large files."
    }

    fn schema(&self) -> Value {
        object_schema(
            json!({
                "path": {"type": "string", "description": "Absolute path, or a path relative to the working directory."},
                "offset": {"type": "integer", "description": "1-based line number to start from.", "minimum": 1},
                "limit": {"type": "integer", "description": "Maximum number of lines to return.", "minimum": 1, "maximum": 2000}
            }),
            &["path"],
        )
    }

    fn permission_resources(&self, ctx: &ToolContext, input: &Value) -> Vec<String> {
        input
            .get("path")
            .and_then(Value::as_str)
            .map(|path| vec![super::path_resource(ctx, path)])
            .unwrap_or_default()
    }

    fn boundary_path(&self, ctx: &ToolContext, input: &Value) -> Option<PathBuf> {
        input
            .get("path")
            .and_then(Value::as_str)
            .map(|path| super::resolve_path(&ctx.cwd, ctx.identity.paths().home(), path))
    }

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>> {
        Box::pin(async move {
            let path = super::required_param("read", &input, "path")?;
            let resolved = resolve_path(&ctx.cwd, ctx.identity.paths().home(), &path);
            let relative = display_path(&ctx.workspace_root, &resolved);

            if let Some(workspace_fs) = &ctx.workspace_fs {
                let workspace_path = resolved.strip_prefix(&ctx.workspace_root).map_err(|_| {
                    Error::tool(
                        "read",
                        format!("{relative}: path is outside the workspace capability"),
                    )
                })?;
                let workspace_path = neurust_core::tool::WorkspacePath::new(workspace_path)
                    .map_err(|err| Error::tool("read", format!("{relative}: {err}")))?;
                let metadata = workspace_fs
                    .metadata(&workspace_path)
                    .map_err(|err| Error::tool("read", format!("{relative}: {err}")))?;
                if metadata.kind == neurust_core::tool::WorkspaceEntryKind::Directory {
                    return list_capability_directory(
                        ctx,
                        workspace_fs.as_ref(),
                        &workspace_path,
                        &relative,
                    );
                }

                let bytes = workspace_fs
                    .read_file(&workspace_path)
                    .map_err(|err| Error::tool("read", format!("{relative}: {err}")))?;
                return render_file(&resolved, &relative, &input, bytes);
            }

            let metadata = std::fs::metadata(&resolved)
                .map_err(|err| Error::tool("read", format!("{relative}: {err}")))?;
            if metadata.is_dir() {
                return list_directory(ctx, &resolved, &relative);
            }

            let bytes = std::fs::read(&resolved)
                .map_err(|err| Error::tool("read", format!("{relative}: {err}")))?;
            render_file(&resolved, &relative, &input, bytes)
        })
    }
}

fn render_file(
    resolved: &Path,
    relative: &str,
    input: &Value,
    bytes: Vec<u8>,
) -> Result<ToolOutput> {
    let kind = neurust_core::mime::kind_for(resolved, &bytes);
    if kind.is_binary() {
        if let Some(attachment) = attachment_for(resolved, &bytes, &kind) {
            // `kind` has to be carried on the attachment, not just named
            // in the metadata: a reader sees the key and assumes it
            // reaches a consumer.
            return Ok(ToolOutput {
                text: attachment_text(relative, &kind),
                attachments: vec![attachment],
                metadata: json!({"path": relative, "kind": kind.as_str(), "attachment": true}),
            });
        }
        return Err(Error::tool("read", format!("{relative} is a binary file")));
    }

    // The marker is stripped before the model sees it. Terminals render
    // U+FEFF as zero-width, so the model read `1: use strict` and the
    // bytes said something else, and whether it reproduced the marker
    // on the way back was a coin flip. `write`, `edit` and `patch` all
    // put it back, so there is nothing to reproduce.
    let text = crate::util::bom::split(&String::from_utf8_lossy(&bytes)).text;
    if text.trim().is_empty() {
        return ok(format!("{relative} is empty"));
    }

    let offset = input.get("offset").and_then(Value::as_u64).unwrap_or(1).max(1) as usize;
    let limit = input
        .get("limit")
        .and_then(Value::as_u64)
        .unwrap_or(MAX_LINES as u64)
        .clamp(1, MAX_LINES as u64) as usize;

    let lines: Vec<&str> = text.lines().collect();
    let start = (offset - 1).min(lines.len());
    let end = (start + limit).min(lines.len());
    let mut body = String::new();
    for (index, line) in lines[start..end].iter().enumerate() {
        if index > 0 {
            body.push('\n');
        }
        write!(body, "{}: {}", start + index + 1, line).ok();
    }

    let (body, byte_truncated) = crate::util::truncate_bytes(&body, MAX_BYTES);
    let mut out = body;
    // Either bound can stop the page, so both report it: a reader that
    // silently truncates is indistinguishable from one that read the
    // whole file.
    //
    // The offset counts source lines, not the text that survived, or a
    // resume after a byte cut lands in the middle of the file.
    let line_truncated = end < lines.len();
    if byte_truncated || line_truncated {
        let resume = if line_truncated {
            end + 1
        } else {
            // A byte cut can fall mid-page, so resume at the next line
            // after the last one that actually made it out.
            start + 1 + out.lines().count()
        };
        write!(out, "\n... [{relative} truncated; use offset={resume} to continue]").ok();
    }
    Ok(ToolOutput {
        text: out,
        attachments: Vec::new(),
        metadata: json!({"path": relative, "lines": end.saturating_sub(start), "offset": offset}),
    })
}

fn attachment_text(relative: &str, kind: &neurust_core::mime::Kind) -> String {
    format!("[{relative}: {} attached for the model to inspect]", kind.as_str())
}

fn attachment_for(
    path: &Path,
    bytes: &[u8],
    kind: &neurust_core::mime::Kind,
) -> Option<super::Attachment> {
    let media_type = kind.media_type()?;
    if kind.is_binary() && (kind.is_image() || kind.is_pdf()) {
        use neurust_core::base64_lite::encode_base64;
        Some(super::Attachment {
            kind: if kind.is_image() {
                super::AttachmentKind::Image
            } else {
                super::AttachmentKind::File
            },
            uri: format!("data:{media_type};base64,{}", encode_base64(bytes)),
            media_type: media_type.to_string(),
            name: path.file_name().map(|name| name.to_string_lossy().to_string()),
        })
    } else {
        None
    }
}

fn list_directory(ctx: &ToolContext, path: &Path, relative: &str) -> Result<ToolOutput> {
    let mut entries: Vec<(String, bool, u64)> = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    let mut visited = 0;
    while let Some(dir) = stack.pop() {
        let Ok(read) = std::fs::read_dir(&dir) else { continue };
        let mut items: Vec<PathBuf> =
            read.filter_map(|entry| entry.ok()).map(|entry| entry.path()).collect();
        items.sort();
        for item in items {
            if visited >= DEFAULT_DIR_LIMIT {
                break;
            }
            if neurust_core::tool::worker::is_sensitive_workspace_file(&ctx.workspace_root, &item) {
                continue;
            }
            let Ok(metadata) = item.metadata() else { continue };
            let name = display_path(path, &item);
            entries.push((name, metadata.is_dir(), metadata.len()));
            visited += 1;
            if metadata.is_dir() && !item.file_name().is_some_and(|name| name == ".git") {
                stack.push(item);
            }
        }
    }
    entries.sort_by(|a, b| match (a.1, b.1) {
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => a.0.cmp(&b.0),
    });
    let mut out = format!("{relative}/\n");
    for (name, is_dir, size) in entries.iter().take(DEFAULT_DIR_LIMIT) {
        if *is_dir {
            writeln!(out, "  {name}/").ok();
        } else {
            writeln!(out, "  {name} ({size} bytes)").ok();
        }
    }
    if entries.len() > DEFAULT_DIR_LIMIT {
        writeln!(out, "... [{} more entries]", entries.len() - DEFAULT_DIR_LIMIT).ok();
    }
    let _ = ctx;
    Ok(ToolOutput {
        text: out,
        attachments: Vec::new(),
        metadata: json!({"path": relative, "entries": entries.len(), "directory": true}),
    })
}

fn list_capability_directory(
    ctx: &ToolContext,
    workspace_fs: &dyn neurust_core::tool::WorkspaceFs,
    path: &neurust_core::tool::WorkspacePath,
    relative: &str,
) -> Result<ToolOutput> {
    let mut entries: Vec<(String, bool, u64)> = Vec::new();
    let mut stack = vec![path.clone()];
    let mut visited = 0;
    while let Some(dir) = stack.pop() {
        let Ok(read) = workspace_fs.read_dir(&dir) else { continue };
        let mut items = read;
        items.sort_by(|a, b| a.name.cmp(&b.name));
        for item in items {
            if visited >= DEFAULT_DIR_LIMIT {
                break;
            }
            let mut child = dir.as_path().to_path_buf();
            child.push(&item.name);
            let Ok(child) = neurust_core::tool::WorkspacePath::new(child) else { continue };
            let host_display = ctx.workspace_root.join(child.as_path());
            if neurust_core::tool::worker::is_sensitive_workspace_file(
                &ctx.workspace_root,
                &host_display,
            ) {
                continue;
            }
            let name = item.name.to_string_lossy().into_owned();
            let is_dir = item.metadata.kind == neurust_core::tool::WorkspaceEntryKind::Directory;
            entries.push((name, is_dir, item.metadata.len));
            visited += 1;
            if is_dir && item.name != ".git" {
                stack.push(child);
            }
        }
    }
    entries.sort_by(|a, b| match (a.1, b.1) {
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        _ => a.0.cmp(&b.0),
    });
    let mut out = format!("{relative}/\n");
    for (name, is_dir, size) in entries.iter().take(DEFAULT_DIR_LIMIT) {
        if *is_dir {
            writeln!(out, "  {name}/").ok();
        } else {
            writeln!(out, "  {name} ({size} bytes)").ok();
        }
    }
    if entries.len() > DEFAULT_DIR_LIMIT {
        writeln!(out, "... [{} more entries]", entries.len() - DEFAULT_DIR_LIMIT).ok();
    }
    Ok(ToolOutput {
        text: out,
        attachments: Vec::new(),
        metadata: json!({"path": relative, "entries": entries.len(), "directory": true}),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tool::ToolContext;
    use std::collections::{BTreeMap, HashMap};
    use std::fs;
    use std::io;
    use std::sync::Mutex;

    pub(crate) struct MemoryWorkspaceFs(Mutex<HashMap<PathBuf, Vec<u8>>>);

    impl MemoryWorkspaceFs {
        pub(crate) fn with_file(path: impl Into<PathBuf>, bytes: impl Into<Vec<u8>>) -> Self {
            Self(Mutex::new(HashMap::from([(path.into(), bytes.into())])))
        }

        pub(crate) fn with_files(files: impl IntoIterator<Item = (PathBuf, Vec<u8>)>) -> Self {
            Self(Mutex::new(files.into_iter().collect()))
        }

        fn lock(&self) -> io::Result<std::sync::MutexGuard<'_, HashMap<PathBuf, Vec<u8>>>> {
            self.0.lock().map_err(|_| io::Error::other("memory workspace lock poisoned"))
        }

        pub(crate) fn file(&self, path: impl AsRef<Path>) -> Vec<u8> {
            self.lock()
                .expect("memory workspace lock")
                .get(path.as_ref())
                .cloned()
                .unwrap_or_default()
        }
    }

    impl neurust_core::tool::WorkspaceFs for MemoryWorkspaceFs {
        fn metadata(
            &self,
            path: &neurust_core::tool::WorkspacePath,
        ) -> io::Result<neurust_core::tool::WorkspaceMetadata> {
            let files = self.lock()?;
            if let Some(bytes) = files.get(path.as_path()) {
                return Ok(neurust_core::tool::WorkspaceMetadata {
                    kind: neurust_core::tool::WorkspaceEntryKind::File,
                    len: bytes.len() as u64,
                });
            }
            if path.as_path().as_os_str().is_empty()
                || files.keys().any(|candidate| candidate.starts_with(path.as_path()))
            {
                return Ok(neurust_core::tool::WorkspaceMetadata {
                    kind: neurust_core::tool::WorkspaceEntryKind::Directory,
                    len: 0,
                });
            }
            Err(io::Error::new(io::ErrorKind::NotFound, "not found in memory workspace"))
        }

        fn read_file(&self, path: &neurust_core::tool::WorkspacePath) -> io::Result<Vec<u8>> {
            self.lock()?.get(path.as_path()).cloned().ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "not found in memory workspace")
            })
        }

        fn read_dir(
            &self,
            path: &neurust_core::tool::WorkspacePath,
        ) -> io::Result<Vec<neurust_core::tool::WorkspaceDirEntry>> {
            let files = self.lock()?;
            let mut entries = BTreeMap::new();
            for (candidate, bytes) in files.iter() {
                let Ok(relative) = candidate.strip_prefix(path.as_path()) else { continue };
                let Some(name) = relative.components().next() else { continue };
                let name = name.as_os_str().to_os_string();
                let is_dir = relative.components().count() > 1;
                entries.entry(name.clone()).or_insert_with(|| {
                    neurust_core::tool::WorkspaceDirEntry {
                        name,
                        metadata: neurust_core::tool::WorkspaceMetadata {
                            kind: if is_dir {
                                neurust_core::tool::WorkspaceEntryKind::Directory
                            } else {
                                neurust_core::tool::WorkspaceEntryKind::File
                            },
                            len: if is_dir { 0 } else { bytes.len() as u64 },
                        },
                    }
                });
            }
            Ok(entries.into_values().collect())
        }

        fn create_dir_all(&self, _path: &neurust_core::tool::WorkspacePath) -> io::Result<()> {
            Ok(())
        }

        fn write_atomic(
            &self,
            path: &neurust_core::tool::WorkspacePath,
            bytes: &[u8],
        ) -> io::Result<()> {
            self.lock()?.insert(path.as_path().to_path_buf(), bytes.to_vec());
            Ok(())
        }

        fn remove_file(&self, path: &neurust_core::tool::WorkspacePath) -> io::Result<()> {
            self.lock()?.remove(path.as_path());
            Ok(())
        }

        fn rename(
            &self,
            from: &neurust_core::tool::WorkspacePath,
            to: &neurust_core::tool::WorkspacePath,
        ) -> io::Result<()> {
            let mut files = self.lock()?;
            let bytes = files.remove(from.as_path()).ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, "not found in memory workspace")
            })?;
            files.insert(to.as_path().to_path_buf(), bytes);
            Ok(())
        }
    }

    fn ctx(cwd: &Path) -> (PathBuf, ToolContext) {
        let root = cwd.to_path_buf();
        let context = ToolContext {
            workspace_fs: None,
            identity: std::sync::Arc::new(neurust_core::identity::Identity::anonymous()),
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            session_id: "ses_1".to_string(),
            message_id: "msg_1".to_string(),
            call_id: "call_1".to_string(),
            agent: neurust_core::agent::Agent {
                id: "build".to_string(),
                name: "Build".to_string(),
                model: None,
                description: None,
                mode: neurust_core::config::AgentMode::Primary,
                hidden: false,
                color: None,
                steps: None,
                temperature: None,
                top_p: None,
                reasoning_effort: None,
                system: None,
                permissions: None,
                tools: Default::default(),
                builtin: true,
                source: None,
            },
            cwd: cwd.to_path_buf(),
            workspace_root: root.clone(),
            bus: neurust_core::bus::Bus::new(8),
            permissions: None,
        };
        (root, context)
    }

    #[tokio::test]
    async fn reads_text_with_line_numbers() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("main.rs"), "fn main() {\n    println!(\"hi\");\n}\n").unwrap();
        let (root, context) = ctx(dir.path());
        let output = ReadTool.execute(&context, json!({"path": "main.rs"})).await.unwrap();
        assert!(output.text.contains("1: fn main() {"));
        assert!(output.text.contains("3: }"));
        assert_eq!(output.metadata["lines"], 3);
        assert_eq!(context.workspace_root, root);
    }

    #[tokio::test]
    async fn reads_through_the_injected_workspace_capability() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("main.rs"), "host file contents").unwrap();
        let (_, mut context) = ctx(dir.path());
        context.workspace_fs = Some(std::sync::Arc::new(MemoryWorkspaceFs::with_file(
            "main.rs",
            b"capability file contents".to_vec(),
        )));

        let output = ReadTool.execute(&context, json!({"path": "main.rs"})).await.unwrap();
        assert!(output.text.contains("1: capability file contents"));
        assert!(!output.text.contains("host file contents"));
    }

    #[tokio::test]
    async fn capability_reads_reject_paths_outside_the_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let (_, mut context) = ctx(dir.path());
        context.workspace_fs = Some(std::sync::Arc::new(MemoryWorkspaceFs::with_file(
            "inside.txt",
            b"inside".to_vec(),
        )));

        let error =
            ReadTool.execute(&context, json!({"path": "../outside.txt"})).await.unwrap_err();
        assert!(error.to_string().contains("outside the workspace capability"));
    }

    /// A file past the line cap must say there is more, and say where to resume.
    ///
    /// A 5,000-line file stops at 2,000 lines, well inside the byte cap, and used
    /// to come back with nothing saying the other 3,000 existed. A model that
    /// does not know there is a rest will not ask for it, and a silent truncation
    /// is indistinguishable from a full read.
    #[tokio::test]
    async fn a_page_stopped_by_the_line_cap_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let text: String = (1..=5_000).map(|n| format!("line {n}\n")).collect();
        fs::write(dir.path().join("big.txt"), &text).unwrap();
        let (_, context) = ctx(dir.path());

        let output = ReadTool.execute(&context, json!({"path": "big.txt"})).await.unwrap();
        assert!(
            output.text.contains("use offset=2001"),
            "the page stopped at the line cap without saying so: {}",
            output.text.lines().last().unwrap_or_default()
        );
    }

    /// The resume offset has to land on the next real line, not on a guess.
    ///
    /// Following the marker is the whole mechanism, so an offset that is off by
    /// one either drops a line or repeats it, silently, on every page after the
    /// first.
    #[tokio::test]
    async fn following_the_marker_walks_the_whole_file_without_gaps() {
        let dir = tempfile::tempdir().unwrap();
        let text: String = (1..=5_000).map(|n| format!("line {n}\n")).collect();
        fs::write(dir.path().join("big.txt"), &text).unwrap();
        let (_, context) = ctx(dir.path());

        let mut seen: Vec<u32> = Vec::new();
        let mut offset: Option<u32> = None;
        for _ in 0..16 {
            let mut input = json!({"path": "big.txt"});
            if let Some(offset) = offset {
                input["offset"] = json!(offset);
            }
            let page = ReadTool.execute(&context, input).await.unwrap();
            for line in page.text.lines() {
                // The reader emits `2001: line 2001`, so the number under test is
                // after the prefix, not before it.
                if let Some((_, content)) = line.split_once(": ")
                    && let Some(number) = content
                        .strip_prefix("line ")
                        .and_then(|rest| rest.trim().parse::<u32>().ok())
                {
                    seen.push(number);
                }
            }
            match page.text.rfind("use offset=").and_then(|at| {
                page.text[at + "use offset=".len()..]
                    .chars()
                    .take_while(char::is_ascii_digit)
                    .collect::<String>()
                    .parse::<u32>()
                    .ok()
            }) {
                Some(next) => offset = Some(next),
                None => break,
            }
        }
        assert_eq!(seen.len(), 5_000, "the walk reached {} of 5000 lines", seen.len());
        assert!(
            seen.windows(2).all(|pair| pair[1] == pair[0] + 1),
            "the walk skipped or repeated a line"
        );
    }

    /// A file inside every bound is not truncated, and must not claim it was.
    #[tokio::test]
    async fn a_whole_file_is_not_reported_as_truncated() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("small.txt"), "one\ntwo\n").unwrap();
        let (_, context) = ctx(dir.path());
        let output = ReadTool.execute(&context, json!({"path": "small.txt"})).await.unwrap();
        assert!(
            !output.text.contains("truncated"),
            "a two-line file was reported as cut: {}",
            output.text
        );
    }

    /// A read that runs off the end of the file is not an empty page with a
    /// marker pointing nowhere.
    #[tokio::test]
    async fn reading_past_the_end_returns_nothing_rather_than_a_phantom_page() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("small.txt"), "one\ntwo\n").unwrap();
        let (_, context) = ctx(dir.path());
        let output =
            ReadTool.execute(&context, json!({"path": "small.txt", "offset": 900})).await.unwrap();
        assert!(
            !output.text.contains("use offset="),
            "an empty page announced a continuation: {}",
            output.text
        );
    }

    #[tokio::test]
    async fn honors_offset_and_limit() {
        let dir = tempfile::tempdir().unwrap();
        let text: String = (1..=100).map(|n| format!("line {n}\n")).collect();
        fs::write(dir.path().join("big.txt"), &text).unwrap();
        let (_, context) = ctx(dir.path());
        let output = ReadTool
            .execute(&context, json!({"path": "big.txt", "offset": 10, "limit": 3}))
            .await
            .unwrap();
        assert!(output.text.starts_with("10: line 10"));
        assert!(output.text.contains("12: line 12"));
        assert!(!output.text.contains("13: line 13"));
    }

    #[tokio::test]
    async fn lists_directories() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/lib.rs"), "pub fn a() {}").unwrap();
        fs::write(dir.path().join("README.md"), "# hi").unwrap();
        let (_, context) = ctx(dir.path());
        let output = ReadTool.execute(&context, json!({"path": "."})).await.unwrap();
        assert!(output.text.contains("src/"));
        assert!(output.text.contains("README.md (4 bytes)"));
        assert_eq!(output.metadata["directory"], true);
    }

    #[tokio::test]
    async fn directory_listing_hides_common_secret_files() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join(".env"), "TOKEN=secret").unwrap();
        fs::write(dir.path().join("server.pem"), "private key").unwrap();
        fs::write(dir.path().join("README.md"), "public").unwrap();
        let (_, context) = ctx(dir.path());
        let output = ReadTool.execute(&context, json!({"path": "."})).await.unwrap();
        assert!(!output.text.contains(".env"));
        assert!(!output.text.contains("server.pem"));
        assert!(output.text.contains("README.md"));
    }

    #[tokio::test]
    async fn missing_files_are_tool_errors() {
        let dir = tempfile::tempdir().unwrap();
        let (_, context) = ctx(dir.path());
        let err = ReadTool.execute(&context, json!({"path": "nope.txt"})).await.unwrap_err();
        assert!(err.to_string().contains("nope.txt"));
    }

    #[tokio::test]
    async fn missing_path_is_a_tool_error() {
        let dir = tempfile::tempdir().unwrap();
        let (_, context) = ctx(dir.path());
        assert!(ReadTool.execute(&context, json!({})).await.is_err());
    }

    #[tokio::test]
    async fn empty_files_report_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("empty.txt"), "").unwrap();
        let (_, context) = ctx(dir.path());
        let output = ReadTool.execute(&context, json!({"path": "empty.txt"})).await.unwrap();
        assert!(output.text.contains("empty"));
    }
}
