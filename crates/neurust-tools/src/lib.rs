//! Small, capability-based example tools for applications built with Neurust.
//!
//! This crate is a starting point, not a complete toolbox. It demonstrates how
//! to implement tools that use the host-provided
//! [`neurust_core::tool::WorkspaceFs`] capability.
//! Applications that need process execution, web access, search, browser
//! automation, or richer coding tools should provide those as host-owned tools.

use futures_util::future::BoxFuture;
use neurust_core::error::{Error, Result};
use neurust_core::tool::{
    Tool, ToolContext, ToolOutput, ToolPolicy, ToolRegistration, ToolRegistry, WorkspaceFsAccess,
    WorkspacePath, object_schema,
};
use serde_json::{Value, json};
use std::sync::Arc;

/// Example tools intended for SDK users to copy and adapt.
pub mod sample {
    use super::*;
    use std::path::PathBuf;

    const MAX_READ_BYTES: usize = 1024 * 1024;
    const MAX_WRITE_BYTES: usize = 1024 * 1024;
    const OUTPUT_REFERENCE_PREFIX: &str = "neurust-output://";

    /// Build the small example toolbox: workspace-scoped `read` and `write`.
    #[must_use]
    pub fn builtin() -> ToolRegistry {
        ToolRegistry::new(vec![
            Arc::new(ToolRegistration::new(Arc::new(ReadFile)).with_policy(Arc::new(ReadPolicy))),
            Arc::new(ToolRegistration::new(Arc::new(WriteFile)).with_policy(Arc::new(WritePolicy))),
        ])
    }

    struct ReadFile;
    impl Tool for ReadFile {
        fn name(&self) -> &'static str {
            "read"
        }
        fn description(&self) -> &'static str {
            "Read a UTF-8 file inside the host-granted workspace."
        }
        fn schema(&self) -> Value {
            object_schema(json!({"path": {"type": "string"}}), &["path"])
        }
        fn execute<'a>(
            &'a self,
            ctx: &'a ToolContext,
            input: Value,
        ) -> BoxFuture<'a, Result<ToolOutput>> {
            Box::pin(async move {
                if let Some(reference) = input
                    .get("path")
                    .and_then(Value::as_str)
                    .and_then(|path| path.strip_prefix(OUTPUT_REFERENCE_PREFIX))
                {
                    let store = ctx.output_store.as_ref().ok_or_else(|| {
                        Error::tool("read", "host did not grant oversized-output access")
                    })?;
                    let text =
                        store
                            .read(reference)
                            .map_err(|error| Error::tool("read", error))?
                            .ok_or_else(|| Error::tool("read", "output reference was not found"))?;
                    if text.len() > MAX_READ_BYTES {
                        return Err(Error::tool(
                            "read",
                            "stored output exceeds the 1 MiB sample limit",
                        ));
                    }
                    return Ok(ToolOutput { text, attachments: Vec::new(), metadata: Value::Null });
                }
                let path = required_path("read", &input)?;
                let fs = ctx
                    .workspace_fs
                    .as_ref()
                    .ok_or_else(|| Error::tool("read", "host did not grant workspace access"))?;
                let bytes =
                    fs.read_file(&path).map_err(|error| Error::tool("read", error.to_string()))?;
                if bytes.len() > MAX_READ_BYTES {
                    return Err(Error::tool("read", "file exceeds the 1 MiB sample limit"));
                }
                let text = String::from_utf8(bytes)
                    .map_err(|_| Error::tool("read", "file is not valid UTF-8"))?;
                Ok(ToolOutput { text, attachments: Vec::new(), metadata: Value::Null })
            })
        }
    }

    struct ReadPolicy;
    impl ToolPolicy for ReadPolicy {
        fn permission_action(&self, _tool: &dyn Tool) -> &'static str {
            "read"
        }
        fn permission_resources(
            &self,
            _tool: &dyn Tool,
            _ctx: &ToolContext,
            input: &Value,
        ) -> Vec<String> {
            input.get("path").and_then(Value::as_str).map(str::to_owned).into_iter().collect()
        }
        fn workspace_fs_access(
            &self,
            _tool: &dyn Tool,
            _input: &Value,
        ) -> Option<WorkspaceFsAccess> {
            Some(WorkspaceFsAccess::Read)
        }
        fn can_read_spilled_attachments(&self) -> bool {
            true
        }
        fn workspace_read_paths(
            &self,
            _tool: &dyn Tool,
            ctx: &ToolContext,
            input: &Value,
        ) -> Vec<PathBuf> {
            input
                .get("path")
                .and_then(Value::as_str)
                .filter(|path| !path.starts_with(OUTPUT_REFERENCE_PREFIX))
                .map(|path| vec![ctx.cwd.join(path)])
                .unwrap_or_default()
        }
    }

    struct WriteFile;
    impl Tool for WriteFile {
        fn name(&self) -> &'static str {
            "write"
        }
        fn description(&self) -> &'static str {
            "Replace a UTF-8 file inside the host-granted workspace."
        }
        fn schema(&self) -> Value {
            object_schema(
                json!({"path": {"type": "string"}, "content": {"type": "string", "maxLength": MAX_WRITE_BYTES}}),
                &["path", "content"],
            )
        }
        fn execute<'a>(
            &'a self,
            ctx: &'a ToolContext,
            input: Value,
        ) -> BoxFuture<'a, Result<ToolOutput>> {
            Box::pin(async move {
                let path = required_path("write", &input)?;
                let content = input
                    .get("content")
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::tool("write", "`content` must be a string"))?;
                if content.len() > MAX_WRITE_BYTES {
                    return Err(Error::tool("write", "content exceeds the 1 MiB sample limit"));
                }
                let fs = ctx
                    .workspace_fs
                    .as_ref()
                    .ok_or_else(|| Error::tool("write", "host did not grant workspace access"))?;
                fs.write_atomic(&path, content.as_bytes())
                    .map_err(|error| Error::tool("write", error.to_string()))?;
                Ok(ToolOutput {
                    text: format!("Wrote {} bytes to {}", content.len(), path.as_path().display()),
                    attachments: Vec::new(),
                    metadata: Value::Null,
                })
            })
        }
    }

    struct WritePolicy;
    impl ToolPolicy for WritePolicy {
        fn permission_action(&self, _tool: &dyn Tool) -> &'static str {
            "write"
        }
        fn permission_resources(
            &self,
            _tool: &dyn Tool,
            _ctx: &ToolContext,
            input: &Value,
        ) -> Vec<String> {
            input.get("path").and_then(Value::as_str).map(str::to_owned).into_iter().collect()
        }
        fn may_write_workspace(&self, _tool: &dyn Tool, _input: &Value) -> bool {
            true
        }
        fn workspace_fs_access(
            &self,
            _tool: &dyn Tool,
            _input: &Value,
        ) -> Option<WorkspaceFsAccess> {
            Some(WorkspaceFsAccess::Write)
        }
    }

    fn required_path(tool: &str, input: &Value) -> Result<WorkspacePath> {
        let raw = input
            .get("path")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::tool(tool, "`path` must be a workspace-relative string"))?;
        WorkspacePath::new(raw).map_err(|error| Error::tool(tool, error.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::sample;

    #[test]
    fn sample_toolbox_registers_only_the_small_coding_examples() {
        let names = sample::builtin().scope().names();
        assert_eq!(names, vec!["read", "write"]);
    }
}
