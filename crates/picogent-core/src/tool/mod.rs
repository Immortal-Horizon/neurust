//! Tool contract shared by built-ins and (later) plugins.

use crate::agent::Agent;
use crate::bus::Bus;
use crate::error::{Error, Result};
use crate::prompt::ToolGuidance;
use crate::provider::ToolDefinition;
use futures_util::future::BoxFuture;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub mod edit;
pub mod browser;
pub mod mcp;
pub mod glob;
pub mod grep;
pub mod read;
pub mod shell;
pub mod webfetch;
pub mod write;

/// Everything a tool needs to run, resolved once per call.
#[derive(Clone)]
pub struct ToolContext {
    pub session_id: String,
    pub message_id: String,
    pub call_id: String,
    pub agent: Agent,
    pub cwd: PathBuf,
    pub workspace_root: PathBuf,
    pub bus: Bus,
    pub permissions: Option<Arc<crate::permission::SessionPermissions>>,
}

#[derive(Clone, Debug, Default)]
pub struct ToolOutput {
    /// Text handed to the model.
    pub text: String,
    /// Images or files surfaced to the UI without polluting the text.
    pub attachments: Vec<Attachment>,
    /// Structured metadata for rich rendering (diffs, exit codes, matches).
    pub metadata: Value,
}

#[derive(Clone, Debug)]
pub struct Attachment {
    pub kind: AttachmentKind,
    pub uri: String,
    pub media_type: String,
    pub name: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttachmentKind {
    Image,
    File,
}

pub trait Tool: Send + Sync {
    fn name(&self) -> &'static str;
    fn description(&self) -> &'static str;
    /// JSON Schema for the tool's input.
    fn schema(&self) -> Value;
    /// Permission action this tool is gated by; defaults to the tool name.
    fn permission_action(&self) -> &'static str {
        self.name()
    }
    /// One-line guidance for the system prompt.
    fn guidance(&self) -> &'static str {
        ""
    }
    /// Resources the permission check applies to. Empty means "any".
    fn permission_resources(&self, input: &Value) -> Vec<String> {
        let _ = input;
        vec![]
    }

    fn execute<'a>(&'a self, ctx: &'a ToolContext, input: Value) -> BoxFuture<'a, Result<ToolOutput>>;
}

pub struct ToolRegistry {
    tools: Vec<Arc<dyn Tool>>,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        ToolRegistry::builtin()
    }
}

impl ToolRegistry {
    pub fn builtin() -> Self {
        ToolRegistry {
            tools: vec![
                Arc::new(read::ReadTool),
                Arc::new(write::WriteTool),
                Arc::new(edit::EditTool),
                Arc::new(glob::GlobTool),
                Arc::new(grep::GrepTool),
                Arc::new(shell::ShellTool),
                Arc::new(webfetch::WebFetchTool),
                Arc::new(browser::BrowserTool),
                Arc::new(mcp::McpTool),
            ],
        }
    }

    pub fn with(mut self, tool: Arc<dyn Tool>) -> Self {
        self.tools.push(tool);
        self
    }

    pub fn list(&self) -> &[Arc<dyn Tool>] {
        &self.tools
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        if let Some(tool) = self.tools.iter().find(|tool| tool.name() == name) {
            return Some(Arc::clone(tool));
        }
        // Accept the legacy names the models are trained on.
        self.tools
            .iter()
            .find(|tool| aliases(tool.name()).contains(&name))
            .map(Arc::clone)
    }

    /// Tool definitions offered to a model, filtered by the agent's tool map.
    pub fn definitions(&self, agent: &Agent) -> Vec<ToolDefinition> {
        self.tools
            .iter()
            .filter(|tool| agent.tools.get(tool.name()).copied().unwrap_or(true))
            .map(|tool| ToolDefinition {
                name: tool.name().to_string(),
                description: tool.description().to_string(),
                schema: tool.schema(),
            })
            .collect()
    }

    pub fn guidance(&self, agent: &Agent) -> Vec<ToolGuidance> {
        self.tools
            .iter()
            .filter(|tool| agent.tools.get(tool.name()).copied().unwrap_or(true))
            .map(|tool| ToolGuidance { name: tool.name(), line: tool.guidance() })
            .filter(|guidance| !guidance.line.is_empty())
            .collect()
    }

    pub fn tool_map(&self) -> HashMap<&'static str, bool> {
        self.tools.iter().map(|tool| (tool.name(), true)).collect()
    }
}

/// Alternate names accepted for a tool, for model compatibility.
pub fn aliases(name: &'static str) -> &'static [&'static str] {
    match name {
        "shell" => &["bash", "run", "terminal"],
        "read" => &["view", "cat"],
        "write" => &["create"],
        "edit" => &["str_replace", "str_replace_editor"],
        "glob" => &["find", "search_files"],
        "grep" => &["search", "search_content"],
        "webfetch" => &["fetch", "web_fetch"],
        _ => &[],
    }
}

/// Helpers shared by tools -------------------------------------------------

pub fn ok(text: impl Into<String>) -> Result<ToolOutput> {
    Ok(ToolOutput { text: text.into(), attachments: Vec::new(), metadata: Value::Null })
}

/// Reads a required string parameter, attributing failures to `tool`.
pub fn required_param(tool: &str, input: &Value, key: &str) -> Result<String> {
    input
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| Error::tool(tool, format!("missing required parameter `{key}`")))
}

/// Expands `~` and resolves a possibly relative path against `cwd`.
pub fn resolve_path(cwd: &std::path::Path, path: &str) -> PathBuf {
    let expanded = expand_home(path);
    let candidate = PathBuf::from(expanded);
    if candidate.is_absolute() {
        return candidate;
    }
    cwd.join(candidate)
}

pub fn expand_home(path: &str) -> String {
    if path == "~" {
        return crate::paths::home().to_string_lossy().to_string();
    }
    if let Some(rest) = path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")) {
        return crate::paths::home().join(rest).to_string_lossy().to_string();
    }
    if let Some(rest) = path.strip_prefix("$HOME/").or_else(|| path.strip_prefix("$HOME\\")) {
        return crate::paths::home().join(rest).to_string_lossy().to_string();
    }
    path.to_string()
}

/// Normalizes a path for display: forward slashes and a `./`-free relative form.
pub fn display_path(root: &std::path::Path, path: &std::path::Path) -> String {
    let text = path.strip_prefix(root).unwrap_or(path).to_string_lossy().replace('\\', "/");
    if text.is_empty() {
        ".".to_string()
    } else {
        text
    }
}

pub fn object_schema(properties: Value, required: &[&str]) -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": properties,
        "additionalProperties": false,
    });
    if !required.is_empty() {
        schema
            .as_object_mut()
            .unwrap()
            .insert("required".to_string(), json!(required));
    }
    schema
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_relative_and_absolute_paths() {
        let cwd = std::path::Path::new("/workspace");
        assert_eq!(resolve_path(cwd, "src/main.rs"), PathBuf::from("/workspace/src/main.rs"));
        assert_eq!(resolve_path(cwd, "/etc/hosts"), PathBuf::from("/etc/hosts"));
        assert_eq!(resolve_path(cwd, "./src/main.rs"), PathBuf::from("/workspace/./src/main.rs"));
    }

    #[test]
    fn expands_home() {
        let expanded = expand_home("~/.config/picogent");
        assert!(!expanded.starts_with('~'));
        assert!(expanded.ends_with(".config/picogent") || expanded.ends_with("picogent"));
    }

    #[test]
    fn display_paths_are_relative_with_forward_slashes() {
        let root = std::path::Path::new("/workspace");
        assert_eq!(display_path(root, std::path::Path::new("/workspace/src/main.rs")), "src/main.rs");
        assert_eq!(display_path(root, root), ".");
        assert_eq!(display_path(root, std::path::Path::new("/other/file.rs")), "/other/file.rs");
    }

    #[test]
    fn object_schema_marks_required_fields() {
        let schema = object_schema(json!({"path": {"type": "string"}}), &["path"]);
        assert_eq!(schema["required"], json!(["path"]));
        assert_eq!(schema["additionalProperties"], json!(false));
    }

    #[test]
    fn aliases_cover_legacy_names() {
        assert!(aliases("shell").contains(&"bash"));
        assert!(aliases("read").is_empty() == false);
    }
}
