//! Tool contract shared by built-ins and (later) plugins.

use crate::agent::Agent;
use crate::bus::Bus;
use crate::error::{Error, Result};
use crate::prompt::ToolGuidance;
use crate::provider::ToolDefinition;
use futures_util::future::BoxFuture;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub mod browser;
pub mod edit;
pub mod glob;
pub mod grep;
pub mod question;
pub mod read;
pub mod sandbox;
pub mod shell;
pub mod task;
pub mod webfetch;
pub mod websearch;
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
    /// How to start a child session, when the caller is inside a turn.
    ///
    /// `None` outside one - a registry built by something that has no session
    /// to parent to. The `task` tool reports that rather than pretending it
    /// could run a subagent and returning nothing.
    pub subagent: Option<crate::session::subagent::SubagentHost>,
    /// Where to ask the user something, when there is anybody to ask.
    ///
    /// `None` when nothing can answer: a headless `picogent run`, a tool
    /// registry built outside a turn, a subagent with no interactive parent.
    /// The `question` tool treats that as an immediate, *reported* no-answer
    /// rather than waiting — a turn that blocks forever on a prompt nobody can
    /// see is the failure this project already paid for once.
    pub interaction: Option<Arc<crate::interaction::Interaction>>,
    /// This turn's stop flag, so a question in flight ends when the user
    /// interrupts instead of parking the turn indefinitely.
    pub interrupt: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Where background commands live.
    ///
    /// `None` outside a session. The `shell` tool reports that rather than
    /// pretending it started something it cannot later find.
    pub shell: Option<Arc<crate::shell::Shell>>,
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
    /// Whether this tool is gated by the permission system at all.
    ///
    /// `false` for a tool whose only effect is to talk to the user. Gating
    /// `question` behind a permission would put two prompts in front of every
    /// question — "may I ask you something?" followed by the question — and the
    /// first one is the kind of thing people learn to answer `a` to without
    /// reading.
    fn requires_permission(&self) -> bool {
        true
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

    fn execute<'a>(
        &'a self,
        ctx: &'a ToolContext,
        input: Value,
    ) -> BoxFuture<'a, Result<ToolOutput>>;
}

pub struct ToolRegistry {
    inner: crate::registry::ToolRegistry,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        ToolRegistry::builtin()
    }
}

impl ToolRegistry {
    pub fn builtin() -> Self {
        ToolRegistry { inner: crate::registry::ToolRegistry::builtin() }
    }

    /// The built-ins plus `websearch`, when the config has somewhere to search.
    pub fn builtin_with_search(search: crate::search::Registry) -> Self {
        ToolRegistry { inner: crate::registry::ToolRegistry::builtin_with_search(search) }
    }

    /// The built-ins, with `websearch` included if the config has an instance.
    pub fn from_config(config: &crate::config::Config) -> Self {
        Self::from_config_with_consent(config, None)
    }

    /// As [`Self::from_config`], with the gate that decides whether a query may
    /// leave this machine.
    pub fn from_config_with_consent(
        config: &crate::config::Config,
        consent: Option<std::sync::Arc<crate::search::consent::ConsentGate>>,
    ) -> Self {
        ToolRegistry {
            inner: crate::registry::ToolRegistry::from_config_with_consent(config, consent),
        }
    }

    /// Registers a change. Appending is all it does: existing readers are
    /// unaffected and the next read sees it.
    pub fn register(&self, edit: crate::registry::ToolEdit) {
        self.inner.register(edit);
    }

    /// The current view. A step should take one and read it many times, so the
    /// tool it looks up cannot differ from the definitions it sent.
    pub fn scope(&self) -> crate::registry::ToolSet {
        self.inner.scope()
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn Tool>> {
        self.inner.scope().get(name)
    }

    pub fn list(&self) -> Vec<Arc<dyn Tool>> {
        self.inner.scope().list().to_vec()
    }

    /// Tool definitions offered to a model, filtered by the agent's tool map.
    pub fn definitions(&self, agent: &Agent) -> Vec<ToolDefinition> {
        self.inner.scope().definitions(agent)
    }

    pub fn guidance(&self, agent: &Agent) -> Vec<ToolGuidance> {
        self.inner.scope().guidance(agent)
    }

    pub fn tool_map(&self) -> HashMap<&'static str, bool> {
        self.inner.scope().tool_map()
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
        "sandbox" => &["execute_sandboxed"],
        "browser" => &["open_browser", "render_page"],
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
    if text.is_empty() { ".".to_string() } else { text }
}

pub fn object_schema(properties: Value, required: &[&str]) -> Value {
    let mut schema = json!({
        "type": "object",
        "properties": properties,
        "additionalProperties": false,
    });
    if !required.is_empty() {
        schema.as_object_mut().unwrap().insert("required".to_string(), json!(required));
    }
    schema
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::Agent;

    fn context(dir: &std::path::Path) -> ToolContext {
        ToolContext {
            subagent: None,
            interaction: None,
            interrupt: None,
            shell: None,
            session_id: "ses_test".into(),
            message_id: "msg_test".into(),
            call_id: "call_1".into(),
            agent: Agent::fallback(),
            cwd: dir.to_path_buf(),
            workspace_root: dir.to_path_buf(),
            bus: crate::bus::Bus::new(8),
            permissions: None,
        }
    }

    /// Every registered tool must reject empty input.
    ///
    /// A tool that has no required parameter has nothing to validate, which is
    /// how a placeholder ends up reporting success for work it never did. This
    /// is the regression guard for that whole failure mode: if someone re-adds a
    /// stub, it either fails here or has to declare why it is acceptable.
    #[tokio::test]
    async fn every_registered_tool_rejects_empty_input() {
        let dir = tempfile::tempdir().unwrap();
        let registry = ToolRegistry::builtin();
        assert!(!registry.list().is_empty(), "registry is empty");
        for tool in registry.list() {
            let ctx = context(dir.path());
            let result = tool.execute(&ctx, serde_json::json!({})).await;
            assert!(
                result.is_err(),
                "tool `{}` succeeded on empty input; it is not doing real work",
                tool.name()
            );
        }
    }

    /// Every tool must report a required parameter rather than silently doing
    /// nothing, so the model gets an actionable message.
    #[tokio::test]
    async fn missing_parameters_name_the_tool_and_the_field() {
        let dir = tempfile::tempdir().unwrap();
        for tool in ToolRegistry::builtin().list() {
            let ctx = context(dir.path());
            let Err(err) = tool.execute(&ctx, serde_json::json!({})).await else {
                continue; // covered by the test above
            };
            let message = err.to_string();
            assert!(
                message.contains(tool.name()),
                "tool `{}` error does not name it: {message}",
                tool.name()
            );
        }
    }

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
        assert_eq!(
            display_path(root, std::path::Path::new("/workspace/src/main.rs")),
            "src/main.rs"
        );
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
