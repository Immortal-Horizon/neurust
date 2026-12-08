//! The built-in tool set.
//!
//! Building it is the toolbox's business, not the engine's: the engine knows the
//! protocol, the [`Tool`] trait, the context a tool runs in and the
//! configuration the host wrote, and nothing about which tools exist.
//!
//! A host that wants a filesystem and a shell takes this crate. A host that
//! wants an agent talking to its own service does not, and gets an engine with
//! no tools in it.

use neurust::config::{Config, SandboxConfig, ShellConfig, ToolsConfig};
use neurust::identity::Identity;
use neurust::tool::Tool;
use neurust::tool::ToolRegistry;
use std::sync::Arc;

use crate::search;
use crate::tool::{
    edit, glob, grep, patch, question, read, sandbox, shell, task, webfetch, websearch, write,
};

/// The built-in tools, with no configuration applied.
///
/// The defaults, for a host that wants a filesystem and a shell and has said
/// nothing else.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust_tools::toolbox;
///
/// let tools = toolbox::builtin();
/// let names = tools.scope().names();
///
/// assert!(names.contains(&"read"));
/// assert!(names.contains(&"shell"));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn builtin() -> ToolRegistry {
    builtin_with_search(search::Registry::new())
}

/// The built-ins, with `websearch` included if the config has an instance to
/// search.
///
/// The host's configuration reaches the tools it names: `sandbox.image`
/// reaches the container request, `shell.path` and `shell.args` reach the
/// shell, `formatter` reaches the tools that format, and `tools` reaches the
/// tools that wait.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use neurust::config::Config;
/// use neurust::identity::Identity;
/// use neurust_tools::toolbox;
///
/// let config = Config::default();
/// let tools = toolbox::from_config(&config, &Identity::anonymous());
///
/// // `websearch` is conditional where every other tool is not: it is the only
/// // one whose absence is normal, because search needs an instance and most
/// // configurations do not have one.
/// assert!(!tools.scope().names().contains(&"websearch"));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn from_config(config: &Config, identity: &Identity) -> ToolRegistry {
    from_config_with_consent(config, None, identity)
}

/// As [`from_config`], and with somewhere to ask the user about sending a
/// query off the machine.
#[must_use]
pub fn from_config_with_consent(
    config: &Config,
    consent: Option<Arc<search::consent::ConsentGate>>,
    identity: &Identity,
) -> ToolRegistry {
    builtin_with_consent(
        search::from_config(&config.websearch, &identity.user_agent()),
        consent,
        config.sandbox.clone(),
        config.shell.clone(),
        config.tools,
        config.formatter.clone(),
        &identity.user_agent(),
    )
}

/// The built-ins plus `websearch`, when the config has somewhere to search.
///
/// `websearch` is conditional where every other tool is not, because it is
/// the only one whose absence is normal: search needs an instance, and most
/// configurations do not have one. Advertising it anyway would spend a turn
/// discovering that.
#[must_use]
pub fn builtin_with_search(search: search::Registry) -> ToolRegistry {
    let identity = Identity::anonymous();
    builtin_with_consent(
        search,
        None,
        SandboxConfig::default(),
        ShellConfig::default(),
        ToolsConfig::default(),
        neurust::config::FormatterConfig::Disabled,
        &identity.user_agent(),
    )
}

/// As [`builtin_with_search`], with the permission gate a hosted provider needs
/// before its first query leaves the machine.
///
/// `sandbox` is passed from the config edge so the tool describes requests
/// using the configured image and interpreter defaults. Runtime selection and
/// launch remain host responsibilities.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn builtin_with_consent(
    search: search::Registry,
    consent: Option<Arc<search::consent::ConsentGate>>,
    sandbox: SandboxConfig,
    config_shell: ShellConfig,
    config_tools: ToolsConfig,
    config_formatter: neurust::config::FormatterConfig,
    user_agent: &str,
) -> ToolRegistry {
    let formatter = config_formatter;
    let mut base: Vec<Arc<dyn Tool>> = vec![
        Arc::new(read::ReadTool),
        Arc::new(write::WriteTool::new(formatter.clone())),
        Arc::new(edit::EditTool::new(formatter.clone())),
        Arc::new(patch::PatchTool::new(formatter)),
        Arc::new(glob::GlobTool),
        Arc::new(grep::GrepTool),
        Arc::new(shell::ShellTool::new(config_shell.clone())),
        Arc::new(webfetch::WebFetchTool::new(config_tools.webfetch_timeout_ms(), user_agent)),
        Arc::new(sandbox::SandboxTool::new(sandbox)),
        Arc::new(task::TaskTool),
        Arc::new(question::QuestionTool),
    ];
    if search.enabled() {
        let registry = Arc::new(search);
        let tool = match consent {
            Some(gate) => websearch::WebSearchTool { registry, consent: Some(gate) },
            None => websearch::WebSearchTool { registry, consent: None },
        };
        base.push(Arc::new(tool));
    }
    ToolRegistry::new(base)
}

#[cfg(test)]
mod tests {
    use super::builtin;

    #[test]
    fn browser_tool_is_not_registered() {
        assert!(!builtin().scope().names().contains(&"browser"));
    }
}
