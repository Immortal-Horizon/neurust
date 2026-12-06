//! Worker contracts for the built-in tool collection.
//!
//! Neurust defines the transport envelope and capability primitives. This
//! module owns the identifiers, nonsecret settings, and default limits for the
//! concrete tools shipped by `neurust-tools`.

use neurust::tool::worker::{DefaultResourceLimits, WorkerSpec, WorkspaceAccess};
use serde::{Deserialize, Serialize};

pub const READ: &str = "neurust-tools.read";
pub const GLOB: &str = "neurust-tools.glob";
pub const GREP: &str = "neurust-tools.grep";
pub const WRITE: &str = "neurust-tools.write";
pub const EDIT: &str = "neurust-tools.edit";
pub const PATCH: &str = "neurust-tools.patch";
pub const FORMATTER: &str = "neurust-tools.formatter";
pub const SHELL: &str = "neurust-tools.shell";
pub const WEBFETCH: &str = "neurust-tools.webfetch";
pub const WEBSEARCH: &str = "neurust-tools.websearch";
pub const BROWSER: &str = "neurust-tools.browser";

/// Nonsecret provider settings needed to reconstruct a search registry in a
/// worker process. Credentials are supplied through the host's credential
/// broker and are never included here.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WebSearchWorkerConfig {
    pub provider: Option<neurust::config::WebSearchSelection>,
    pub providers: std::collections::HashMap<String, neurust::config::SearchProviderConfig>,
    pub user_agent: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WrappedFormatterConfig {
    pub formatter: neurust::config::FormatterConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WrappedShellConfig {
    pub config: neurust::config::ShellConfig,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WebFetchConfig {
    pub default_timeout_ms: u64,
    pub user_agent: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BrowserConfig {
    pub default_timeout_ms: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct FormatterConfig {
    pub config: neurust::config::FormatterConfig,
}

/// Build a typed engine contract for one built-in tool.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn spec(
    id: &str,
    config: serde_json::Value,
    workspace: WorkspaceAccess,
    memory_bytes: u64,
    process_count: u32,
    output_bytes: u32,
    default_timeout_ms: u64,
    max_timeout_ms: u64,
) -> WorkerSpec {
    WorkerSpec::new(
        id,
        config,
        workspace,
        DefaultResourceLimits { memory_bytes, process_count, output_bytes },
        default_timeout_ms,
        max_timeout_ms,
    )
}

/// Validate the built-in toolbox's typed config and capability contract.
/// Generic worker envelopes are validated by Neurust; every worker runtime
/// must also validate the specific tool ID it compiles before dispatch.
pub fn validate_request(request: &neurust::tool::worker::WorkerRequest) -> Result<(), String> {
    use neurust::tool::worker::WorkspaceAccess;

    let config = &request.tool.config;
    let expected_workspace = match request.tool.id.as_str() {
        READ | GLOB | GREP => {
            if !config.is_null() {
                return Err("built-in worker does not accept config".into());
            }
            WorkspaceAccess::ReadOnly
        }
        WRITE | EDIT | PATCH => {
            let parsed: WrappedFormatterConfig = parse_config(config, &request.tool.id)?;
            let _formatter = &parsed.formatter;
            WorkspaceAccess::ReadWrite
        }
        FORMATTER => {
            let parsed: FormatterConfig = parse_config(config, &request.tool.id)?;
            let _formatter = &parsed.config;
            if !request.capabilities.egress.is_empty() {
                return Err("formatter workers cannot receive network access".into());
            }
            let target = request
                .input
                .get("path")
                .and_then(serde_json::Value::as_str)
                .ok_or("formatter worker requires one workspace-relative target")?;
            let target = std::path::Path::new(target);
            if target.as_os_str().is_empty()
                || target.is_absolute()
                || target.components().any(|part| !matches!(part, std::path::Component::Normal(_)))
            {
                return Err("formatter target must be a normalized workspace-relative path".into());
            }
            if request.input.get("bom").and_then(serde_json::Value::as_bool).is_none() {
                return Err("formatter worker requires the target's UTF-8 marker state".into());
            }
            WorkspaceAccess::TargetWrite
        }
        SHELL => {
            let config: WrappedShellConfig = parse_config(config, &request.tool.id)?;
            if !(1_000..=600_000).contains(&config.config.timeout_ms)
                || config.config.path.as_ref().is_some_and(|path| {
                    path.is_empty() || path.len() > 4096 || path.chars().any(char::is_control)
                })
                || config.config.args.len() > 128
                || config
                    .config
                    .args
                    .iter()
                    .any(|arg| arg.len() > 4096 || arg.chars().any(char::is_control))
            {
                return Err("shell worker config is outside supported bounds".into());
            }
            WorkspaceAccess::ReadWrite
        }
        WEBFETCH => {
            let config: WebFetchConfig = parse_config(config, &request.tool.id)?;
            if !(1_000..=120_000).contains(&config.default_timeout_ms)
                || config.user_agent.is_empty()
                || config.user_agent.len() > 512
                || config.user_agent.chars().any(char::is_control)
            {
                return Err("webfetch worker config is outside supported bounds".into());
            }
            WorkspaceAccess::None
        }
        WEBSEARCH => {
            let config: WebSearchWorkerConfig = parse_config(config, &request.tool.id)?;
            if config.user_agent.is_empty()
                || config.user_agent.len() > 512
                || config.user_agent.chars().any(char::is_control)
                || config.providers.len() > 64
            {
                return Err("websearch worker config is outside supported bounds".into());
            }
            for (id, provider) in &config.providers {
                if id.is_empty()
                    || id.len() > 128
                    || id.chars().any(char::is_control)
                    || provider.categories.len() > 1024
                    || provider.language.len() > 64
                {
                    return Err("websearch provider settings are outside supported bounds".into());
                }
                if let Some(endpoint) = provider.url.as_deref() {
                    let url = reqwest::Url::parse(endpoint)
                        .map_err(|_| "websearch provider URL is invalid".to_owned())?;
                    if !matches!(url.scheme(), "http" | "https")
                        || url.host_str().is_none()
                        || !url.username().is_empty()
                        || url.password().is_some()
                        || url.query().is_some()
                        || url.fragment().is_some()
                    {
                        return Err(
                            "websearch provider URL must be http(s) without credentials, query, or fragment"
                                .into(),
                        );
                    }
                }
            }
            WorkspaceAccess::None
        }
        BROWSER => {
            let config: BrowserConfig = parse_config(config, &request.tool.id)?;
            if !(1_000..=120_000).contains(&config.default_timeout_ms) {
                return Err("browser worker timeout must be between 1000 and 120000 ms".into());
            }
            WorkspaceAccess::None
        }
        _ => {
            return Err(format!(
                "worker id `{}` is not registered by this toolbox",
                request.tool.id
            ));
        }
    };

    if request.tool.workspace != expected_workspace
        || request.capabilities.workspace != expected_workspace
    {
        return Err("worker workspace rights do not match the registered tool contract".into());
    }
    if !request.capabilities.sensitive_read_paths.is_empty() && request.tool.id != READ {
        return Err("only the read worker may receive sensitive workspace paths".into());
    }
    Ok(())
}

fn parse_config<T: serde::de::DeserializeOwned>(
    config: &serde_json::Value,
    id: &str,
) -> Result<T, String> {
    serde_json::from_value(config.clone())
        .map_err(|error| format!("worker `{id}` config is invalid: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use neurust::tool::worker::{CapabilityManifest, WorkerRequest};

    fn request(id: &str, config: serde_json::Value, workspace: WorkspaceAccess) -> WorkerRequest {
        WorkerRequest {
            protocol: neurust::tool::worker::PROTOCOL_VERSION,
            execution_id: "execution".into(),
            fence_generation: 1,
            session_id: "session".into(),
            call_id: "call".into(),
            tool: spec(id, config, workspace, 16 * 1024 * 1024, 1, 1024, 1_000, 5_000),
            input: serde_json::json!({}),
            policy_generation: 1,
            capabilities: CapabilityManifest {
                workspace,
                workspace_origin: None,
                external_workspace_roots: vec![],
                sensitive_read_paths: vec![],
                allow_hardlink_writes: false,
                egress: vec![],
                timeout_ms: 1_000,
                memory_bytes: 16 * 1024 * 1024,
                process_count: 1,
                output_bytes: 1024,
            },
        }
    }

    #[test]
    fn built_in_validator_checks_config_and_declared_rights() {
        let valid = request(READ, serde_json::Value::Null, WorkspaceAccess::ReadOnly);
        assert!(validate_request(&valid).is_ok());

        let wrong_rights = request(READ, serde_json::Value::Null, WorkspaceAccess::ReadWrite);
        assert!(validate_request(&wrong_rights).is_err());

        let unknown_config =
            request(READ, serde_json::json!({ "extra": true }), WorkspaceAccess::ReadOnly);
        assert!(validate_request(&unknown_config).is_err());
    }

    #[test]
    fn built_in_validator_rejects_unregistered_ids_and_malformed_config() {
        let unknown = request("example.custom", serde_json::Value::Null, WorkspaceAccess::None);
        assert!(validate_request(&unknown).is_err());

        let malformed_webfetch = request(
            WEBFETCH,
            serde_json::json!({ "default_timeout_ms": 1, "user_agent": "" }),
            WorkspaceAccess::None,
        );
        assert!(validate_request(&malformed_webfetch).is_err());
    }
}
