//! Configuration.
//!
//! The host names the files to look for and the directories to look in; this
//! module reads them, merging what it finds from lowest to highest precedence.
//! The names are the host's because an engine that looked for one product's
//! files would not be portable.

pub mod markdown;

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use toml::{Table, Value as TomlValue};

pub const MAX_CONFIG_DOCUMENT_BYTES: u64 = 4 * 1024 * 1024;

/// A formatter the configuration can turn on, off, or replace.
///
/// `formatter` is a key in the configuration file, so its meaning belongs to
/// whoever reads that file. `command` replaces the built-in's detection and
/// arguments entirely, the escape hatch for an unusual toolchain.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FormatterEntry {
    pub disabled: bool,
    /// The command line. `$FILE` is replaced with the path being formatted.
    pub command: Option<Vec<String>>,
    /// Extra environment for the formatter.
    pub environment: std::collections::HashMap<String, String>,
    /// Extensions this formatter claims, overriding the built-in's.
    pub extensions: Option<Vec<String>>,
}

/// `formatter = true` runs every built-in; a map configures them by name.
///
/// The bool is carried rather than being a unit variant because serde's untagged
/// enums match a unit variant against `null` and nothing else, `formatter = true`
/// would not deserialise, and the key would parse in nobody's config file and be
/// reported as unrecognised in everybody's.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FormatterConfig {
    /// No key at all.
    #[default]
    Disabled,
    /// `formatter = true` or `formatter = false`.
    ///
    /// `false` is kept distinct from `Disabled` so that writing a configuration
    /// back out does not silently turn an explicit `false` into an absent key,
    /// which reads to the next person as "never decided" rather than "decided no".
    Enabled(bool),
    Named(std::collections::BTreeMap<String, FormatterEntry>),
}

impl FormatterConfig {
    /// Whether nothing at all is configured to run.
    #[must_use]
    pub fn is_off(&self) -> bool {
        match self {
            FormatterConfig::Disabled => true,
            FormatterConfig::Enabled(on) => !on,
            FormatterConfig::Named(_) => false,
        }
    }

    /// Whether this formatter is on at all.
    ///
    /// Public because the toolbox asks it: the table of what runs is the
    /// toolbox's, and whether a formatter is enabled is the configuration's.
    #[must_use]
    pub fn enabled(&self, name: &str) -> bool {
        match self {
            FormatterConfig::Disabled | FormatterConfig::Enabled(false) => false,
            FormatterConfig::Enabled(true) => true,
            FormatterConfig::Named(map) => !map.get(name).is_some_and(|entry| entry.disabled),
        }
    }

    /// The configuration for one formatter, if it has any.
    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&FormatterEntry> {
        match self {
            FormatterConfig::Named(map) => map.get(name),
            _ => None,
        }
    }
}

/// The limits a sandboxed run is held to.
///
/// Derived from the host's settings, so the schema is the host's.
/// The knobs a single run may change.
#[derive(Clone, Copy, Debug)]
pub struct SandboxLimits {
    pub network: bool,
    pub read_write: bool,
    pub memory_mb: u64,
    pub cpus: f64,
    pub pids: u64,
}

impl Default for SandboxLimits {
    /// The values `SandboxConfig::default()` carries, named once here so there
    /// is no second copy to drift.
    fn default() -> Self {
        crate::config::SandboxConfig::default().limits()
    }
}

/// One configured search instance.
///
/// A key under `websearch.providers`, so the host's schema.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchProviderConfig {
    /// The instance. Nothing is searched without one.
    pub url: Option<String>,
    /// Engines to query. Empty uses the instance's own default.
    ///
    /// A free-text comma list because that is what SearXNG's own parameter
    /// takes; inventing a stricter enum here would only mean users needing the
    /// raw value anyway.
    pub categories: String,
    /// Two-letter code. Empty lets the instance decide.
    pub language: String,
    /// 0 none, 1 moderate, 2 strict.
    pub safesearch: u8,
    /// Ceiling on results handed to the model.
    pub max_results: usize,
}

impl Default for SearchProviderConfig {
    fn default() -> Self {
        SearchProviderConfig {
            url: None,
            categories: String::new(),
            language: String::new(),
            // Moderate by default. An agent that fetches arbitrary URLs
            // should not be able to opt into an unrestricted index by editing
            // one field, and strict breaks legitimate technical queries.
            safesearch: 1,
            max_results: 8,
        }
    }
}

// Permissions

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effect {
    Allow,
    Deny,
    #[default]
    Ask,
}

impl Effect {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Effect::Allow => "allow",
            Effect::Deny => "deny",
            Effect::Ask => "ask",
        }
    }
}

impl std::str::FromStr for Effect {
    type Err = ();

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "allow" => Ok(Effect::Allow),
            "deny" => Ok(Effect::Deny),
            "ask" => Ok(Effect::Ask),
            _ => Err(()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PermissionRule {
    pub action: String,
    pub resource: String,
    pub effect: Effect,
}

/// Accepts the compact TOML table form (`edit = "ask"` and nested resource
/// tables) and an explicit array of inline rule tables.
#[derive(Clone, Debug, Default)]
pub struct PermissionSpec(pub Vec<PermissionRule>);

impl PermissionSpec {
    #[must_use]
    pub fn rules(&self) -> &[PermissionRule] {
        &self.0
    }
}

impl<'de> Deserialize<'de> for PermissionSpec {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let document = PermissionSpecDocument::deserialize(deserializer)?;
        let rules = match document {
            PermissionSpecDocument::Rules(rules) => rules
                .into_iter()
                .map(|rule| PermissionRule {
                    action: rule.action,
                    resource: rule.resource,
                    effect: rule.effect,
                })
                .collect(),
            PermissionSpecDocument::Actions(actions) => {
                let mut rules = Vec::new();
                for (action, value) in actions {
                    match value {
                        PermissionAction::Effect(effect) => {
                            rules.push(PermissionRule { action, resource: "*".to_owned(), effect })
                        }
                        PermissionAction::Resources(resources) => {
                            rules.extend(resources.into_iter().map(|(resource, effect)| {
                                PermissionRule { action: action.clone(), resource, effect }
                            }));
                        }
                    }
                }
                rules
            }
        };
        Ok(PermissionSpec(rules))
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PermissionSpecDocument {
    Rules(Vec<PermissionRuleDocument>),
    Actions(BTreeMap<String, PermissionAction>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PermissionRuleDocument {
    #[serde(default = "wildcard_permission")]
    action: String,
    #[serde(default = "wildcard_permission")]
    resource: String,
    effect: Effect,
}

fn wildcard_permission() -> String {
    "*".to_owned()
}

#[derive(Deserialize)]
#[serde(untagged)]
enum PermissionAction {
    Effect(Effect),
    Resources(BTreeMap<String, Effect>),
}

impl Serialize for PermissionSpec {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for rule in &self.0 {
            seq.serialize_element(&RuleSpec {
                action: &rule.action,
                resource: &rule.resource,
                effect: rule.effect.as_str(),
            })?;
        }
        seq.end()
    }
}

#[derive(Serialize)]
struct RuleSpec<'a> {
    action: &'a str,
    resource: &'a str,
    effect: &'a str,
}

// Providers

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderConfig {
    pub name: Option<String>,
    /// Provider API dialect. When absent it is inferred from the provider id.
    pub api: Option<String>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub headers: HashMap<String, String>,
    pub models: HashMap<String, ModelOverride>,
    pub disabled: bool,
    /// Wall-clock limit on a request to this provider, in milliseconds.
    ///
    /// Was a 600s constant shared by all four dialects, so a single slow
    /// provider killed every turn after ten minutes regardless of which one it
    /// was. A self-hosted endpoint and a hosted API do not have the same
    /// patience.
    pub timeout_ms: Option<u64>,
}

impl ProviderConfig {
    /// The configured timeout, or the global default.
    ///
    /// Clamped to a second and an hour. Zero is not "no timeout": it would fail
    /// every request instantly, which looks like a broken endpoint rather than a
    /// setting.
    #[must_use]
    pub fn resolved_timeout_ms(&self) -> u64 {
        self.timeout_ms
            .unwrap_or(crate::provider::DEFAULT_TIMEOUT.as_millis() as u64)
            .clamp(1_000, 3_600_000)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelOverride {
    pub name: Option<String>,
    pub model_id: Option<String>,
    pub family: Option<String>,
    pub limit: Option<LimitOverride>,
    pub cost: Option<TomlValue>,
    pub disabled: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LimitOverride {
    pub context: Option<u64>,
    pub input: Option<u64>,
    pub output: Option<u64>,
}

impl ProviderConfig {
    /// API key configured for this provider.
    pub fn key(&self) -> Option<String> {
        self.api_key.clone()
    }

    pub fn base(&self) -> Option<String> {
        self.base_url.clone()
    }

    #[must_use]
    pub fn headers(&self) -> HashMap<String, String> {
        self.headers.clone()
    }
}

// Agents

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentMode {
    #[default]
    Primary,
    Subagent,
    All,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AgentConfig {
    pub model: Option<String>,
    pub description: Option<String>,
    pub mode: Option<AgentMode>,
    pub hidden: bool,
    pub color: Option<String>,
    pub steps: Option<u32>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub reasoning_effort: Option<String>,
    pub disabled: bool,
    pub permissions: Option<PermissionSpec>,
    pub system: Option<String>,
    pub tools: HashMap<String, bool>,
    pub source: Option<PathBuf>,
}

impl AgentConfig {
    /// Apply fields from a host or user override to these agent defaults.
    ///
    /// Present optional fields replace their defaults, and tool flags merge by
    /// name. `hidden` and `disabled` are additive because their config shape
    /// cannot distinguish an omitted `false` from an explicitly written one.
    #[must_use]
    pub fn with_overrides(mut self, overrides: Self) -> Self {
        if overrides.model.is_some() {
            self.model = overrides.model;
        }
        if overrides.description.is_some() {
            self.description = overrides.description;
        }
        if overrides.mode.is_some() {
            self.mode = overrides.mode;
        }
        self.hidden |= overrides.hidden;
        if overrides.color.is_some() {
            self.color = overrides.color;
        }
        if overrides.steps.is_some() {
            self.steps = overrides.steps;
        }
        if overrides.temperature.is_some() {
            self.temperature = overrides.temperature;
        }
        if overrides.top_p.is_some() {
            self.top_p = overrides.top_p;
        }
        if overrides.reasoning_effort.is_some() {
            self.reasoning_effort = overrides.reasoning_effort;
        }
        self.disabled |= overrides.disabled;
        if overrides.permissions.is_some() {
            self.permissions = overrides.permissions;
        }
        if overrides.system.is_some() {
            self.system = overrides.system;
        }
        self.tools.extend(overrides.tools);
        if overrides.source.is_some() {
            self.source = overrides.source;
        }
        self
    }
}

// MCP

/// Default cgroup memory ceiling for a persistent MCP server when its config
/// does not override the server-level resource budget.
pub const DEFAULT_MCP_MEMORY_BYTES: u64 = 512 * 1024 * 1024;

/// Default cgroup process ceiling for a persistent MCP server.
pub const DEFAULT_MCP_PROCESS_COUNT: u32 = 16;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct McpServerConfig {
    pub server_url: Option<String>,
    /// Public Client ID Metadata Document URL for remote MCP OAuth. When set,
    /// the host may use this client identity; otherwise it may fall back to
    /// Dynamic Client Registration. This URL is configuration, not a secret.
    pub oauth_client_metadata_url: Option<String>,
    /// Use the host's per-user OAuth credential provider for this server.
    /// Hosts must not enable this in shared-daemon mode when credentials are
    /// scoped to an individual user.
    pub oauth_enabled: bool,
    pub command: Option<Vec<String>>,
    pub cwd: Option<String>,
    pub environment: HashMap<String, String>,
    pub headers: HashMap<String, String>,
    /// Shared cgroup memory ceiling for this persistent MCP server. Calls to
    /// its individual tools still receive separate egress and time fences.
    pub memory_bytes: Option<u64>,
    /// Shared cgroup process ceiling for this persistent MCP server.
    pub process_count: Option<u32>,
    /// Allow a persistent sandboxed MCP server to write through workspace
    /// hard links, which can modify an inode also reachable outside the
    /// workspace. Disabled unless the user explicitly accepts that risk.
    pub allow_hardlink_writes: bool,
    /// Per-tool outbound destinations available to an interactive permission
    /// prompt and the daemon egress broker. Tools omitted here have no network
    /// access through the sandbox broker.
    pub tool_egress: HashMap<String, Vec<crate::tool::NetworkDestination>>,
    pub disabled: bool,
    /// MCP servers are opt-in. The daemon starts an entry only when this is
    /// explicitly `true` and `disabled` is false.
    pub enabled: Option<bool>,
    pub timeout_ms: Option<u64>,
    pub r#type: Option<String>,
}

impl McpServerConfig {
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled == Some(true) && !self.disabled
    }
}

// Sandbox

/// Model-facing defaults for container sandbox requests.
///
/// The host selects and verifies the runtime. These values describe the
/// request; they do not select a platform backend or authorize the requested
/// capabilities.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SandboxConfig {
    /// Allow the container network. Off by default and gated on its own
    /// permission; a setting here is a default, not a grant.
    pub network: bool,
    /// Mount the workspace writable rather than read-only. Same caveat.
    pub read_write: bool,
    /// Image the code runs in. Pinned by tag so a run is reproducible.
    pub image: String,
    /// Interpreter passed to the image by default.
    pub language: String,
    /// Default wall-clock limit for a container, when the model does not pass
    /// `timeout`.
    pub timeout_ms: u64,
    /// Memory ceiling in megabytes. The default is the user's own code's, so it
    /// is a setting rather than a constant.
    pub memory_mb: u64,
    /// CPU cores. Fractional values are allowed; a container may be throttled.
    pub cpus: f64,
    /// Maximum process and thread ids.
    pub pids: u64,
}

impl SandboxConfig {
    /// Clamped, and rounded up to whole megabytes and processes.
    ///
    /// These are a containment boundary, so the floor matters: a memory limit
    /// that rounds to zero is not a limit, and a pid limit of one makes a
    /// container that cannot run anything at all.
    #[must_use]
    pub fn limits(&self) -> SandboxLimits {
        SandboxLimits {
            network: self.network,
            read_write: self.read_write,
            memory_mb: self.memory_mb.clamp(64, 65_536),
            cpus: if self.cpus.is_finite() { self.cpus.clamp(0.1, 64.0) } else { 1.0 },
            pids: self.pids.clamp(8, 65_536),
        }
    }
}

impl Default for SandboxConfig {
    fn default() -> Self {
        SandboxConfig {
            network: false,
            read_write: false,
            image: "alpine:3.20".to_string(),
            language: "sh".to_string(),
            timeout_ms: 60_000,
            memory_mb: 512,
            cpus: 1.0,
            pids: 128,
        }
    }
}

// Limits

/// Turn, context and output budgets.
///
/// Every value here was a hardcoded constant with a defensible default and no
/// way to change it, which fails at the edge: a long refactor that stops at
/// `max_steps`, a reasoning model capped at 32k output tokens, a large-context
/// model that compacts far too late.
///
/// Each default is the value that was hardcoded, so a config that says nothing
/// behaves as before. Values that would break something are clamped:
/// `max_steps: 0` would abort every turn, and `compaction_threshold: 0` would
/// compact on every step.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct LimitsConfig {
    /// Model calls in one turn before it is aborted. An agent may override it.
    pub max_steps: u32,
    /// Fraction of the context limit at which the transcript is summarized.
    pub compaction_threshold: f64,
    /// Tokens reserved for the model's reply when deciding to compact.
    pub compaction_output_allowance: u64,
    /// Output ceiling when the catalog does not state one.
    pub default_max_output_tokens: u32,
    /// Ceiling on the catalog's output limit.
    pub max_output_tokens: u32,
    /// How many messages a step reads from the store.
    pub history_page_size: usize,
    /// How many cache breakpoints a request may carry.
    ///
    /// Anthropic allows four and silently ignores a prefix below a
    /// model-dependent minimum, so a marker that is placed but never hit costs
    /// an allowance that another marker would have used. Four is the ceiling
    /// because the system prefix takes one of them.
    ///
    /// `0` turns caching off entirely. That is an escape hatch for a provider
    /// that rejects `cache_control`, not a recommendation: on Anthropic it means
    /// paying full input price on every request, and on OpenAI it changes
    /// nothing, because that provider caches a long prompt whether or not it is
    /// told to.
    pub cache_breakpoints: u32,
}

impl Default for LimitsConfig {
    fn default() -> Self {
        LimitsConfig {
            max_steps: crate::session::DEFAULT_MAX_STEPS,
            compaction_threshold: crate::session::compact::COMPACTION_THRESHOLD,
            compaction_output_allowance: crate::session::compact::COMPACTION_OUTPUT_ALLOWANCE,
            default_max_output_tokens: 16_384,
            max_output_tokens: 32_000,
            history_page_size: 400,
            cache_breakpoints: 4,
        }
    }
}

impl LimitsConfig {
    /// Clamped, with a floor.
    ///
    /// A zero here is not "no limit", it is "abort every turn" or "compact on
    /// every step", the opposite of what someone setting it to zero wants, and
    /// a failure mode that looks like the tool is broken.
    #[must_use]
    pub fn resolved(&self) -> Limits {
        Limits {
            max_steps: self.max_steps.clamp(1, 100_000),
            compaction_threshold: self.compaction_threshold.clamp(0.1, 0.99),
            compaction_output_allowance: self.compaction_output_allowance,
            default_max_output_tokens: self.default_max_output_tokens.clamp(1, 1_000_000),
            max_output_tokens: self.max_output_tokens.clamp(1, 4_000_000),
            history_page_size: self.history_page_size.clamp(10, 100_000),
            // Clamped to the provider's own ceiling. A larger number is not a
            // bigger cache, it is a request the provider rejects.
            cache_breakpoints: self.cache_breakpoints.min(4),
        }
    }
}

/// [`LimitsConfig`] after clamping, in the types the call sites want.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    pub max_steps: u32,
    pub compaction_threshold: f64,
    pub compaction_output_allowance: u64,
    pub default_max_output_tokens: u32,
    pub max_output_tokens: u32,
    pub history_page_size: usize,
    pub cache_breakpoints: u32,
}

// Tool timeouts

/// Default wall-clock waits for the built-in tools.
///
/// Only used when the model does not pass a `timeout` itself, so these change
/// the default rather than the ceiling, a model asking for longer still can,
/// within the clamp the tool already enforced.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ToolsConfig {
    pub webfetch_timeout_ms: u64,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        ToolsConfig { webfetch_timeout_ms: 30_000 }
    }
}

impl ToolsConfig {
    /// Clamped to the range each tool already accepted, so a configured default
    /// can never sit outside what a model-supplied value could.
    #[must_use]
    pub fn webfetch_timeout_ms(&self) -> u64 {
        self.webfetch_timeout_ms.clamp(1_000, 120_000)
    }
}

// Retry

/// How hard to try when a provider call fails.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RetryConfig {
    /// Total attempts, including the first. One means no retry at all.
    pub max_attempts: u32,
    /// First backoff, doubled per attempt up to `max_backoff_ms`.
    pub base_backoff_ms: u64,
    /// Ceiling on the backoff, and on a server's `Retry-After`.
    pub max_backoff_ms: u64,
}

impl Default for RetryConfig {
    fn default() -> Self {
        RetryConfig {
            max_attempts: crate::retry::MAX_ATTEMPTS,
            base_backoff_ms: crate::retry::BASE_BACKOFF.as_millis() as u64,
            max_backoff_ms: crate::retry::MAX_BACKOFF.as_millis() as u64,
        }
    }
}

impl RetryConfig {
    /// Clamped: one attempt is a valid choice, zero is not.
    #[must_use]
    pub fn resolved(self) -> RetryConfig {
        RetryConfig {
            max_attempts: self.max_attempts.clamp(1, 100),
            base_backoff_ms: self.base_backoff_ms.clamp(0, 3_600_000),
            max_backoff_ms: self.max_backoff_ms.clamp(1, 3_600_000),
        }
    }
}

// Config

/// Which search provider to use.
///
/// Absent means "the only one configured". `false` turns search off, which
/// removes the tool from the model's list rather than leaving it there to
/// refuse every call, a tool that can only fail is a tool that costs a turn to
/// discover.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WebSearchSelection {
    Provider(String),
    Off,
}

impl Serialize for WebSearchSelection {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            WebSearchSelection::Provider(id) => serializer.serialize_str(id),
            WebSearchSelection::Off => serializer.serialize_bool(false),
        }
    }
}

impl<'de> Deserialize<'de> for WebSearchSelection {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SelectionVisitor;

        impl serde::de::Visitor<'_> for SelectionVisitor {
            type Value = WebSearchSelection;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a search provider id or false")
            }

            fn visit_str<E: serde::de::Error>(self, id: &str) -> Result<Self::Value, E> {
                Ok(WebSearchSelection::Provider(id.to_owned()))
            }

            fn visit_string<E: serde::de::Error>(self, id: String) -> Result<Self::Value, E> {
                Ok(WebSearchSelection::Provider(id))
            }

            fn visit_bool<E: serde::de::Error>(self, enabled: bool) -> Result<Self::Value, E> {
                if enabled {
                    Err(E::custom(
                        "`websearch.provider: true` means nothing. Leave it out for the default, or set `false` to turn web search off.",
                    ))
                } else {
                    Ok(WebSearchSelection::Off)
                }
            }
        }

        deserializer.deserialize_any(SelectionVisitor)
    }
}

/// Where web search comes from.
///
/// One provider ships. The shape is a map because the second one will not be
/// shaped like the first, and a `url: Option<String>` here would have to become
/// a breaking change.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WebSearchConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<WebSearchSelection>,
    pub providers: HashMap<String, SearchProviderConfig>,
    /// Allow a provider that leaves the machine without asking first.
    ///
    /// Only meaningful for hosted providers. A self-hosted SearXNG answers on
    /// the user's own network and is never asked about; a hosted one is somebody
    /// else's server on the user's credit card, so the first query is put to the
    /// user as a question. Set this for somebody who has decided, or for a front
    /// end that cannot ask at all.
    pub consent: bool,
}

/// Top-level configuration keys, and nested keys one level down.
///
/// A key that is listed but not read is the worst kind of setting: it parses,
/// validates, serialises, and does nothing, which is how `autoupdate` and
/// `share` survived here until an audit found them. So the lists are also checked
/// against the struct from the other direction in `tests/versioning.rs`.
pub const STABLE_KEYS: &[&str] = &[
    "$schema",
    "model",
    "small_model",
    "default_agent",
    "default_subagent",
    "username",
    "instructions",
    "disabled_providers",
    "shell",
    "formatter",
    "websearch",
    "sandbox",
    "provider",
    "agent",
    "permissions",
    "limits",
    "retry",
    "tools",
    "mcp",
    "extensions",
    "experimental",
];

/// Nested one level, because the sub-structs are where the real settings live and
/// where a typo is most likely.
pub const STABLE_NESTED_KEYS: &[(&str, &[&str])] = &[
    ("shell", &["path", "args", "timeout_ms"]),
    ("websearch", &["provider", "providers", "consent"]),
    (
        "sandbox",
        &["network", "read_write", "image", "language", "timeout_ms", "memory_mb", "cpus", "pids"],
    ),
    ("tools", &["webfetch_timeout_ms"]),
    (
        "limits",
        &[
            "max_steps",
            "compaction_threshold",
            "compaction_output_allowance",
            "default_max_output_tokens",
            "max_output_tokens",
            "history_page_size",
            "cache_breakpoints",
        ],
    ),
    ("retry", &["max_attempts", "base_backoff_ms", "max_backoff_ms"]),
];

/// Keys that were real and are gone.
///
/// Separate from "not a key" because they need different words: "unknown key"
/// would send a user looking for a typo instead of at a version note. Frozen,
/// a key that lands here has been live in someone's config, and removing it
/// silently is the one failure mode a stability promise has to rule out.
pub const REMOVED_KEYS: &[&str] = &["autoupdate", "share", "theme", "tui"];

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    #[serde(rename = "$schema")]
    pub schema: Option<String>,
    pub model: Option<String>,
    pub small_model: Option<String>,
    pub default_agent: Option<String>,
    /// Host-selected subagent for `task` calls that omit a subagent name.
    pub default_subagent: Option<String>,
    pub username: Option<String>,
    pub instructions: Vec<String>,
    pub disabled_providers: Vec<String>,
    pub shell: ShellConfig,
    /// Run the project's own formatter after `write` and `edit`.
    ///
    /// `false` (the default) formats nothing. `true` runs every built-in that
    /// claims the file *and* whose marker the project has, and a map configures
    /// them by name.
    pub formatter: FormatterConfig,
    pub websearch: WebSearchConfig,
    pub sandbox: SandboxConfig,
    /// Turn, context and output budgets.
    pub limits: LimitsConfig,
    /// How hard to try when a provider call fails.
    pub retry: RetryConfig,
    /// Default waits for the built-in tools, used when the model passes none.
    pub tools: ToolsConfig,
    pub provider: HashMap<String, ProviderConfig>,
    pub agent: HashMap<String, AgentConfig>,
    pub permissions: PermissionSpec,
    pub mcp: HashMap<String, McpServerConfig>,
    /// Host-owned configuration tables keyed by host ID.
    ///
    /// Neurust preserves these bounded TOML values but does not interpret them.
    /// Each host is responsible for validating its own namespace.
    pub extensions: HashMap<String, TomlValue>,
    pub experimental: HashMap<String, TomlValue>,

    #[serde(skip)]
    pub document: TomlValue,
    #[serde(skip)]
    pub sources: Vec<PathBuf>,
    /// Directories searched for markdown agents, commands and skills.
    #[serde(skip)]
    pub dirs: Vec<PathBuf>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            schema: None,
            model: None,
            small_model: None,
            default_agent: None,
            default_subagent: None,
            username: None,
            instructions: Vec::new(),
            disabled_providers: Vec::new(),
            shell: ShellConfig::default(),
            formatter: FormatterConfig::Disabled,
            websearch: WebSearchConfig::default(),
            sandbox: SandboxConfig::default(),
            provider: HashMap::new(),
            agent: HashMap::new(),
            permissions: PermissionSpec::default(),
            limits: LimitsConfig::default(),
            retry: RetryConfig::default(),
            tools: ToolsConfig::default(),
            mcp: HashMap::new(),
            extensions: HashMap::new(),
            experimental: HashMap::new(),
            document: TomlValue::Table(Table::new()),
            sources: Vec::new(),
            dirs: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShellConfig {
    pub path: Option<String>,
    pub args: Vec<String>,
    /// Default wall-clock wait for a foreground command, when the model does
    /// not pass `timeout`.
    ///
    /// 120s is short for a cold `cargo build --release` or a full test suite on a
    /// loaded machine, and the model had to remember to pass `timeout` every
    /// time. It can still pass one; this only changes what happens when it does
    /// not.
    pub timeout_ms: u64,
}

impl Default for ShellConfig {
    fn default() -> Self {
        ShellConfig {
            path: None,
            args: Vec::new(),
            // Named rather than derived: `Default` gives zero, which clamps to
            // the one-second floor.
            timeout_ms: crate::shell::DEFAULT_TIMEOUT_MS,
        }
    }
}

impl ShellConfig {
    /// Clamped to a second and an hour: zero would kill every command
    /// immediately, and an unbounded wait is not a wait.
    #[must_use]
    pub fn resolved_timeout_ms(&self) -> u64 {
        self.timeout_ms.clamp(1_000, 3_600_000)
    }
}

impl Config {
    /// Loads and merges every configuration document that applies to `cwd`.
    ///
    /// The host says which files to look for and where the global ones live;
    /// the engine does not know any product's file names.
    ///
    /// The global directory is read first and the project's own directories on
    /// top of it, so a project can override anything the user set globally.
    ///
    /// # Examples
    ///
    /// ```
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use neurust_core::config::Config;
    /// use neurust_core::identity::Identity;
    ///
    /// // A host whose configuration lives in a directory of its own, so the
    /// // example does not read the reader's.
    /// let dir = std::env::temp_dir().join(format!("neurust-doc-{}", std::process::id()));
    /// let identity = Identity::under("host", "0.0.0", &dir, &dir);
    ///
    /// std::fs::create_dir_all(&identity.paths().config_dir)?;
    /// std::fs::write(
    ///     identity.paths().config_dir.join("host.toml"),
    ///     "model = 'anthropic/claude-sonnet-4-6'",
    /// )?;
    ///
    /// let config = Config::load(&identity, std::path::Path::new("/w"))?;
    /// assert_eq!(config.model.as_deref(), Some("anthropic/claude-sonnet-4-6"));
    ///
    /// std::fs::remove_dir_all(&dir)?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if a document is not valid TOML or could not be read.
    pub fn load(identity: &crate::identity::Identity, cwd: &Path) -> Result<Self, String> {
        Self::load_with_global(identity, cwd)
    }

    /// Loads the configuration, from the host's global directory first and the
    /// project's own on top of it.
    ///
    /// # Errors
    ///
    /// Returns an error if a document is not valid TOML or could not be read.
    pub fn load_with_global(
        identity: &crate::identity::Identity,
        cwd: &Path,
    ) -> Result<Self, String> {
        Self::load_with_system_dir_optional(identity, cwd, None)
    }

    /// Loads system configuration first, followed by the user's configuration
    /// and project configuration. The system directory is selected by the
    /// host; it is not inferred from the process environment.
    ///
    /// # Errors
    ///
    /// Returns an error if any selected configuration document is invalid or
    /// cannot be read.
    pub fn load_with_system_dir(
        identity: &crate::identity::Identity,
        cwd: &Path,
        system_dir: &Path,
    ) -> Result<Self, String> {
        Self::load_with_system_dir_optional(identity, cwd, Some(system_dir))
    }

    fn load_with_system_dir_optional(
        identity: &crate::identity::Identity,
        cwd: &Path,
        system_dir: Option<&Path>,
    ) -> Result<Self, String> {
        let global_dir = identity.paths().config_dir.as_path();
        let mut document = Table::new();
        let mut sources = Vec::new();
        let mut dirs = Vec::new();

        if let Some(system_dir) = system_dir.filter(|dir| *dir != global_dir) {
            dirs.push(system_dir.to_path_buf());
            for file in global_candidates(system_dir, identity) {
                if let Some(value) = read_document(&file)? {
                    merge_into(&mut document, value);
                    sources.push(file);
                    break;
                }
            }
        }

        dirs.push(global_dir.to_path_buf());

        for file in global_candidates(global_dir, identity) {
            if let Some(value) = read_document(&file)? {
                merge_into(&mut document, value);
                sources.push(file);
                break;
            }
        }

        let project_dirs = project_dirs(cwd);
        for dir in &project_dirs {
            for candidate in project_candidates(dir, identity) {
                if let Some(value) = read_document(&candidate)? {
                    merge_into(&mut document, value);
                    sources.push(candidate);
                    break;
                }
            }
            // Where the project keeps its configuration, if it keeps it in a
            // directory of its own rather than in the project root.
            let nested = config_dirs(dir, identity).into_iter().find(|path| path.is_dir());
            dirs.push(nested.unwrap_or_else(|| dir.clone()));
        }

        let document = TomlValue::Table(document);
        let diagnostics = Config { document: document.clone(), ..Config::default() };
        let problems = diagnostics.unrecognised_keys();
        if !problems.is_empty() {
            return Err(format!("invalid configuration:\n{}", problems.join("\n")));
        }
        let mut config: Config =
            document.clone().try_into().map_err(|error: toml::de::Error| {
                format!("invalid configuration: {}", safe_config_schema_error(error))
            })?;
        config.document = document;
        config.sources = sources;
        // The directories agents and instruction files are searched in. This
        // was built and then dropped, so `config.dirs` was always empty, which
        // meant an agent written as a markdown file was never found, and a
        // relative `instructions` entry resolved against the current directory
        // rather than the project.
        config.dirs = dirs;

        if config.default_agent.as_deref() == Some("") {
            config.default_agent = None;
        }
        if config.default_subagent.as_deref() == Some("") {
            config.default_subagent = None;
        }

        Ok(config)
    }

    /// Keys the document sets that nothing reads.
    ///
    /// A key that never existed is almost always a typo; a key that was removed
    /// was once real and now silently does nothing for a user who still has it.
    ///
    /// Nested one level, because the sub-structs are where the real settings
    /// live. The key lists are [`STABLE_KEYS`] and [`STABLE_NESTED_KEYS`], which
    /// from 1.0.0 are a promise: `tests/versioning.rs` freezes the set and fails
    /// if one disappears.
    #[must_use]
    pub fn unrecognised_keys(&self) -> Vec<String> {
        let Some(document) = self.document.as_table() else { return Vec::new() };
        let mut problems = Vec::new();

        for key in document.keys() {
            if REMOVED_KEYS.contains(&key.as_str()) {
                let migration = if matches!(key.as_str(), "theme" | "tui") {
                    " Host-specific settings now belong under `[extensions.<host>]`."
                } else {
                    " Delete it."
                };
                problems
                    .push(format!("config: `{key}` has been removed and does nothing.{migration}"));
            } else if !STABLE_KEYS.contains(&key.as_str()) {
                problems.push(format!(
                    "config: `{key}` is not a setting anything reads. It looks like a typo."
                ));
            }
        }

        for (section, known) in STABLE_NESTED_KEYS {
            let Some(TomlValue::Table(fields)) = document.get(*section) else { continue };
            for key in fields.keys() {
                if !known.contains(&key.as_str()) {
                    problems.push(format!(
                        "config: `{section}.{key}` is not a setting anything reads. \
                         It looks like a typo."
                    ));
                }
            }
        }

        if let Some(TomlValue::Table(extensions)) = document.get("extensions") {
            for (host, value) in extensions {
                if host.trim().is_empty() || !value.is_table() {
                    problems
                        .push(format!("config: `extensions.{host}` must be a named host table."));
                }
            }
        }

        problems.sort();
        problems
    }

    /// Rule list for a session: global rules plus per-agent rules.
    #[must_use]
    pub fn permission_rules(&self, agent: Option<&crate::agent::Agent>) -> Vec<PermissionRule> {
        let mut rules = self.permissions.rules().to_vec();
        if let Some(agent) = agent
            && let Some(spec) = &agent.permissions
        {
            rules.extend(spec.rules().iter().cloned());
        }
        rules
    }

    #[must_use]
    pub fn is_provider_disabled(&self, id: &str) -> bool {
        self.disabled_providers.iter().any(|entry| entry == id)
    }

    #[must_use]
    pub fn provider(&self, id: &str) -> Option<&ProviderConfig> {
        self.provider.get(id).filter(|config| !config.disabled)
    }

    /// Host-owned settings preserved under `[extensions.<host>]`.
    #[must_use]
    pub fn extension(&self, host: &str) -> Option<&TomlValue> {
        self.extensions.get(host)
    }
}

/// The configuration files to look for in the global directory.
///
/// The names are the host's. An engine that looked for one product's files
/// would not be branding-agnostic.
fn global_candidates(global_dir: &Path, identity: &crate::identity::Identity) -> Vec<PathBuf> {
    identity.config_files().iter().map(|name| global_dir.join(name)).collect()
}

/// The directories inside a project that hold its configuration.
///
/// The host's own dot-directory first, then any compatibility directories it
/// named.
fn config_dirs(dir: &Path, identity: &crate::identity::Identity) -> Vec<PathBuf> {
    let mut dirs = vec![dir.join(identity.project_dir())];
    dirs.extend(identity.config_dirs().iter().map(|name| dir.join(name)));
    dirs
}

/// The configuration files to look for in a project directory.
///
/// Inside a configuration directory first, then in the project root itself.
fn project_candidates(dir: &Path, identity: &crate::identity::Identity) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    for nested in config_dirs(dir, identity) {
        for name in identity.config_files() {
            candidates.push(nested.join(name));
        }
    }
    for name in identity.config_files() {
        candidates.push(dir.join(name));
    }
    candidates
}

pub fn project_dirs(cwd: &Path) -> Vec<PathBuf> {
    let mut ancestors = Vec::new();
    let mut current = Some(cwd.to_path_buf());
    while let Some(dir) = current {
        ancestors.push(dir.clone());
        current = dir.parent().map(Path::to_path_buf);
    }
    ancestors.reverse();

    // Project scope stops at the repository root when there is one.
    let root = ancestors
        .iter()
        .rev()
        .find(|dir| dir.join(".git").exists())
        .cloned()
        .unwrap_or_else(|| cwd.to_path_buf());
    let start = ancestors.iter().position(|dir| dir == &root).unwrap_or(ancestors.len() - 1);
    ancestors[start.min(ancestors.len() - 1)..].to_vec()
}

fn read_document(path: &Path) -> Result<Option<TomlValue>, String> {
    if !path.is_file() {
        return Ok(None);
    }
    use std::io::Read;
    let file = std::fs::File::open(path)
        .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_CONFIG_DOCUMENT_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("failed to read {}: {err}", path.display()))?;
    if bytes.len() as u64 > MAX_CONFIG_DOCUMENT_BYTES {
        return Err(format!(
            "{}: configuration exceeds the {MAX_CONFIG_DOCUMENT_BYTES} byte limit",
            path.display()
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|err| format!("{}: configuration is not UTF-8: {err}", path.display()))?;
    let value = parse_document(&text).map_err(|error| format!("{}: {error}", path.display()))?;
    validate_config_document(&value, path)?;
    Ok(Some(value))
}

fn validate_config_document(document: &TomlValue, path: &Path) -> Result<(), String> {
    let diagnostics = Config { document: document.clone(), ..Config::default() };
    let problems = diagnostics.unrecognised_keys();
    if !problems.is_empty() {
        return Err(format!("{}: invalid configuration:\n{}", path.display(), problems.join("\n")));
    }
    let _: Config = document.clone().try_into().map_err(|error: toml::de::Error| {
        format!("{}: invalid configuration: {}", path.display(), safe_config_schema_error(error))
    })?;
    Ok(())
}

fn safe_config_schema_error(error: toml::de::Error) -> String {
    let message = error.message();
    for (prefix, label) in [
        ("unknown field `", "unknown field"),
        ("missing field `", "missing field"),
        ("duplicate field `", "duplicate field"),
    ] {
        if let Some(field) = message
            .strip_prefix(prefix)
            .and_then(|rest| rest.split_once('`').map(|(field, _)| field))
        {
            return format!("{label} `{field}`");
        }
    }
    "values do not match the expected schema".into()
}

/// Parse configuration without including potentially secret source text in diagnostics.
pub fn parse_document(text: &str) -> Result<TomlValue, String> {
    if text.len() as u64 > MAX_CONFIG_DOCUMENT_BYTES {
        return Err(format!("configuration exceeds the {MAX_CONFIG_DOCUMENT_BYTES} byte limit"));
    }
    let value = toml::from_str::<TomlValue>(text).map_err(|error| {
        match error.span().and_then(|span| text.get(..span.start)) {
            Some(prefix) => {
                let line = prefix.bytes().filter(|byte| *byte == b'\n').count() + 1;
                let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
                format!("invalid TOML at line {line}, column {column}")
            }
            None => "invalid TOML configuration".into(),
        }
    })?;
    let TomlValue::Table(_) = value else {
        return Err("configuration must be a TOML table".into());
    };
    Ok(value)
}

/// Merge two TOML configuration layers, replacing arrays and scalar values.
pub fn merge_into(base: &mut Table, overlay: TomlValue) {
    let TomlValue::Table(overlay) = overlay else { return };
    for (key, value) in overlay {
        match (base.get_mut(&key), value) {
            (Some(TomlValue::Table(target)), TomlValue::Table(source)) => {
                merge_into(target, TomlValue::Table(source))
            }
            (Some(TomlValue::Array(target)), TomlValue::Array(source)) => *target = source,
            (Some(slot), value) => *slot = value,
            (None, value) => {
                base.insert(key, value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_overrides_replace_present_fields_and_preserve_defaults() {
        let defaults = AgentConfig {
            description: Some("default description".into()),
            mode: Some(AgentMode::Primary),
            system: Some("default system prompt".into()),
            tools: HashMap::from([("read".into(), true), ("write".into(), false)]),
            ..AgentConfig::default()
        };
        let overrides = AgentConfig {
            description: Some("host description".into()),
            disabled: true,
            tools: HashMap::from([("write".into(), true)]),
            ..AgentConfig::default()
        };

        let merged = defaults.with_overrides(overrides);

        assert_eq!(merged.description.as_deref(), Some("host description"));
        assert_eq!(merged.mode, Some(AgentMode::Primary));
        assert_eq!(merged.system.as_deref(), Some("default system prompt"));
        assert!(merged.disabled);
        assert_eq!(merged.tools.get("read"), Some(&true));
        assert_eq!(merged.tools.get("write"), Some(&true));
    }

    #[test]
    fn mcp_egress_is_keyed_by_remote_tool_name() {
        let config: McpServerConfig = toml::from_str(
            r#"
memory_bytes = 268435456
process_count = 8
oauth_client_metadata_url = "https://client.example.test/.well-known/oauth-client"
oauth_enabled = true

[tool_egress]
search = [{ host = "api.example.test", port = 443 }]
"#,
        )
        .expect("MCP tool egress config");

        assert_eq!(
            config.tool_egress.get("search"),
            Some(&vec![crate::tool::NetworkDestination {
                host: "api.example.test".to_owned(),
                port: 443,
            }])
        );
        assert_eq!(config.memory_bytes, Some(268_435_456));
        assert_eq!(config.process_count, Some(8));
        assert_eq!(
            config.oauth_client_metadata_url.as_deref(),
            Some("https://client.example.test/.well-known/oauth-client")
        );
        assert!(config.oauth_enabled);
        assert!(!McpServerConfig::default().oauth_enabled);
        assert_eq!(McpServerConfig::default().memory_bytes, None);
        assert_eq!(McpServerConfig::default().process_count, None);
    }

    #[test]
    fn mcp_servers_require_explicit_enablement() {
        let omitted = McpServerConfig::default();
        assert!(!omitted.is_enabled());

        let enabled: McpServerConfig = toml::from_str("enabled = true").expect("enabled config");
        assert!(enabled.is_enabled());

        let disabled: McpServerConfig =
            toml::from_str("enabled = true\ndisabled = true").expect("disabled config");
        assert!(!disabled.is_enabled());

        let explicitly_disabled: McpServerConfig =
            toml::from_str("enabled = false").expect("disabled config");
        assert!(!explicitly_disabled.is_enabled());
    }

    /// A config that says nothing must resolve to exactly what the hardcoded
    /// constants said, or every existing user gets different behaviour from an
    /// upgrade that claims only to add settings.
    #[test]
    fn the_defaults_are_the_previous_constants() {
        let limits = LimitsConfig::default().resolved();
        assert_eq!(limits.max_steps, crate::session::DEFAULT_MAX_STEPS);
        assert_eq!(limits.compaction_threshold, crate::session::compact::COMPACTION_THRESHOLD);
        assert_eq!(
            limits.compaction_output_allowance,
            crate::session::compact::COMPACTION_OUTPUT_ALLOWANCE
        );
        assert_eq!(limits.default_max_output_tokens, 16_384);
        assert_eq!(limits.max_output_tokens, 32_000);
        assert_eq!(limits.history_page_size, 400);

        let retry = RetryConfig::default().resolved();
        assert_eq!(retry.max_attempts, crate::retry::MAX_ATTEMPTS);
        assert_eq!(retry.base_backoff_ms, crate::retry::BASE_BACKOFF.as_millis() as u64);
        assert_eq!(retry.max_backoff_ms, crate::retry::MAX_BACKOFF.as_millis() as u64);
    }

    /// Zero is not "no limit", it is the opposite: abort every turn before it
    /// starts, or compact on every step. Clamped rather than trusted.
    #[test]
    fn absurd_limits_are_clamped() {
        let zero = LimitsConfig {
            max_steps: 0,
            compaction_threshold: 0.0,
            default_max_output_tokens: 0,
            max_output_tokens: 0,
            history_page_size: 0,
            ..Default::default()
        };
        let resolved = zero.resolved();
        assert_eq!(resolved.max_steps, 1, "zero steps aborts every turn");
        assert!(
            (resolved.compaction_threshold - 0.1).abs() < 1e-9,
            "zero threshold would compact on every step"
        );
        assert_eq!(resolved.default_max_output_tokens, 1);
        assert_eq!(resolved.max_output_tokens, 1);
        assert_eq!(resolved.history_page_size, 10, "a tiny page would starve the transcript");

        let huge = LimitsConfig {
            max_steps: u32::MAX,
            compaction_threshold: 5.0,
            max_output_tokens: u32::MAX,
            history_page_size: usize::MAX,
            ..Default::default()
        };
        let resolved = huge.resolved();
        assert_eq!(resolved.max_steps, 100_000);
        assert!(
            (resolved.compaction_threshold - 0.99).abs() < 1e-9,
            "a threshold above 1 would never compact"
        );
        assert_eq!(resolved.history_page_size, 100_000);
    }

    /// A derived `Default` gives `timeout_ms: 0`, which clamps to the one-second
    /// floor rather than the intended default.
    #[test]
    fn the_default_shell_timeout_is_the_previous_constant() {
        let config = ShellConfig::default();
        assert_eq!(config.timeout_ms, crate::shell::DEFAULT_TIMEOUT_MS);
        assert!(
            config.resolved_timeout_ms() > 10_000,
            "a default shell timeout of {}ms would fail any cold start",
            config.resolved_timeout_ms()
        );
    }

    #[test]
    fn retry_attempts_of_one_means_no_retry() {
        assert_eq!(
            RetryConfig { max_attempts: 1, ..Default::default() }.resolved().max_attempts,
            1
        );
        assert_eq!(
            RetryConfig { max_attempts: 0, ..Default::default() }.resolved().max_attempts,
            1
        );
    }

    #[test]
    fn the_two_new_sections_parse() {
        let config: Config = toml::from_str(
            "[limits]\nmax_steps = 300\ncompaction_threshold = 0.7\n[retry]\nmax_attempts = 5",
        )
        .expect("valid");
        assert_eq!(config.limits.resolved().max_steps, 300);
        assert!((config.limits.resolved().compaction_threshold - 0.7).abs() < 1e-9);
        assert_eq!(config.retry.resolved().max_attempts, 5);
    }

    #[test]
    fn websearch_selection_deserializes_from_toml_without_json_intermediary() {
        let selected: Config =
            toml::from_str("[websearch]\nprovider = 'private-search'").expect("provider ID");
        assert_eq!(
            selected.websearch.provider,
            Some(WebSearchSelection::Provider("private-search".into()))
        );

        let disabled: Config = toml::from_str("[websearch]\nprovider = false").expect("false");
        assert_eq!(disabled.websearch.provider, Some(WebSearchSelection::Off));

        for invalid in ["true", "7", "[]"] {
            toml::from_str::<Config>(&format!("[websearch]\nprovider = {invalid}"))
                .expect_err("only a provider ID or false is accepted");
        }
    }

    #[test]
    fn model_cost_override_accepts_toml_values_from_the_json_ipc_snapshot() {
        let config: Config = serde_json::from_value(serde_json::json!({
            "provider": {
                "local": {
                    "models": {
                        "model": {"cost": {"input": 1.25, "output": 2.5}}
                    }
                }
            }
        }))
        .expect("dynamic model costs survive the JSON IPC projection");

        let cost = config.provider["local"].models["model"].cost.as_ref().unwrap();
        assert_eq!(cost["input"].as_float(), Some(1.25));
        assert_eq!(cost["output"].as_float(), Some(2.5));
    }

    fn with_document(toml: &str) -> Config {
        Config {
            document: toml::from_str::<TomlValue>(toml).expect("valid document"),
            ..Config::default()
        }
    }

    /// A key nothing reads is the failure mode this file has produced repeatedly.
    ///
    /// A typo inside a core section must be reported rather than silently
    /// turning a setting into a no-op.
    #[test]
    fn a_typo_is_reported_rather_than_ignored() {
        let config = with_document("model = 'a/b'\n[shell]\ntimeout_mss = 100");
        let problems = config.unrecognised_keys();
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].contains("shell.timeout_mss"), "{problems:?}");
    }

    /// A removed key gets different words from a typo.
    ///
    /// "Unknown setting" would send the user hunting for a misspelling when the
    /// real answer is that they have a setting from an older version.
    #[test]
    fn a_removed_key_says_it_was_removed() {
        let config =
            with_document("autoupdate = true\nshare = true\ntheme = 'dark'\ntui.mouse = true");
        let problems = config.unrecognised_keys();
        assert_eq!(problems.len(), 4, "{problems:?}");
        assert!(
            problems.iter().any(|p| p.contains("`autoupdate`") && p.contains("removed")),
            "{problems:?}"
        );
        assert!(
            problems.iter().any(|p| p.contains("`share`") && p.contains("removed")),
            "{problems:?}"
        );
        assert!(
            problems.iter().any(|p| p.contains("`theme`") && p.contains("extensions.<host>")),
            "{problems:?}"
        );
        assert!(
            problems.iter().any(|p| p.contains("`tui`") && p.contains("extensions.<host>")),
            "{problems:?}"
        );
    }

    /// Everything this build actually reads must not be reported.
    ///
    /// A check like this is only useful if it stays quiet; a noisy warning is
    /// one users learn to ignore, which is the same as no warning.
    #[test]
    fn every_supported_key_is_silent() {
        let config = with_document(
            r#"
                "$schema" = "x"
                model = "a/b"
                small_model = "a/c"
                default_agent = "build"
                default_subagent = "general"
                username = "sam"
                instructions = ["docs/STYLE.md"]
                disabled_providers = ["x"]
                formatter = true

                [shell]
                path = "bash"
                args = ["-c"]

                [websearch]
                consent = true

                [sandbox]
                image = "alpine"
                language = "sh"

                [limits]
                cache_breakpoints = 0

                [provider.a]
                [agent.build]
                [extensions.example_host.ui]
                theme = "light"
                theme_mode = "auto"
                mouse = true
                sidebar = "auto"
                diff_view = "auto"
                show_thinking = true
                thinking_expanded = false
                animations = true
                sessions = 5

                [experimental]
            "#,
        );
        assert_eq!(config.unrecognised_keys(), Vec::<String>::new());
    }

    #[test]
    fn a_default_config_is_silent() {
        assert_eq!(Config::default().unrecognised_keys(), Vec::<String>::new());
    }

    /// A section that is not a table is serde's error to report, not ours.
    /// `shell = "bash"` fails to deserialize with a message naming the field.
    #[test]
    fn a_non_object_section_is_rejected_by_serde_not_reported_here() {
        let err = toml::from_str::<Config>(r#"shell = "bash""#).expect_err("must not parse");
        assert!(err.to_string().contains("ShellConfig"), "the error should name the type: {err}");
    }

    use tempfile::tempdir;

    fn config_from(text: &str) -> Config {
        toml::from_str(text).unwrap()
    }

    #[test]
    fn typed_config_errors_do_not_echo_source_values() {
        const SECRET: &str = "config-secret-sentinel";
        let document = parse_document(&format!("[provider.example]\ntimeout_ms = '{SECRET}'"))
            .expect("TOML syntax is valid");
        let error = validate_config_document(&document, Path::new("host.toml"))
            .expect_err("timeout_ms must be an integer");
        assert!(error.contains("host.toml"), "{error}");
        assert!(error.contains("schema"), "{error}");
        assert!(!error.contains(SECRET), "diagnostic exposed source value: {error}");
    }

    #[test]
    fn parses_the_documented_shape() {
        let config = config_from(
            r#"
model = "anthropic/claude-sonnet-4-6"
default_agent = "plan"
default_subagent = "general"

[permissions]
edit = "ask"

[permissions.shell]
"*" = "ask"
"git *" = "allow"

[provider.anthropic]
api_key = "test-key"

[provider.anthropic.headers]
"X-Test" = "1"

[agent.review]
model = "openai/gpt-5"
mode = "subagent"
"#,
        );
        assert_eq!(config.model.as_deref(), Some("anthropic/claude-sonnet-4-6"));
        assert_eq!(config.default_subagent.as_deref(), Some("general"));
        assert_eq!(config.provider("anthropic").unwrap().key().as_deref(), Some("test-key"));
        assert_eq!(
            config.provider("anthropic").unwrap().headers().get("X-Test").map(String::as_str),
            Some("1")
        );
        assert_eq!(config.agent["review"].model.as_deref(), Some("openai/gpt-5"));
        assert_eq!(config.agent["review"].mode, Some(AgentMode::Subagent));
        assert_eq!(config.permissions.rules().len(), 3);
    }

    #[test]
    fn reads_provider_credentials_and_endpoint_from_toml_fields() {
        let config = config_from(
            r#"
[provider.openrouter]
api_key = "sk-or"
base_url = "https://x/v1"
"#,
        );
        let provider = config.provider("openrouter").unwrap();
        assert_eq!(provider.key().as_deref(), Some("sk-or"));
        assert_eq!(provider.base().as_deref(), Some("https://x/v1"));
    }

    #[test]
    fn parses_explicit_permission_lists() {
        let config = config_from(
            r#"permissions = [{ action = "edit", resource = "*.env", effect = "deny" }]"#,
        );
        assert_eq!(
            config.permissions.rules(),
            &[PermissionRule {
                action: "edit".to_string(),
                resource: "*.env".to_string(),
                effect: Effect::Deny
            }]
        );
    }

    #[test]
    fn permission_rules_reject_unknown_effects_and_malformed_shapes() {
        for legacy_effect in ["always", "reject", "prompt"] {
            assert!(
                legacy_effect.parse::<Effect>().is_err(),
                "legacy permission effect must be rejected: {legacy_effect}"
            );
        }

        for source in [
            r#"permissions = { shell = "always" }"#,
            r#"permissions = { shell = { "*" = "sometimes" } }"#,
            r#"permissions = [{ action = "shell", effect = "allow", typo = true }]"#,
            r#"permissions = { shell = ["allow"] }"#,
        ] {
            assert!(
                toml::from_str::<Config>(source).is_err(),
                "invalid permission config must be rejected: {source}"
            );
        }
    }

    #[test]
    fn deep_merges_objects_and_replaces_arrays() {
        let mut base = toml::from_str::<Table>("[a]\nx = 1\ny = 2\nl = [1, 2]").unwrap();
        let overlay = toml::from_str::<TomlValue>("[a]\ny = 3\nl = [9]").unwrap();
        merge_into(&mut base, overlay);
        assert_eq!(base["a"]["x"].as_integer(), Some(1));
        assert_eq!(base["a"]["y"].as_integer(), Some(3));
        assert_eq!(base["a"]["l"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn loads_global_and_project_documents_in_order() {
        let dir = tempdir().unwrap();
        let project = dir.path().join("project");
        std::fs::create_dir_all(project.join(".git")).unwrap();

        // The host names the files and the directories. The test uses the
        // names it was given rather than any product's, because the point is
        // that there are none.
        let identity = crate::identity::Identity::under("host", "0.0.0", dir.path(), dir.path())
            .with_config_dirs([".compat"]);
        let global_file = identity.config_files()[0].clone();
        let project_file = identity.config_files()[0].clone();
        let compat = identity.config_dirs()[0].clone();
        std::fs::create_dir_all(identity.paths().config_dir.join(&compat)).unwrap();
        std::fs::create_dir_all(project.join(&compat)).unwrap();

        std::fs::write(
            identity.paths().config_dir.join(&global_file),
            "model = 'a/b'\n[extensions.host]\ncolor = 'nord'",
        )
        .unwrap();
        std::fs::write(project.join(&compat).join(&project_file), "model = 'c/d' # comment")
            .unwrap();

        let config = Config::load_with_global(&identity, &project).unwrap();
        assert_eq!(config.model.as_deref(), Some("c/d"));
        assert_eq!(config.extension("host").unwrap()["color"].as_str(), Some("nord"));
        assert_eq!(config.sources.len(), 2);
    }

    #[test]
    fn loads_system_user_and_project_documents_in_order() {
        let dir = tempdir().unwrap();
        let system = dir.path().join("system");
        let user = dir.path().join("user");
        let project = dir.path().join("project");
        std::fs::create_dir_all(&system).unwrap();
        std::fs::create_dir_all(user.join("config")).unwrap();
        std::fs::create_dir_all(project.join(".git")).unwrap();

        let identity = crate::identity::Identity::under("host", "0.0.0", &user, dir.path());
        let name = &identity.config_files()[0];
        std::fs::write(system.join(name), "model = 'system/model'").unwrap();
        std::fs::write(user.join("config").join(name), "[extensions.host]\ncolor = 'user-theme'")
            .unwrap();
        std::fs::write(project.join(name), "model = 'project/model'").unwrap();

        let config = Config::load_with_system_dir(&identity, &project, &system).unwrap();

        assert_eq!(config.model.as_deref(), Some("project/model"));
        assert_eq!(config.extension("host").unwrap()["color"].as_str(), Some("user-theme"));
        assert_eq!(
            config.sources,
            vec![system.join(name), user.join("config").join(name), project.join(name)]
        );
        assert_eq!(config.dirs[0], system);
        assert_eq!(config.dirs[1], user.join("config"));
    }

    #[test]
    fn project_scope_stops_at_the_repo_root() {
        let dir = tempdir().unwrap();
        let root = dir.path().join("repo");
        let nested = root.join("packages").join("app");
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::create_dir_all(&nested).unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        assert_eq!(
            project_dirs(nested.as_path()),
            vec![root.clone(), root.join("packages"), nested.clone()]
        );
        assert_eq!(project_dirs(&outside), vec![outside]);
    }

    #[test]
    fn reports_invalid_toml() {
        let dir = tempdir().unwrap();
        let identity = crate::identity::Identity::under("host", "0.0.0", dir.path(), dir.path());
        let name = identity.config_files()[0].clone();
        std::fs::create_dir_all(&identity.paths().config_dir).unwrap();
        std::fs::write(identity.paths().config_dir.join(&name), "model = [").unwrap();
        let err = Config::load_with_global(&identity, dir.path()).unwrap_err();
        assert!(err.contains(&name), "the message names the file that is wrong: {err}");
    }

    #[test]
    fn rejects_host_runtime_selection_in_sandbox_config() {
        let error = toml::from_str::<Config>("[sandbox]\nruntime = 'docker'")
            .expect_err("the SDK must not accept a host-specific runtime setting");
        assert!(error.to_string().contains("runtime"), "{error}");
    }

    #[test]
    fn rejects_unknown_fixed_fields_and_preserves_explicit_extension_tables() {
        for document in [
            "modle = 'provider/model'",
            "smallModel = 'provider/model'",
            "defaultAgent = 'primary'",
            "[tui]\nshowThiniking = false",
            "[tui]\nthinkingExpanded = true",
            "[tui]\nthemeMode = 'dark'",
            "[shell]\ntimeoutMs = 1000",
            "[provider.example]\napiKey = 'secret'",
            "[provider.example]\ntimeoutMs = 1000",
            "[provider.example]\nunknownOption = true",
            "[mcp.server]\nunknownOption = true",
            "[mcp.server]\nserverUrl = 'https://example.test/mcp'",
            "[mcp.server]\nallowHardlinkWrites = true",
            "[websearch.providers.local]\nmaxResults = 4",
            "[mcp.server]\nurl = 'https://example.test/mcp'",
        ] {
            assert!(
                toml::from_str::<Config>(document).is_err(),
                "accepted unknown config field in {document:?}"
            );
        }

        let config = toml::from_str::<Config>(
            "[experimental.preview]\nflag = true\n[provider.local.headers]\nX-Team = 'dev'",
        )
        .expect("extension tables retain their declared dynamic keys");
        assert!(config.experimental.contains_key("preview"));
        assert_eq!(config.provider["local"].headers["X-Team"], "dev");
    }

    #[test]
    fn config_loading_fails_on_unrecognised_and_removed_keys() {
        for (document, expected) in [
            ("modle = 'provider/model'", "modle"),
            ("[tui]\nshowThiniking = false", "tui"),
            ("theme = 'dark'", "theme"),
            ("extensions.host = 'red'", "extensions.host"),
            ("[provider.example]\nunknownOption = true", "unknownOption"),
            ("autoupdate = true", "removed"),
        ] {
            let dir = tempdir().unwrap();
            let identity =
                crate::identity::Identity::under("host", "0.0.0", dir.path(), dir.path());
            let name = identity.config_files()[0].clone();
            std::fs::create_dir_all(&identity.paths().config_dir).unwrap();
            std::fs::write(identity.paths().config_dir.join(&name), document).unwrap();

            let error = Config::load_with_global(&identity, dir.path()).unwrap_err();
            assert!(error.contains(expected), "{document:?}: {error}");
            assert!(error.contains(&name), "the error names the source file: {error}");
        }
    }

    #[test]
    fn config_loading_rejects_legacy_json_and_yaml_syntax() {
        for document in [r#"{"model":"provider/model"}"#, "model: provider/model\n"] {
            let dir = tempdir().unwrap();
            let identity =
                crate::identity::Identity::under("host", "0.0.0", dir.path(), dir.path());
            let name = identity.config_files()[0].clone();
            std::fs::create_dir_all(&identity.paths().config_dir).unwrap();
            std::fs::write(identity.paths().config_dir.join(&name), document).unwrap();

            let error = Config::load_with_global(&identity, dir.path())
                .expect_err("user config accepts TOML syntax only");
            assert!(error.contains(&name), "the error names the source file: {error}");
        }
    }

    #[test]
    fn syntax_errors_report_location_without_echoing_credentials() {
        let error = super::parse_document("[provider.test]\napi_key = 'private-value' !")
            .expect_err("trailing token");
        assert_eq!(error, "invalid TOML at line 2, column 27");
    }

    #[test]
    fn config_parser_rejects_excessively_nested_toml() {
        let within_limit = format!("value = {}0{}", "[".repeat(79), "]".repeat(79));
        super::parse_document(&within_limit).expect("nesting below the parser limit is accepted");

        let nested = format!("value = {}0{}", "[".repeat(128), "]".repeat(128));
        let error = super::parse_document(&nested).expect_err("excessive nesting is rejected");
        assert!(error.starts_with("invalid TOML at line 1, column "), "{error}");
    }

    #[test]
    fn unknown_provider_fields_use_safe_schema_diagnostics() {
        let dir = tempdir().unwrap();
        let identity = crate::identity::Identity::under("host", "0.0.0", dir.path(), dir.path());
        let name = identity.config_files()[0].clone();
        std::fs::create_dir_all(&identity.paths().config_dir).unwrap();
        std::fs::write(
            identity.paths().config_dir.join(&name),
            "[provider.example.options]\napi_key = 'legacy-secret'",
        )
        .unwrap();
        let err = Config::load_with_global(&identity, dir.path()).unwrap_err();
        assert!(err.contains("unknown field `options`"), "{err}");
        assert!(!err.contains("legacy-secret"), "secret values stay out of diagnostics: {err}");
    }
}
