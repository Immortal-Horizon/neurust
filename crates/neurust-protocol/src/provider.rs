//! Provider-neutral model request, response, credential, and streaming contracts.

use crate::catalog::{Catalog, ModelRef};
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

pub type Result<T> = std::result::Result<T, ProviderError>;

/// Provider-neutral failure data. HTTP adapters convert their concrete
/// transport errors at this boundary.
#[derive(Clone, Debug, thiserror::Error)]
#[error("provider {provider} failed: {message}")]
pub struct ProviderError {
    pub provider: String,
    pub message: String,
    pub status: Option<u16>,
    pub retry_after_ms: Option<u64>,
    pub model_unavailable: Option<String>,
    /// Explicit retry guidance for provider-level terminal failures. `None`
    /// preserves the transport default (retry unclassified stream failures).
    pub retryable: Option<bool>,
}

impl ProviderError {
    #[must_use]
    pub fn new(provider: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            provider: provider.into(),
            message: message.into(),
            status: None,
            retry_after_ms: None,
            model_unavailable: None,
            retryable: None,
        }
    }

    #[must_use]
    pub fn with_status(
        provider: impl Into<String>,
        status: u16,
        message: impl Into<String>,
        retry_after_ms: Option<u64>,
    ) -> Self {
        Self {
            provider: provider.into(),
            message: message.into(),
            status: Some(status),
            retry_after_ms,
            model_unavailable: None,
            retryable: None,
        }
    }

    #[must_use]
    pub fn model_unavailable(model: impl Into<String>) -> Self {
        let model = model.into();
        Self {
            provider: "model-selection".into(),
            message: format!("model {model} is not available"),
            status: None,
            retry_after_ms: None,
            model_unavailable: Some(model),
            retryable: Some(false),
        }
    }

    #[must_use]
    pub fn non_retryable(mut self) -> Self {
        self.retryable = Some(false);
        self
    }
}

/// Narrow provider-only settings. Application and workspace settings do not
/// cross the provider boundary.
#[derive(Clone, Debug, Default)]
pub struct ProviderSettings {
    pub model: Option<String>,
    pub disabled_providers: Vec<String>,
    pub providers: HashMap<String, ProviderEndpointSettings>,
}

#[derive(Clone, Debug, Default)]
pub struct ProviderEndpointSettings {
    pub api: Option<String>,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub headers: HashMap<String, String>,
    pub timeout_ms: Option<u64>,
    pub disabled: bool,
}

impl ProviderEndpointSettings {
    #[must_use]
    pub fn resolved_timeout_ms(&self) -> u64 {
        self.timeout_ms.unwrap_or(DEFAULT_TIMEOUT.as_millis() as u64).clamp(1_000, 3_600_000)
    }
}

impl ProviderSettings {
    #[must_use]
    pub fn provider(&self, id: &str) -> Option<&ProviderEndpointSettings> {
        self.providers.get(id).filter(|provider| !provider.disabled)
    }

    #[must_use]
    pub fn is_provider_disabled(&self, id: &str) -> bool {
        self.disabled_providers.iter().any(|disabled| disabled == id)
            || self.providers.get(id).is_some_and(|provider| provider.disabled)
    }
}

/// Default provider request timeout when no per-provider value is set.
pub const DEFAULT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

/// Credentials supplied immediately before a provider request.
///
/// Hosts that broker secrets can resolve them at request time instead of
/// retaining them in a provider registry for the lifetime of a session.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ProviderCredentials {
    pub api_key: Option<String>,
    /// OAuth access token kept separate from API-key configuration so a host
    /// can apply the sign-in flow's provider-specific request profile.
    pub oauth_access_token: Option<String>,
    pub headers: HashMap<String, String>,
    /// Selects provider-side request restrictions for the credential being
    /// used. Hosts should set this only for credentials obtained through the
    /// corresponding sign-in flow.
    pub request_profile: ProviderRequestProfile,
}

impl std::fmt::Debug for ProviderCredentials {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ProviderCredentials")
            .field("api_key_present", &self.api_key.is_some())
            .field("oauth_access_token_present", &self.oauth_access_token.is_some())
            .field("header_names", &self.headers.keys().collect::<Vec<_>>())
            .field("request_profile", &self.request_profile)
            .finish()
    }
}

/// Provider request behavior associated with a credential source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProviderRequestProfile {
    #[default]
    Standard,
    /// OpenAI Responses requests authenticated with a ChatGPT Plan OAuth
    /// connection, which accepts a narrower request shape than API-key calls.
    ChatGptPlan,
}

/// Resolves one provider's credentials immediately before a request begins.
pub type CredentialResolver =
    Arc<dyn Fn(String) -> BoxFuture<'static, Result<ProviderCredentials>> + Send + Sync>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dialect {
    Anthropic,
    OpenAi,
    OpenAiCompatible,
    Responses,
    Google,
}

impl Dialect {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Dialect::Anthropic => "anthropic",
            Dialect::OpenAi => "openai",
            Dialect::OpenAiCompatible => "openai-compatible",
            Dialect::Responses => "responses",
            Dialect::Google => "google",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct ChatRequest {
    pub model: String,
    pub system: Vec<SystemBlock>,
    pub messages: Vec<WireMessage>,
    pub tools: Vec<ToolDefinition>,
    pub tool_choice: ToolChoice,
    pub max_tokens: u32,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub reasoning: Option<ReasoningOptions>,
    pub stream: bool,
    pub metadata: HashMap<String, String>,
    pub extra_body: Map<String, Value>,
    pub session_id: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SystemBlock {
    pub text: String,
    /// Marks the block for provider prompt caching.
    pub cache: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug)]
pub enum WireContent {
    Text(String),
    Image {
        media_type: String,
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: Value,
        /// Opaque provider continuation metadata. Adapters may consume this
        /// only for their own provider; other dialects ignore it.
        metadata: Option<Value>,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
        is_error: bool,
    },
}

#[derive(Clone, Debug)]
pub struct WireMessage {
    pub role: Role,
    pub content: Vec<WireContent>,
    /// Marks this message as the end of a cacheable prefix.
    ///
    /// A flag on the *message* rather than on a content block, deliberately.
    /// `WireContent` is a tuple-variant enum constructed in a dozen places, and
    /// the one thing every dialect needs is "put the marker on the last thing
    /// here", a position, not a property of any particular block. Anthropic
    /// reads it as `cache_control` on the final content block; a dialect that
    /// wants a header instead reads the same flag.
    ///
    /// Providers that cache implicitly ignore it entirely, which is the point:
    /// OpenAI caches any prompt over ~1024 tokens whether or not it is told to,
    /// so there is nothing to send.
    pub cache_last: bool,
}

impl WireMessage {
    pub fn user(text: impl Into<String>) -> Self {
        WireMessage {
            role: Role::User,
            content: vec![WireContent::Text(text.into())],
            cache_last: false,
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        WireMessage {
            role: Role::Assistant,
            content: vec![WireContent::Text(text.into())],
            cache_last: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub schema: Value,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Tool(String),
}

#[derive(Clone, Debug)]
pub enum ReasoningOptions {
    Effort(String),
    BudgetTokens(u32),
    Toggle(bool),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cache_read: u64,
    pub cache_write: u64,
    pub reasoning: u64,
    /// Whether `input` includes the separately reported `cache_read` tokens.
    /// Providers with exclusive billing categories leave this false.
    pub input_includes_cache: bool,
}

impl Usage {
    /// Saturating, because every field comes from provider JSON.
    ///
    /// A gateway reporting `u64::MAX` tokens is not a thing that happens
    /// legitimately, and it should not be able to make the process panic in a
    /// debug build or wrap around in a release one.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.input.saturating_add(self.output)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Error,
    Other,
}

impl FinishReason {
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::ContentFilter => "content_filter",
            FinishReason::Error => "error",
            FinishReason::Other => "other",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum StreamEvent {
    StepStart,
    TextDelta(String),
    ReasoningDelta(String),
    ToolCallStart { index: usize, id: String, name: String, metadata: Option<Value> },
    ToolCallDelta { index: usize, json: String },
    ToolCallEnd { index: usize },
    StepFinish { usage: Option<Usage>, finish: Option<FinishReason> },
}

pub type ProviderStream = BoxStream<'static, Result<StreamEvent>>;

/// Host-supplied provider transport used by the session engine.
///
/// Neurust core owns request semantics and turn execution. A backend owns
/// provider discovery, dialect details, HTTP clients, and credentials.
pub trait ProviderBackend: Send + Sync {
    /// Catalog used to resolve model limits and pricing for active turns.
    fn catalog(&self) -> &Catalog;

    /// Resolve the configured default model against this backend's providers.
    fn default_model(&self, settings: &ProviderSettings) -> Option<ModelRef>;

    /// Stream one completion from the provider that owns `model`.
    fn stream<'a>(
        &'a self,
        model: &'a ModelRef,
        request: &'a ChatRequest,
    ) -> BoxFuture<'a, Result<ProviderStream>>;
}

impl ChatRequest {
    /// The latest user text, used for heuristics such as title generation.
    #[must_use]
    pub fn last_user_text(&self) -> String {
        self.messages
            .iter()
            .rev()
            .find(|message| message.role == Role::User)
            .map(|message| {
                message
                    .content
                    .iter()
                    .filter_map(|content| match content {
                        WireContent::Text(text) => Some(text.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default()
    }

    #[must_use]
    pub fn has_tools(&self) -> bool {
        !self.tools.is_empty()
    }
}
