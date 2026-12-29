//! Core error type. Tool and provider failures that must reach the model are
//! wrapped as [`Error::Tool`] so callers can render them as tool output
//! instead of aborting the turn.

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Message(String),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),

    /// Storage failures are surfaced as text so they can be shown inline.
    #[error("storage failed: {0}")]
    Store(String),

    /// A storage failure, as text.
    ///
    /// A string rather than the implementation's own error type: the engine
    /// does not know what a host's storage is, and a failure that has to be
    /// shown to a user is shown as text anyway.
    #[error("storage failed: {0}")]
    Storage(String),

    /// A tool refused to run (bad input, missing file, permission denied).
    #[error("tool {tool} failed: {message}")]
    Tool { tool: String, message: String },

    /// The provider returned a non-2xx response or a malformed stream.
    ///
    /// `status` and `retry_after` are what let the retry policy tell a rate
    /// limit from a bad API key. Without them every provider failure looked
    /// identical, and the runner retried a 401 twice before reporting it, the
    /// response to a permanently wrong credential can never improve.
    #[error("provider {provider} failed: {message}")]
    Provider {
        provider: String,
        message: String,
        /// HTTP status, when the failure came from a non-2xx response.
        status: Option<u16>,
        /// Server-requested wait, parsed from `Retry-After`.
        retry_after_ms: Option<u64>,
        /// Provider-level retry guidance when no HTTP status is available.
        retryable: Option<bool>,
    },

    #[error("model {model} is not available")]
    ModelUnavailable { model: String },

    #[error("agent {agent} was not found")]
    AgentNotFound { agent: String },

    #[error("permission denied for {action} on {resources:?}")]
    PermissionDenied { action: String, resources: Vec<String> },

    #[error("session {session} was not found")]
    SessionNotFound { session: String },

    #[error(
        "no model configured; set `model` in the configuration file, or export a provider API key"
    )]
    NoModel,
}

impl Error {
    pub fn tool(tool: impl Into<String>, message: impl Into<String>) -> Self {
        Error::Tool { tool: tool.into(), message: message.into() }
    }

    /// A provider failure with no HTTP status, a stream that died mid-flight or
    /// a payload that would not decode.
    pub fn provider(provider: impl Into<String>, message: impl Into<String>) -> Self {
        Error::Provider {
            provider: provider.into(),
            message: message.into(),
            status: None,
            retry_after_ms: None,
            retryable: None,
        }
    }

    /// A non-2xx provider response.
    pub fn provider_status(
        provider: impl Into<String>,
        status: u16,
        message: impl Into<String>,
        retry_after_ms: Option<u64>,
    ) -> Self {
        Error::Provider {
            provider: provider.into(),
            message: message.into(),
            status: Some(status),
            retry_after_ms,
            retryable: None,
        }
    }

    /// The HTTP status behind this failure, when there is one.
    #[must_use]
    pub fn status(&self) -> Option<u16> {
        match self {
            Error::Provider { status, .. } => *status,
            _ => None,
        }
    }

    /// A server-requested wait before retrying.
    #[must_use]
    pub fn retry_after_ms(&self) -> Option<u64> {
        match self {
            Error::Provider { retry_after_ms, .. } => *retry_after_ms,
            _ => None,
        }
    }

    pub fn msg(message: impl Into<String>) -> Self {
        Error::Message(message.into())
    }
}

impl From<neurust_protocol::ProviderError> for Error {
    fn from(error: neurust_protocol::ProviderError) -> Self {
        if let Some(model) = &error.model_unavailable {
            return Error::ModelUnavailable { model: model.clone() };
        }
        Error::Provider {
            provider: error.provider,
            message: error.message,
            status: error.status,
            retry_after_ms: error.retry_after_ms,
            retryable: error.retryable,
        }
    }
}

impl From<Error> for String {
    fn from(value: Error) -> Self {
        value.to_string()
    }
}

impl serde::Serialize for Error {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}
