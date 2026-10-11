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

    #[error(transparent)]
    Http(#[from] reqwest::Error),

    /// Storage failures are surfaced as text so they can be shown inline.
    #[error("storage failed: {0}")]
    Store(String),

    #[error(transparent)]
    Storage(#[from] picogent_store::Error),

    /// A tool refused to run (bad input, missing file, permission denied).
    #[error("tool {tool} failed: {message}")]
    Tool { tool: String, message: String },

    /// The provider returned a non-2xx response or a malformed stream.
    #[error("provider {provider} failed: {message}")]
    Provider { provider: String, message: String },

    #[error("model {model} is not available")]
    ModelUnavailable { model: String },

    #[error("agent {agent} was not found")]
    AgentNotFound { agent: String },

    #[error("permission denied for {action} on {resources:?}")]
    PermissionDenied { action: String, resources: Vec<String> },

    #[error("session {session} was not found")]
    SessionNotFound { session: String },

    #[error("no model configured; run `picogent auth login` or set a default model")]
    NoModel,
}

impl Error {
    pub fn tool(tool: impl Into<String>, message: impl Into<String>) -> Self {
        Error::Tool { tool: tool.into(), message: message.into() }
    }

    pub fn provider(provider: impl Into<String>, message: impl Into<String>) -> Self {
        Error::Provider { provider: provider.into(), message: message.into() }
    }

    pub fn msg(message: impl Into<String>) -> Self {
        Error::Message(message.into())
    }
}

impl From<Error> for String {
    fn from(value: Error) -> Self {
        value.to_string()
    }
}

impl serde::Serialize for Error {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}
