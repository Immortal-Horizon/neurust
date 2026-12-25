//! Provider-neutral model and streaming contracts.
//!
//! This crate deliberately has no HTTP client, database, filesystem discovery,
//! or agent-runtime dependency. Hosts and provider implementations can share
//! these types without depending on the Neurust session engine.

pub mod catalog;
pub mod provider;

pub use catalog::{Catalog, Cost, Limit, ModelEntry, ModelRef, ProviderEntry};
pub use provider::{
    ChatRequest, CredentialResolver, Dialect, FinishReason, ProviderBackend, ProviderCredentials,
    ProviderEndpointSettings, ProviderError, ProviderRequestProfile, ProviderSettings,
    ProviderStream, ReasoningOptions, Role, StreamEvent, SystemBlock, ToolChoice, ToolDefinition,
    Usage, WireContent, WireMessage,
};
