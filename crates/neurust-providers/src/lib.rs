//! Default HTTP provider backends implementing Neurust's independent protocol.
pub mod catalog;
pub mod completion;
pub mod registry;

pub use completion::CompletionClient;
pub use neurust_protocol::{
    Catalog, ModelRef, ProviderBackend, ProviderCredentials, ProviderEndpointSettings,
    ProviderError, ProviderSettings,
};

pub mod provider;
