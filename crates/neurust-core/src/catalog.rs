//! Provider-neutral model metadata re-exported from the wire-contract crate.
//!
//! Catalog downloading and caching belong to provider-side infrastructure;
//! the engine only consumes these data types and the provider's model metadata.

pub use neurust_protocol::catalog::{Catalog, Cost, Limit, ModelEntry, ModelRef, ProviderEntry};
