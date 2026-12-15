# neurust-core

The provider-neutral agent engine. It defines the session lifecycle, prompt and
tool protocols, permission checks, and the `ProviderBackend` interface. It does
not choose an HTTP client or provider dialect. Hosts can implement that
interface or use the default adapters from `neurust-providers`.

The `neurust` crate remains the convenience facade that re-exports the core
engine and the default provider implementations.
