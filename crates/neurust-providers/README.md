# neurust-providers

Default HTTP provider implementations for Neurust. This crate supplies the
OpenAI, Anthropic, Gemini, and Responses dialect adapters, the provider
registry, and catalog refresh/cache functions. It depends only on
`neurust-protocol` for the provider contract; no agent engine is required.

Build your own provider adapter against `neurust-protocol` when you do not need
the bundled HTTP clients.
