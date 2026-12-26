# Neurust

Neurust is a modular Rust SDK for building AI applications. It provides a
provider-neutral model protocol, an agent and session engine, permission-aware
tool admission, event streaming, and persistence ports. Provider adapters,
SQLite, MCP, workspace discovery, shell jobs, sample tools, and coding-agent
profiles are separately selectable.

The [Neurust documentation website](docs/index.html) is the complete guide. It
covers the architecture and design model, a runnable starting path, providers,
tools and permissions, sessions and events, workspace context, integrations,
storage, crate selection, and development practices.

For a short architecture map, see [ARCHITECTURE.md](ARCHITECTURE.md). The
workspace is currently developed from the `dev` branch; use a matching source
revision when following APIs that have not yet shipped in a tagged release.

Neurust is MIT licensed. See [LICENSE](LICENSE).
