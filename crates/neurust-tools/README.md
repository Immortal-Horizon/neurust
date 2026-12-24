# neurust-tools

`neurust-tools` is a small SDK example crate, not a general-purpose toolbox.
`sample::builtin()` registers workspace-scoped `read` and `write` tools that
use the `WorkspaceFs` capability supplied by the host. The tools refuse to run
when that capability is absent and do not open paths directly.

The crate intentionally has no shell, browser, network, search, MCP, container,
or worker-launch implementation. Applications should define product-specific
tools in their own crates and decide which execution and sandbox guarantees to
provide.
