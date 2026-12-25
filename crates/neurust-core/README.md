# neurust-core

The agent engine. Provider request and streaming contracts live in
`neurust-protocol`; concrete HTTP adapters are separate packages. MCP and
shell process management, and filesystem workspace discovery are optional
crates outside the engine. Hosts install a `WorkspaceContextProvider` only
when they want configured and project instruction, command, import, and skill
discovery. Configured instruction paths are loaded only by that optional host
adapter; the core stores instruction values, applies exact-file approval, and
tracks durable instruction epochs. The core admits registered tool calls but
does not start shell processes, run Git, or search project paths by itself.
Repository context is a host-supplied snapshot parsed from bounded porcelain
output.

The `neurust` crate remains the convenience facade that re-exports the core
engine and the default provider implementations.
