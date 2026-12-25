# Neurust architecture

Neurust is a set of independently selectable SDK components. The core is the
agent/session engine; provider transports, MCP, shell processes, SQLite, sample
tools, and coding-agent profiles are separate crates.

```text
Application
  ├── neurust (optional convenience facade)
  ├── neurust-core ── neurust-protocol
  ├── neurust-workspace ── core workspace-context contract
  ├── neurust-providers ── neurust-protocol
  ├── neurust-mcp ── core tool contract
  ├── neurust-shell ── core event/error contracts
  └── neurust-store ── core persistence ports
```

`neurust-protocol` owns provider-neutral model and streaming contracts. It does
not depend on the runtime or HTTP libraries. `neurust-providers` owns the HTTP
dialects, SSE parser, catalog download/cache, and one-shot completion client.
Provider implementations can therefore be used without the agent engine.

`neurust-core` owns turns, sessions, generic permission admission, tool-call
coordination, and persistence contracts split by responsibility: `EventLog`,
`Transcript`, `Inbox`, `State`, `PermissionStore`, and `InstructionStore`.
`SessionPolicyStore` owns durable sandbox selections.
Event append plus transcript projection remains atomic through `EventLog`.
It does not own an HTTP client,
SQLite, MCP transport, or process management. A workspaceless session skips
repository, skill, and project-instruction discovery. Hosts can inject tool
filesystem capabilities after admission; instruction-reading capabilities are
separate.

The facade exposes `AgentBuilder` for one-prompt, fresh-session runs and
`RuntimeBuilder` for applications that want direct session lifecycle control.
Both use the same session engine and default to in-memory storage and a
workspaceless, deny-by-default session manager. Durable storage, workspace
paths, tools, and per-call filesystem grants are explicit builder inputs.
Applications with their own persistence or lifecycle wiring can continue to
construct `SessionManager` directly.

`neurust-shell` owns process and background-job lifecycle. A host must admit a
command and choose its isolation boundary before starting it. `neurust-store`
implements durable shell-job records only with its opt-in `shell-jobs` feature.
The engine itself does not spawn, recover, or stop shell processes.

## Persistence boundary

The core's persistence ports remain
synchronous. The SQLite adapter executes work on its own worker thread, which
keeps database blocking off Tokio executor threads and preserves transactional
append-plus-projection behavior. The current ports are suited to in-memory and
local durable stores; an async remote-store API has not been made part of the
public contract. Before stabilizing storage for remote backends, Neurust needs
an async port or a clearly specified adapter boundary that preserves atomicity,
cancellation, replay, and transaction lifetime semantics.

## Tool boundary

Tool implementations are host supplied. `Tool` contains only the model-facing
name, description, schema, and execution method. `ToolRegistration` separately
associates a `ToolPolicy` and `ToolExecution` contract. The session runner
applies declared path, network, workspace-filesystem, command, and worker
requirements before execution. Unspecified network access defaults to none;
host execution remains subject to the configured sandbox ceiling. Sensitive
workspace reads are identified by resolved paths declared by policy, not by a
tool's display name. Reading spilled prompt attachments also requires an
explicit semantic policy declaration.

Workspace discovery is now a host-supplied `WorkspaceContextProvider`. The
optional `neurust-workspace` crate supplies conventional and configured
instruction discovery, import expansion, command discovery, and skill
discovery. Core defines the provider contract, instruction values, permission
checks for exact external instruction files, and durable instruction epochs;
it does not scan or open project paths. When a host supplies `WorkspaceFs`, the
adapter uses it for workspace instruction, import, skill, and command reads.
Explicit host asset roots remain adapter-owned paths. The adapter owns skill
frontmatter parsing, including bounded YAML support for third-party skills.
Workspace discovery is disabled for `RuntimeBuilder` unless a workspace is
selected or the host installs a provider.

Repository state is another host capability. Core keeps the value types,
bounded porcelain parser, and prompt rendering, but does not run Git or inspect
`.git` metadata. The default provider reports no repository context. A host
that wants this context must run its fixed Git query inside its own approved
boundary and return only the bounded status text.

## Public API and releases

The facade selects optional crates through Cargo features. Features only change
compile-time availability; runtime permission and host sandbox policy remain
authoritative. Isolated consumer examples and Cargo metadata tests check that
provider-only and core-only users do not inherit unrelated implementations.

All publishable crates share one workspace version and the release workflow
publishes in dependency order. The public API remains pre-stabilization while
these contracts are being refined.
