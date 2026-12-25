```
█▀▀▀▀▀▀▀▄ ▄▀▀▀▀▀▀▀▄ █▀▄   █▀▄ █▀▀▀▀▀▀▀▄ █▀▄   █▀▄ ▄▀▀▀▀▀▀▀▄ █▀▀▀▀▀▀▀▄
▀▀▀▀▀▀▀▀▀ ▀▀▀▀▀▀▀▀▀ ▀▀▀   ▀▀▀ ▀▀▀▀▀▀▀▀▀ ▀▀▀   ▀▀▀ ▀▀▀▀▀▀▀▀▀ ▀▀▀▀▀▀▀▀▀
█▀▄   █▀▄ █▀▄▄▄█    █▀▄   █▀▄ █▀▀▀▀▀▀▀▄ █▀▄   █▀▄  ▀▀▀▀▀▀▀▄    █▀▄   
█ █   █ █ █ ▀▄▄▄▄▄▄ █ ▀▄▄▄█ █ █ █▀▄ ▀█  █ ▀▄▄▄█ █ ▄▄▄▄▄▄▄██    █ █   
▀▄█   ▀▄█ ▀▄▄▄▄▄▄▄█ ▀▄▄▄▄▄▄▄▀ ▀▄█  ▀▄▄█ ▀▄▄▄▄▄▄▄▀ ▀▄▄▄▄▄▄▄▀    █▄█   
```

Neurust is the agent development SDK from [Immortal Horizon](https://www.immortalhorizon.org).

Building blocks for a Rust AI application: the agent loop, provider-neutral
contracts, optional HTTP providers, a tool protocol, and a store behind ports.

You have maximum flexibility with implementing your own storage and agentic tools.

The host supplies an identity, optional workspace services, and the tools it
wants; Neurust handles the low-level agent flow and tool admission.

Small sample tools and a SQLite store are provided in optional crates. The
sample tools show the extension boundary; they are not a production toolbox.

```
   +--------------------------------------------------------------+
   |                            host                              |
   |   identity, optional workspace, config, tools, front end     |
   +------------------------------+-------------------------------+
                                  |
                                  v
   +--------------------------------------------------------------+
   |                        neurust-core                           |
   |                                                              |
   |   turn loop      provider ports permissions     context API  |
   |   sessions       tool protocol  command values  instructions |
   |   subagents      event bus      interaction     prompts       |
   |                                                              |
   |   persistence ports:                                          |
   |   EventLog   Transcript   Inbox   State                       |
   |   PermissionStore   InstructionStore                          |
   +---------+------------------+------------------+--------------+
             |                  |                  |
             v                  v                  v
   +------------------+  +------------------+  +------------------+
   |  neurust-tools   |  |  neurust-store   |  |  your own impl   |
   |  sample tools    |  |  SQLite + tests  |  |  of the ports    |
   |  (optional)      |  |  (optional)      |  |  (optional)      |
   +------------------+  +------------------+  +------------------+
```

## Contents

- [What neurust is](#what-neurust-is)
- [The crates](#the-crates)
- [Design principles](#design-principles)
- [Quick start](#quick-start)
- [A small tool-using agent](#a-small-tool-using-agent)
- [A minimal host](#a-minimal-host)
- [Identity and paths](#identity-and-paths)
- [Persistence ports](#persistence-ports)
- [Providers](#providers)
- [The tool protocol and sample tools](#the-tool-protocol-and-sample-tools)
- [Sessions and subagents](#sessions-and-subagents)
- [Configuration](#configuration)
- [MCP, skills, commands and instructions](#mcp-skills-commands-and-instructions)
- [The SQLite store](#the-sqlite-store)
- [Project layout](#project-layout)
- [Examples and documentation](#examples-and-documentation)
- [Testing and CI](#testing-and-ci)
- [Contributing](#contributing)
- [History](#history)
- [Licence](#licence)

## What neurust is

neurust is an SDK for building an AI agent in Rust.
It has no opinion about where a user's files go, and no knowledge of which
tools exist. It is the LLM interface and the protocol around it, and a host
decides the rest.

The engine knows how to:

- Run a turn: admit a prompt, build the request, stream the answer, execute
  tool calls, and persist what happened.
- Consume provider-neutral streaming contracts. Concrete HTTP dialects live in
  `neurust-providers`.
- Gate every tool call through an ordered permission ruleset.
- Keep a transcript, a durable event log, a prompt queue and small state.
- Accept host-supplied skills and project instructions, and expand user-defined
  command values without starting shell processes.
- Run subagents and compact a long transcript.

MCP is an optional host integration in `neurust-mcp`. The host owns its
configuration, transport lifecycle, and registration with the session's tool
registry.

The engine does not know:

- Its own name, version or file layout.
- Which tools exist.
- How anything is stored.
- Which configuration files to look for.

All persistence capabilities are supplied by the host.

## The crates

| Crate | What it carries |
|---|---|
| `neurust` | Convenience facade: curated exports from the core and default HTTP providers. |
| `neurust-core` | Agent/session engine, permissions, generic tool contract, event vocabulary, and durability ports. |
| `neurust-workspace` | Optional filesystem-backed project instruction, skill, and command discovery. |
| `neurust-protocol` | Provider-neutral model request, stream, credential, error, catalog, and model-reference contracts. |
| `neurust-providers` | Default HTTP provider dialects, provider registry, streaming parser, and catalog integration. |
| `neurust-mcp` | Optional MCP client, transport, discovery, and tool adapter. |
| `neurust-shell` | Optional host-managed shell processes and durable background jobs. The host owns admission and sandbox policy. |
| `neurust-tools` | Optional sample tools: capability-backed workspace `read` and `write` implementations intended to demonstrate the `Tool` API. |
| `neurust-store` | The SQLite implementation of the engine's ports, and the conformance suite that says what any implementation owes. |
| `neurust-coding-agents` | Optional reusable coding, planning, and review agent profiles for hosts that want a ready-made starting point. |

`neurust-providers` depends on `neurust-protocol`, not the agent engine. MCP,
the SQLite store, sample tools, and coding-agent profiles are separate optional
packages. Shell process management is also optional and lives outside the
engine. The sample tool crate is small and is not a general-purpose toolbox;
hosts should own product-specific tools and execution policy.

## Design principles

**The engine is branding-agnostic.** It does not know its own name, its own
file layout, or its own configuration file names. The host tells it. The
identity is carried, not read from a global, so two hosts in one process share
nothing: two user agents, two sets of paths, two temporary directories.

**The engine dispatches registered tools.** Tool implementations are supplied
by the host or optional crates. Security semantics are declared by tool
capabilities rather than inferred from tool names.

**The engine does not know how to store anything.** Similarly to the toolbox,
the user of the library provides the store. A host that wants no persistence
at all can use the in-memory implementation the engine carries.

**The event log is the source of truth.** The transcript is a projection of
the log, written in the same transaction as the fact it describes. A read model
can never disagree with the log, and a restart can reconstruct what a crash
left behind.

**The sample toolbox is built on the engine.** The engine defines the tool
contract and admission path. It does not provide product-specific tools.

**Example tools use host capabilities.** The sample `read` and `write` tools
require a `WorkspaceFs` capability from the host and never open host paths
directly. They demonstrate the protocol; they are not a security policy or a
complete coding toolbox.

## Quick start

The crates are published to crates.io. Add the crates you need to your
application:

```toml
[dependencies]
neurust = "1.0.0"
```

The facade includes the default HTTP providers. Disable default features when
the host supplies its own provider implementation, or opt into the other
packages explicitly:

```toml
[dependencies]
neurust = { version = "1.0.0", default-features = false, features = ["sqlite", "mcp", "sample-tools", "coding-agents"] }
```

The feature names are `providers` (enabled by default), `sqlite`, `mcp`,
`sample-tools`, `coding-agents`, `shell`, and `workspace`. `sqlite-shell-jobs` enables the
SQLite adapter for shell-job records alongside the shell crate. Features add
optional dependencies and re-exports; they do not grant runtime permissions.

Build and test the workspace:

```sh
cargo build --workspace
cargo test --workspace
cargo doc --workspace --open
```

## A small tool-using agent

`AgentBuilder` assembles the existing session engine with a provider, model,
and optional tools. Each `run` creates a fresh session. Tool permissions remain
deny-by-default unless the host selects a mode explicitly.

```rust,ignore
use neurust::{AgentBuilder, ModelRef};
use std::sync::Arc;

let agent = AgentBuilder::new(provider, ModelRef::parse("local/model")?)
    .with_tools(tools)
    .build();
let answer = agent.run("Find the relevant documents").await?;
```

Use `RuntimeBuilder` directly when the application needs to retain and manage
sessions, install custom storage, or attach permission and workspace services.

## A minimal host

For a small application, `RuntimeBuilder` supplies an in-memory store and a
workspaceless, deny-by-default session manager. Hosts that need durable state,
workspace discovery, or filesystem tools add those capabilities explicitly.

```rust
use neurust::provider::ProviderBackend;
use neurust::session::Session;
use neurust::tool::Tool;
use neurust::RuntimeBuilder;
use std::sync::Arc;

async fn create_session(
    provider: Arc<dyn ProviderBackend>,
    tools: Vec<Arc<dyn Tool>>,
) -> neurust::Result<Session> {
    let runtime = RuntimeBuilder::new(provider).with_tools(tools).build();
    runtime.sessions.create(Default::default()).await
}
```

The in-memory default does not survive process exit. Use `with_storage` with
`neurust-store` or another implementation when sessions must be durable.

The whole of what a host provides, over the engine's own in-memory ports:

```rust
use neurust::bus::Bus;
use neurust::catalog::Catalog;
use neurust::config::Config;
use neurust::identity::Identity;
use neurust::memory::Memory;
use neurust::permission::{Mode, Permissions};
use neurust::provider::registry::Registry;
use neurust::session::{CreateOptions, SessionManager};
use neurust::tool::ToolRegistry;
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Who the host is.
    let identity = Arc::new(Identity::anonymous());

    // Where it keeps what it knows. The engine's own implementation keeps
    // nothing; a host supplies its own.
    // In this example, we just hold it in memory.
    // You may opt to use any persistent format you wish, including SQLite.
    let memory = Arc::new(Memory::new());
    let storage = neurust::memory::storage(&memory);

    // What it is allowed to do.
    let config = Arc::new(Config::default());
    let bus = Bus::with_log(64, storage.log().clone());
    let permissions = Arc::new(Permissions::new(
        &config,
        "prj_1",
        "/w",
        Mode::DenyAll,
        bus.clone(),
        storage.state().clone(),
    ));

    // And the manager that runs the turns.
    let manager = SessionManager::new(
        Arc::clone(&config),
        Arc::clone(&storage),
        bus,
        Arc::new(Registry::build(&config, Catalog::bundled(), &identity)),
        Arc::new(ToolRegistry::new(Vec::new())),
        permissions,
        std::path::PathBuf::from("/w"),
        std::path::PathBuf::from("/w"),
        identity,
    );

    let tokio = tokio::runtime::Runtime::new()?;
    let session = tokio.block_on(manager.create(CreateOptions::default()))?;
    assert!(!session.id.is_empty());
    Ok(())
}
```

That example is also a doctest, so `cargo test` checks it.

The four things a host provides are:

1. **An identity** -- the name, the version and the paths.
2. **Four ports** -- the log, the read model, the prompt queue and small
   state.
3. **A tool set** -- what the model may call.
4. **An optional workspace** -- where it is working, when the host has one.

## Identity and paths

`Identity` is the answer to "who is running this". It carries:

- A name, which reaches the user agent, container names, temporary
  directories, the MCP handshake and the project's dot-directory.
- A version, which reaches the user agent.
- Paths: home, config, data, state, cache and database.
- Configuration file names, most preferred first.
- Configuration directories inside a project.

```rust
use neurust::identity::{Identity, Paths};
use std::path::PathBuf;

let identity = Identity::new(
    "acme",
    "2.1.0",
    Paths {
        home: PathBuf::from("/home/ada"),
        config_dir: PathBuf::from("/home/ada/.config/acme"),
        data_dir: PathBuf::from("/home/ada/.local/share/acme"),
        state_dir: PathBuf::from("/home/ada/.local/state/acme"),
        cache_dir: PathBuf::from("/home/ada/.cache/acme"),
        database: PathBuf::from("/home/ada/.local/share/acme/state.db"),
    },
);

assert_eq!(identity.user_agent(), "acme/2.1.0");
assert_eq!(identity.project_dir(), ".acme");
```

`Identity::anonymous()` is available for tests and examples. A host that keeps
everything under one directory can use `Identity::under`.

Because the identity is carried rather than global, two hosts in one process
get two user agents, two sets of paths and two temporary directories. That is
what lets one engine sit under two products without either product's name
leaking into the other's output.

## Persistence ports

The engine names seven traits and none of the implementation's database types.

| Port | Responsibility |
|---|---|
| `EventLog` | The durable, ordered record. `append` writes a fact and the projection it implies in one transaction. |
| `Transcript` | The read model. A projection of the log, reconstructible from it. |
| `Inbox` | The durable prompt queue and admission-time session policy snapshot. |
| `State` | Generic small key/value state. |
| `PermissionStore` | Saved user-approved permission rules. |
| `InstructionStore` | Session-scoped external instruction grants, instruction epochs, and content-addressed instruction blobs. |
| `SessionPolicyStore` | Per-session sandbox selections and policy-generation updates. Prompt admission captures the generation through `Inbox`. |

The transaction type lives on `ProjectionSink`, not on the trait the engine
holds, because a trait with an associated type cannot be held as `dyn Trait`
without the holder naming the implementation's transaction type. The guarantee
it expressed -- a fact and its projection are one write -- is now expressed in
`EventLog::append`'s contract and checked by the store's tests.

### The conformance suite

`neurust::conformance::all` is the contract. An implementation that passes it
behaves like a store the engine can use. The suite lives in the engine, and
the store's documentation shows running it against the SQLite implementation.

```rust
use neurust::conformance;
use neurust_store::ports;
use neurust_store::Store;
use std::sync::Arc;

let store = Arc::new(Store::memory()?);
let storage = ports::storage(&store);

conformance::all(
    storage.log().as_ref(),
    storage.transcript().as_ref(),
    storage.inbox().as_ref(),
    storage.state().as_ref(),
    storage.permissions().as_ref(),
);

let event = storage.log().append("ses_1", "session.created", "{}")?;
assert_eq!(event.seq, 1);
```

`InstructionStore` and `SessionPolicyStore` conformance run separately because
their records require a session row. Hosts should create a test session, then
call the corresponding conformance functions with the appropriate port.

### The in-memory implementation

`neurust::memory` carries implementations of the persistence ports. It is what the
engine's own tests use, and it is what lets the engine depend on no store at
all, dev-dependencies included. A dev-dependency cycle would make Cargo build
the engine twice, and a trait from one copy is not a trait from the other.

## Providers

The provider layer is dialect-based. A provider entry names the API shape, and
the registry builds the right request and parses the right stream.

| Dialect | Used for |
|---|---|
| `anthropic` | Anthropic Messages. |
| `openai` | OpenAI Chat Completions. |
| `responses` | The OpenAI Responses API. |
| `openai-compatible` | Any endpoint that speaks the OpenAI shape. |
| `google` | Google Gemini. |

Model references have the shape `provider/model`, with an optional variant
after `#`. The catalog is an embedded snapshot of models.dev, so context
limits and pricing are available without a network call. The snapshot can be
refreshed from models.dev at runtime.

Provider keys come from the configuration or from the environment. The catalog
names the environment variables a provider expects, and the registry falls back
to `PROVIDER_API_KEY`, `PROVIDER_TOKEN` and `PROVIDER_KEY`.

Prompt caching is applied where the dialect supports it. The system prompt is
split into a stable half and a volatile half, and cache breakpoints are placed
on the parts worth reusing. Dialects that do not understand cache markers
ignore them.

Retries are bounded by `retry.max_attempts`, `retry.base_backoff_ms` and
`retry.max_backoff_ms`. A retry is a physical attempt, not a logical step, so it
does not consume the agent's step budget.

For an application that only needs one text completion and no sessions or
tools, `neurust_providers::CompletionClient` wraps any `ProviderBackend` and
collects its text stream. The facade re-exports it when the `providers` feature
is enabled.

## The tool protocol and sample tools

The engine defines the tool protocol: the `Tool` trait, `ToolContext`,
`ToolRegistry`, and `ToolOutput`. Hosts can register their own implementations
without depending on `neurust-tools`.

`neurust-tools` is a small example crate. `sample::builtin()` registers two
tools:

| Tool | What it demonstrates |
|---|---|
| `read` | A read operation through the host-provided `WorkspaceFs` capability. |
| `write` | A bounded write through the same capability. |

The examples refuse to run when `ToolContext.workspace_fs` is absent and never
open host paths directly. They are not a complete coding toolbox, worker
runtime, or sandbox policy. Picogent and other applications own their
product-specific tools, worker dispatch, and security decisions.

### Supplying a sandbox backend

Neurust defines the sandbox contract; the application supplies the operating
system launcher and the worker runtime. Implement `SandboxBackend` to check
whether the requested controls are available and start a worker. The host builds
`SandboxLaunchSpec` from its trusted admission result, then returns a
`SandboxedWorker` that owns the process or other execution resource. Neurust
validates the launch attestation before creating a `SandboxWorkerLease` and
checks every tool or typed MCP call against that lease's capabilities and
fencing identity.

Keep executable selection, worker-ID dispatch, process setup, and OS-specific
APIs in the host. A host can map the contract to Linux namespaces and cgroups,
FreeBSD Capsicum, OpenBSD pledge/unveil, Windows AppContainer and job objects,
or a different verified runtime. Neurust does not choose a backend or assume
that a platform feature exists. If a backend cannot establish a requested
control, it must fail the launch unless the host explicitly admits that
specific unavailable control under a weaker profile. A worker's own claim is
not evidence that the launcher established a control.

Tools that access files should use the injected `WorkspaceFs` capability so a
host can enforce workspace-relative access through descriptors or a broker.
Custom worker IDs remain host-owned: the host validates their configuration,
selects the executable, and implements the worker protocol. Neurust supplies
the generic lease and attestation checks without maintaining a registry of
application-specific worker factories. The default `InProcessToolExecutor`
does not establish process isolation; applications that require isolation must
install an executor backed by their verified sandbox route.

### Spill

When tool output is too large to send, the engine writes it to a file under the
host's data directory and tells the model the path. Spilled files are retained
for seven days. The part that matters survives instead of being truncated from
the end.

## Sessions and subagents

A session owns its transcript, its inbox and its execution state. The manager
admits prompts, runs turns, streams events and handles interruption.

```
   prompt ---> inbox ---> turn runner ---> provider stream
                              |
                              +--> tool calls ---> registry
                              |
                              +--> event log ---> transcript projection
```

### Admission, delivery and execution

These are three different things:

- **Admission** puts a prompt in the durable inbox.
- **Delivery** decides when it reaches the turn. `queue` waits for the turn to
  end; `steer` interrupts at the next step boundary.
- **Execution** is the turn itself, with its own step budget and retries.

Keeping them separate is what makes steering a running turn correct instead of
a race.

### Recovery

A session interrupted by a crash is reopened at startup. Recovery resolves the
indeterminate execution state and reopens the session, but it does not replay
the interrupted model call, because that request was never recorded. The
recovery text says so. A session that dies every time it is touched is
reopened a bounded number of times, and the counter is read from the log so it
survives the restart that is supposed to reset it.

### Subagents

The `task` tool runs a child session. The child gets its own transcript, its
own step budget and its own agent. It is hidden from the parent's session
list, but it is reachable through the store, because a delegation you cannot
inspect is a delegation you have to trust.

### Compaction

When the transcript crosses `limits.compaction_threshold`, the engine
summarises it and continues from the summary. `compaction_output_allowance`
reserves room for the summary itself.

## Configuration

The engine reads configuration, but the host names the files and directories.
An engine that looked for one product's files would not be portable.

The host supplies:

- `config_files`, most preferred first.
- `config_dirs`, the directories inside a project that hold configuration.
- The global configuration directory, through `Paths::config_dir`.

Agent, command, and host-authored skill frontmatter uses TOML fenced by `+++`. The skill loader can also read bounded YAML frontmatter fenced by `---` for third-party skills.

The engine merges documents from lowest to highest precedence, parses them,
and reports keys that nothing reads. A key that was removed gets a different
message from a key that never existed, because "this was removed" and "this is
a typo" send the reader to different places.

The TOML-native engine key set is frozen at 2.0.0. Shell path, arguments, and
timeout settings belong to the host's shell integration, not the engine
configuration. The former host-specific
top-level `theme` and `[tui]` settings were retired from the SDK surface and
now live in the host's extension table.

`$schema`, `model`, `small_model`, `default_agent`, `default_subagent`, `username`,
`instructions`, `disabled_providers`, `formatter`, `websearch`,
`sandbox`, `provider`, `agent`, `permissions`, `limits`, `retry`, `tools`,
`extensions`, `experimental`.

`default_subagent` selects the configured subagent used when a `task` request
omits its `subagent_type`. A host can set it in config or leave it unset to use
the first available configured subagent.

Nested stable sections are `websearch`, `sandbox`, `tools`, `limits`
and `retry`. `[extensions.<host>]` is preserved as a host-owned TOML table;
Neurust validates that each host entry is a table but leaves its inner schema to
that host. For example, a frontend can use `[extensions.my_frontend.ui]`
without adding frontend-specific fields to Neurust's public `Config` type.

### Permissions

Rules are ordered and later rules win. Each rule has an `action`, a `resource`
and an `effect` of `allow`, `deny` or `ask`.

The engine defines two actions of its own:

- `shell` -- running a command line.
- `external_directory` -- touching a path outside the workspace.

`external_directory` is separate from `read` and `write` because "this file is
outside the project" is a different question from "may I edit this file". A
user who allows edits under `src/**` has not thereby agreed to edits under
`/etc`.

The four modes are `Prompt`, `AutoAccept`, `DenyAll` and `Bypass`. The mode is
a property of the front end, not a setting on a tool: it is the answer to "who
is watching".

## MCP, skills, commands and instructions

### MCP

MCP is an optional client integration in `neurust-mcp`, not part of the
session engine. The host owns server configuration and lifecycle, calls
`McpRegistry::connect_all` (or supplies a sandbox-aware transport factory),
then registers `registry.tools()` with its tool registry. Applications that do
not need MCP can omit its HTTP and transport dependencies.

### Skills

A skill is a directory containing `SKILL.md` with frontmatter and a body. The
optional `neurust-workspace` crate provides filesystem discovery under
`skills/` and the host's dot-directory. Hosts that do not install that adapter
do not scan project paths. Native skill metadata uses TOML; bounded YAML
frontmatter remains supported for third-party skills.

Skills are presented as a catalog. A skill's instructions are loaded only when
the model requests it or the user names it with `@name`. Ten skills are
invisible in the prompt; forty would not be.

### Commands

A command is a Markdown file with frontmatter, discovered by the optional
`neurust-workspace` crate under `commands/`, `command/`, or the host's
dot-directory. Core owns command metadata and expansion; it does not scan
files. The name is the path minus `.md`, so
`commands/deploy/prod.md` is `/deploy/prod`.

Commands support `$1` through `$9` and `$ARGUMENTS`. Hosts may implement shell
substitution by routing it through their admitted shell tool; the engine does
not launch a process for interpolation. Commands may switch the agent or model,
or run as a subagent.

### Instructions

`AGENTS.md` files and configured instruction references are loaded by an
installed workspace context provider. When workspace filesystem access is
granted, discovery and import reads go through that capability. Exact
instruction paths outside approved asset roots require the session's external
instruction approval. The session engine receives instruction values and
tracks their durable epochs; it does not enumerate files. Instruction blobs
are content-addressed, so an instruction that has already been sent is not
sent again, and an instruction survives its source file changing.

## The SQLite store

`neurust-store` is the reference implementation of the persistence ports. It owns the
schema, the migrations and the queries. The conformance suite it has to pass
lives in the engine, so the contract is not defined by the implementation.

```rust
use neurust_store::Store;
use std::sync::Arc;

let store = Arc::new(Store::open("/path/to/state.db")?);
let storage = neurust_store::ports::storage(&store);
```

`Store::memory()` opens an in-memory database for tests.

### Schema

The schema is versioned by an integer that counts migrations. It is not the
crate version, and the two are deliberately unrelated: a release can happen
without a migration, and a migration can be appended without a major release.

The tables are:

- `meta` -- schema metadata.
- `project` -- one row per workspace path.
- `session` -- sessions, including forks and subagent children.
- `message` -- messages, with token and cost totals.
- `part` -- text, reasoning and tool parts.
- `permission` -- saved `always` rules.
- `session_inbox` -- the durable prompt queue.
- `instruction_blob` and `instruction_state` -- content-addressed
  instructions and what has been sent.
- `event` and `event_sequence` -- the append-only log and its ordering.
- `execution_claim` -- the write-ahead execution claim.

Migrations are append-only. A fresh database reaches the current version, and
every earlier version upgrades cleanly. Both are tested beside the migrations,
where a failure can point at a step.

### The event log and the projection

`append` writes a fact and the projection it implies in one transaction. The
projection is typed: the engine says what a fact means, and the store says how
to write that meaning down. A typed delta cannot be mismatched with its
payload.

### Usage

`usage_report` answers "what did this cost" per model and per day, not just per
session. A session has no day, and only remembers the last model it used.

## Project layout

```
neurust/
├── crates/
│   ├── neurust/                 curated feature-gated facade
│   ├── neurust-core/            agent and session engine
│   ├── neurust-workspace/       optional filesystem workspace discovery
│   ├── neurust-protocol/        provider-neutral contracts
│   ├── neurust-providers/       HTTP provider adapters and catalog transport
│   ├── neurust-mcp/             optional MCP transport and tool adapter
│   ├── neurust-shell/           optional shell process/job manager
│   ├── neurust-store/           optional SQLite durability ports
│   ├── neurust-tools/           optional sample capability-backed tools
│   └── neurust-coding-agents/   optional coding-agent profiles
└── examples/
    ├── custom-provider/         protocol-only provider consumer
    ├── custom-tool/             core-only tool consumer
    └── local-only-agent/        facade consumer without HTTP providers
```

## Examples and documentation

Every crate carries runnable examples in its documentation. `cargo doc --open`
builds them and `cargo test` checks them. An example that is not run is a
comment that is not checked.

The engine's crate documentation walks the whole of what a host provides: an
identity, persistence capabilities, a tool set and an execution context. Hosts without a
filesystem environment can use `SessionManager::new_without_workspace`, which
disables repository, skill, and project-instruction discovery. The store's documentation
shows opening the database and running the conformance suite. The sample-tools
documentation shows registering the capability-backed examples.

Start with:

```sh
cargo doc --workspace --open
```

## Testing and CI

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo build --workspace
cargo test --workspace --no-fail-fast
cargo doc --workspace --no-deps
```

CI runs on Linux, macOS and Windows, and also checks:

- Tracked Rust files use LF line endings.
- Unsafe code is limited to the audited Windows file-identity helper in
  `neurust-core/src/tool/worker.rs`.
- The declared minimum Rust version builds and tests.
- Documentation builds, because the crate docs carry the examples.

The engine's tests use the in-memory ports, so the ports are exercised with no
SQLite in the process. The store's tests run the conformance suite and the
migration chain. The sample-tools tests verify the example registry.

Two guards are worth knowing about:

- `no_brand.rs` reads the engine's source, strips comments, and fails if a
  string literal names a product. The engine is not allowed to call itself
  something.
- `no_store.rs` fails if the engine starts naming a store.

(These are very simple guards, though, so don't rely on them for 100% assurance)
(Always check with your own eyes and intuition)

## Contributing

Contributions welcome!

Before you change anything in neurust, do mind that neurust is the lowest layer
between you and the AI, thus only the most foundational changes belong here.
If you need something for your project, it should be implemented on top of what
neurust provides; so don't submit patches for highly specific behaviour!

### Before you start

- Read the module documentation for the area you are touching. It says why the
  code is shaped the way it is.
- Check `CHANGELOG.md` for recent changes.
- If you are changing a port, read `conformance.rs` first. The suite is the
  contract.

### Development loop

```sh
cargo build --workspace
cargo test --workspace
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
```

Run the narrow test first while you iterate, then the workspace before you
finish.

### Style

- Match the surrounding code.
- Comments explain why, not what.
- Keep unsafe operations inside the audited OS interop boundary; document the
  safety argument for each block.
- No `todo!()`, `unimplemented!()` or `dbg!()` in committed code.
- Error messages say what failed, where, and what to do.
- Keep the engine free of product names and product paths. If a string needs
  one, it belongs in the host.

### Tests

- Test behaviour by design, do not obliviously write tests that enforce bad design.
- A guard that checks nothing must not be able to pass. If a test scans files,
  assert that it found files first.
- Doctests count. Examples in crate documentation are compiled and run.
- A port change needs a conformance test, not just an implementation test.

### Commits and reviews

- Keep a commit to one idea.
- Say what changed and why.
- Do not mix a refactor with a behaviour change.
- If you change a contract, update the document or the trait that states it.

## Origins

Neurust grew out of an agentic coding harness. Its core was split into a Rust
SDK so other applications can supply their own identity, configuration,
storage, tools, and sandbox backends. The name combines “neuron” and “Rust.”

## Licence

MIT. See [`LICENSE`](./LICENSE).
