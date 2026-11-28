# neurust

Building blocks for a Rust AI application. neurust supplies the agent loop, the
provider dialects, a tool protocol with a built-in toolbox, and a store behind
ports. The host supplies an identity, a workspace, and the tools it wants.

## The crates

| Crate | What it carries |
|---|---|
| `neurust` | The engine: the turn loop, sessions and subagents, provider dialects (Anthropic, OpenAI-compatible, Gemini), permissions and interaction, MCP, skills, the event vocabulary, and the four durability ports. |
| `neurust-tools` | The optional toolbox: `read`, `write`, `edit`, `patch`, `glob`, `grep`, `shell`, `webfetch`, `browser`, `sandbox`, `websearch`, `skill`, `question` and `task`, with the search machinery `websearch` needs. |
| `neurust-store` | The SQLite implementation of the engine's ports, and the conformance suite that says what any implementation owes. |

The engine depends on neither of the other two. A host that wants an agent
talking to its own service takes `neurust` alone, and gets no `rusqlite` in its
dependency tree and no tool that can touch the disk.

## Identity

The engine does not know its own name. The host tells it the name, the version
and the paths it may use, so two hosts in one process share nothing and neither
inherits the other's files. That is what lets one engine sit under two
products without either product's name leaking into the other's output.

## Durability is four traits

The engine names an event log, a read model, a prompt queue and a small
key/value state, and it names none of the implementation's types. A host that
wants its own storage implements the log and keeps its own database. A host
that wants no storage at all runs a turn with nothing on disk.

`neurust-store` is the reference implementation, and its conformance suite is
the contract an implementation has to pass. The engine's own tests use the
in-memory implementation it carries, so the ports are exercised with no SQLite
in the process.

## Getting started

- The crate is published as `neurust`. Until the first release, depend on it by
  git: `neurust = { git = "https://github.com/SurenaSKQ/neurust" }`.
- Every crate carries runnable examples in its documentation. `cargo doc --open`
  builds them and `cargo test` checks them.
- The engine's crate docs walk the whole of what a host provides: an identity,
  the four ports, a tool set, and a workspace.

## History

The three crates were `picogent-engine`, `picogent-tools` and
`picogent-store` inside the [Picogent](https://github.com/SurenaSKQ/picogent)
repository. They were extracted with their commits intact, so `git blame` on any
line still reaches the commit that wrote it.

## License

MIT. See [`LICENSE`](./LICENSE).
