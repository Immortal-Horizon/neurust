# neurust-coding-agents

Optional reusable coding roles for Neurust hosts. The crate exports ordinary
`AgentConfig` values; it does not alter Neurust core behavior, choose tools, or
make host-specific assumptions about persistence, permissions outside the
agent rules, or sandboxing.

```rust
use neurust::config::Config;

let mut config = Config::default();
neurust_coding_agents::install(&mut config);
```

This adds `coding` and `planning` primary agents and a `review` subagent. The
planning and review profiles deny common stateful toolbox actions; they are
not a complete read-only boundary when the host adds custom tools. It selects
`coding` and `review` as defaults only when the host has not already selected
defaults. Existing entries are preserved, so a host can
override or disable any profile through its normal configuration flow.

For custom integration, call `profiles()` and modify the returned
`AgentConfig` values before adding them to `Config.agent`. These roles are
starting prompts, not a security boundary: hosts must still configure Neurust
permissions and use an appropriate tool executor or sandbox backend.
