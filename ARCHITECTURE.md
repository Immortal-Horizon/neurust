# Architecture guide

This file is a short entry point. The maintained architecture guide, including
crate boundaries, runtime semantics, capabilities, persistence, and known
limitations, lives on the [documentation website](docs/guide/architecture.html).

Neurust follows one central rule: **contracts should be cheaper to depend on
than implementations; implementations should be independently selectable; and
the engine should orchestrate capabilities without assuming an environment.**

```text
Application host
  ├── neurust (optional facade)
  ├── neurust-core ── neurust-protocol
  ├── neurust-providers ── neurust-protocol
  ├── neurust-store ── core persistence ports
  ├── neurust-workspace ── core workspace-context contract
  ├── neurust-mcp / neurust-shell ── core tool and lifecycle contracts
  └── host-owned tools, policy, identity, sandbox, and product lifecycle
```

Start with the [mental model](docs/guide/architecture.html), then follow the
[quickstart](docs/guide/index.html) and the relevant integration guides.
