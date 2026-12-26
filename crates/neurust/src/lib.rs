//! Curated application facade for the Neurust SDK.
//!
//! Default HTTP providers are enabled by the `providers` feature. Hosts may
//! disable defaults and implement the `neurust-protocol` provider contract.

pub use neurust_core::{
    Agent, Bus, Catalog, Config, Effect, Error, Identity, ModelRef, Paths, PermissionRequest,
    PermissionRule, Permissions, Reply, Result,
};
#[cfg(feature = "worker")]
pub use neurust_worker as worker;
mod runtime;
pub use neurust_core::{
    agent, bus, catalog, command, config, conformance, credential, error, identity, instructions,
    interaction, log, memory, model, permission, prompt, sandbox, session, skill, tool, vcs,
    workspace,
};
#[cfg(feature = "providers")]
pub use neurust_providers::CompletionClient;
pub use runtime::{
    AgentBuilder, AgentClient, AgentRuntime, ExecutionHandle, ExecutionStatus, RunOptions,
    RunOutcome, RuntimeBuilder,
};

pub mod registry {
    pub use neurust_core::registry::*;
    #[cfg(feature = "providers")]
    pub use neurust_providers::registry::*;
}

pub mod provider {
    pub use neurust_core::provider::*;
    #[cfg(feature = "providers")]
    pub use neurust_providers::provider::{
        build_request, error_body, error_from_status, parse_retry_after, sse_events,
    };

    #[cfg(feature = "providers")]
    pub mod anthropic {
        pub use neurust_providers::provider::anthropic::*;
    }
    #[cfg(feature = "providers")]
    pub mod compat {
        pub use neurust_providers::provider::compat::*;
    }
    #[cfg(feature = "providers")]
    pub mod gemini {
        pub use neurust_providers::provider::gemini::*;
    }
    #[cfg(feature = "providers")]
    pub mod openai {
        pub use neurust_providers::provider::openai::*;
    }
    #[cfg(feature = "providers")]
    pub mod registry {
        pub use neurust_providers::provider::registry::*;
    }
    #[cfg(feature = "providers")]
    pub mod responses {
        pub use neurust_providers::provider::responses::*;
    }
}

#[cfg(feature = "coding-agents")]
pub use neurust_coding_agents as coding_agents;
#[cfg(feature = "mcp")]
pub use neurust_mcp::McpServerConfig;
#[cfg(feature = "mcp")]
pub use neurust_mcp::mcp;
#[cfg(feature = "shell")]
pub use neurust_shell as shell;
#[cfg(feature = "sqlite")]
pub use neurust_store as store;
#[cfg(feature = "sample-tools")]
pub use neurust_tools as tools;
#[cfg(feature = "workspace")]
pub use neurust_workspace as filesystem_workspace;
