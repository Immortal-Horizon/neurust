//! Server configuration owned by the optional MCP integration.

use neurust_core::tool::NetworkDestination;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub const DEFAULT_MCP_MEMORY_BYTES: u64 = 512 * 1024 * 1024;
pub const DEFAULT_MCP_PROCESS_COUNT: u32 = 16;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct McpServerConfig {
    pub server_url: Option<String>,
    pub oauth_client_metadata_url: Option<String>,
    pub oauth_enabled: bool,
    pub command: Option<Vec<String>>,
    pub cwd: Option<String>,
    pub environment: HashMap<String, String>,
    pub headers: HashMap<String, String>,
    pub memory_bytes: Option<u64>,
    pub process_count: Option<u32>,
    pub allow_hardlink_writes: bool,
    pub tool_egress: HashMap<String, Vec<NetworkDestination>>,
    pub disabled: bool,
    pub enabled: Option<bool>,
    pub timeout_ms: Option<u64>,
    pub r#type: Option<String>,
}

impl McpServerConfig {
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled == Some(true) && !self.disabled
    }
}
