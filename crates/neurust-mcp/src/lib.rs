//! Optional MCP client integration. Register its discovered tools with a
//! Neurust tool registry; the engine does not start MCP servers itself.

pub mod config;
pub mod mcp;

pub use config::{DEFAULT_MCP_MEMORY_BYTES, DEFAULT_MCP_PROCESS_COUNT, McpServerConfig};
