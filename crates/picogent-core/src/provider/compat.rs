//! OpenAI-compatible dialect. Only the base URL differs from the OpenAI
//! Chat Completions implementation, so the registry reuses it directly.

pub use super::openai::{map_finish, tool_choice, Request};
