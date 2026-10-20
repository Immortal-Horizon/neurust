//! Picogent's built-in tools.
//!
//! ## What this is
//!
//! The toolbox: `read`, `write`, `edit`, `patch`, `glob`, `grep`, `shell`,
//! `webfetch`, `browser`, `sandbox`, `websearch`, `skill`, `question` and
//! `task` — and the search machinery `websearch` needs.
//!
//! ## Why it is a separate crate
//!
//! The engine knows the *protocol*: the `Tool` trait, the context a tool runs
//! in, the configuration the host wrote, the permission that gates a call. It
//! does not know which tools exist, and it does not need to.
//!
//! So a host that wants a filesystem and a shell takes this crate. A host that
//! wants an agent that talks to its own service does not, and gets an engine
//! with no tools in it at all — and no `read` in its dependency tree, and
//! nothing in it that can touch the disk.
//!
//! The engine does not depend on this crate. That is the point of the
//! direction: the toolbox is built on the engine, never the other way round.
//!
//! ## Example
//!
//! ```
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! use picogent_engine::config::Config;
//! use picogent_engine::identity::Identity;
//! use picogent_tools::toolbox;
//!
//! let config = Config::default();
//! let identity = Identity::anonymous();
//!
//! let tools = toolbox::from_config(&config, &identity);
//! let names = tools.scope().names();
//!
//! assert!(names.contains(&"read"));
//! assert!(names.contains(&"edit"));
//! assert!(names.contains(&"shell"));
//! # Ok(())
//! # }
//! ```

pub mod search;
pub mod tool;
pub mod toolbox;
pub mod util;

pub use toolbox::{
    builtin, builtin_with_consent, builtin_with_search, from_config, from_config_with_consent,
};
