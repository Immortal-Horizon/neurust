//! Filesystem helpers that are not about any particular host's layout.
//!
//! The engine used to have a `paths` module that was entirely one product's
//! file layout — `~/.config/picogent` and friends. That is the host's business
//! now, and what the engine needs from the filesystem is smaller than that.

use std::path::Path;

/// Creates a directory and every missing parent.
pub fn ensure(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path)
}

/// Creates the directory a path's parent names.
///
/// A path with no parent — a bare name — is left alone rather than treated as
/// an error: there is nothing to create.
pub fn ensure_parent(path: &Path) -> std::io::Result<()> {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => std::fs::create_dir_all(parent),
        _ => Ok(()),
    }
}
