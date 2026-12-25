//! Filesystem helpers that are not about any particular host's layout: the
//! layout is the host's business, and what the engine needs from the filesystem
//! is small.

use std::path::Path;

/// Creates a directory and every missing parent.
pub(crate) fn ensure(path: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(path)
}
