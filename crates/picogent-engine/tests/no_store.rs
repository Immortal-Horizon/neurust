//! The engine depends on no storage.
//!
//! ## Why this needs a test
//!
//! The engine used to name `picogent_store::Store` in its public API, called
//! two dozen methods on it, and read the projected rows out of it directly. A
//! product that wanted its own persistence could not have it: it got Picogent's
//! schema, Picogent's SQL and Picogent's database file, whether it wanted them
//! or not.
//!
//! So the seam is four traits, and the engine names none of the
//! implementation's types. This is the check that the seam is still a seam.
//!
//! ## What it checks
//!
//! Two things, and the second is the one that bites:
//!
//!   * the engine's manifest does not name the store — not even as a
//!     dev-dependency, because a dev-dependency cycle makes Cargo build the
//!     engine twice, so a trait from one copy is not a trait from the other;
//!   * the engine's source does not name the store either.
//!
//! The second matters because a manifest can be honest and the code not: one
//! `use picogent_store::Store;` in a module is enough to put the engine's
//! public types back in the store's hands.

use std::path::{Path, PathBuf};

/// The engine's crate directory.
fn engine_root() -> PathBuf {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("set for tests"));
    assert!(
        manifest_dir.join("Cargo.toml").is_file(),
        "the engine's manifest is not where it should be: {}",
        manifest_dir.display()
    );
    manifest_dir
}

/// Every `.rs` file under a directory.
fn sources(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(current) = stack.pop() {
        for entry in std::fs::read_dir(&current).expect("directory") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().and_then(std::ffi::OsStr::to_str) == Some("rs") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// The manifest must not name the store.
///
/// Not even as a dev-dependency: a cycle is the one Cargo allows, and it
/// builds the engine twice, so a trait from one copy is not a trait from the
/// other and nothing that crosses the boundary type-checks.
#[test]
fn the_manifest_names_no_store() {
    let manifest = std::fs::read_to_string(engine_root().join("Cargo.toml")).expect("manifest");
    let offenders: Vec<&str> =
        manifest.lines().filter(|line| line.contains("picogent-store")).collect();
    assert!(
        offenders.is_empty(),
        "the engine's manifest names the store:\n  {}\n\n\
         The engine's ports are the seam. A store behind them is the point; a \
         store beside them is the coupling this programme exists to undo.",
        offenders.join("\n  ")
    );
}

/// The source must not name the store either.
///
/// A manifest can be honest and the code not: one import is enough to put the
/// engine's public types back in the store's hands.
#[test]
fn the_source_names_no_store() {
    let root = engine_root();
    let mut offenders = Vec::new();
    for file in sources(&root.join("src")) {
        let text = std::fs::read_to_string(&file).expect("source");
        for (number, line) in text.lines().enumerate() {
            let trimmed = line.trim_start();
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.contains("picogent_store") || trimmed.contains("picogent_tools") {
                offenders.push(format!(
                    "{}:{}: {}",
                    file.strip_prefix(&root).unwrap_or(&file).display(),
                    number + 1,
                    trimmed
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the engine's source names the store:\n  {}\n\n\
         The engine persists through four traits. Whatever a caller stores, it \
         stores the engine's types.",
        offenders.join("\n  ")
    );
}

/// The engine must not depend on the toolbox either.
///
/// The toolbox is built on the engine -- it implements the engine's `Tool`
/// trait -- so an engine that depended on it would be a cycle. It did once,
/// because the built-in set was built by the engine's own registry. A host that
/// wants no tools would have got them anyway.
///
/// The engine's dependencies are the ones it can carry on its own.
///
/// A list rather than a check, because the list is the point: these are the
/// crates a consumer of the engine inherits, and `rusqlite` — with its bundled
/// SQLite — is the one that is not there.
#[test]
fn the_dependencies_are_the_portable_ones() {
    let manifest = std::fs::read_to_string(engine_root().join("Cargo.toml")).expect("manifest");
    let dependencies = manifest
        .split("[dependencies]")
        .nth(1)
        .and_then(|section| section.split("\n[").next())
        .unwrap_or_default();

    for forbidden in ["rusqlite", "picogent-store", "picogent-tools", "tokio-postgres", "sqlx"] {
        assert!(
            !dependencies.contains(forbidden),
            "the engine depends on {forbidden}, and a consumer of the engine inherits it"
        );
    }
}
