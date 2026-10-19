//! The documents are findable, and every pointer in the index resolves.
//!
//! ## Why this needs a test
//!
//! A document index maintained by hand is a convention, and conventions drift.
//! This repository's README mentioned `ROADMAP.md` and `CHANGELOG.md` and said
//! nothing about `AUDIT.md`, `FEATURE_PARITY.md` or `GAP_ANALYSIS.md` — three
//! documents a reader would never find, and two of which are the record of
//! what was found and what was done about it.
//!
//! Nothing failed. An index is an assertion about the world that nothing
//! checks, and the fix is to check it.
//!
//! ## What it checks
//!
//!   * every document in the repository root is linked from the README, so a
//!     document that exists cannot be invisible;
//!   * every markdown link in the README resolves, so a renamed or deleted
//!     document cannot leave a dead pointer;
//!   * no document is linked on two index rows, so one document is not indexed
//!     twice and a row cannot be edited in one place and not the other.
//!
//! Both directions matter, and each alone is satisfied by the other half being
//! broken: a check that only counts the index's own links passes on an index
//! that omits half the documents, and a check that only counts the documents
//! passes on an index whose links all point at nothing.
//!
//! ## It also refuses to pass vacuously
//!
//! A README with no links at all is a failure. A guard that checks nothing must
//! not be able to report success.

use std::path::{Path, PathBuf};

/// The repository root: the nearest ancestor with a workspace `Cargo.toml`.
fn workspace_root() -> PathBuf {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("set for tests"));
    let mut path: &Path = &manifest_dir;
    loop {
        let manifest = path.join("Cargo.toml");
        if manifest.is_file()
            && std::fs::read_to_string(&manifest).is_ok_and(|text| text.contains("[workspace]"))
        {
            return path.to_path_buf();
        }
        path = path
            .parent()
            .unwrap_or_else(|| panic!("no workspace root above {}", manifest_dir.display()));
    }
}

/// The markdown links in a document, as `(text, target)`.
fn links(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != '[' {
            i += 1;
            continue;
        }
        // The link text, up to the closing bracket.
        let mut label = String::new();
        let mut j = i + 1;
        while j < bytes.len() && bytes[j] != ']' {
            label.push(bytes[j]);
            j += 1;
        }
        if j + 1 >= bytes.len() || bytes[j] != ']' || bytes[j + 1] != '(' {
            i = j.max(i + 1);
            continue;
        }
        // The target, up to the closing parenthesis.
        let mut target = String::new();
        let mut k = j + 2;
        while k < bytes.len() && bytes[k] != ')' {
            target.push(bytes[k]);
            k += 1;
        }
        out.push((label, target.trim().to_string()));
        i = k.max(i + 1);
    }
    out
}

/// The links that are **index rows** — a link on a list item.
///
/// A document is legitimately linked in prose as well as in the list: "see
/// [`ROADMAP.md`](./ROADMAP.md)" above a list that also has a row for it is a
/// pointer, not a second index row. Counting every link would report it as a
/// duplicate, and a guard that reports correct documents as duplicates gets
/// switched off.
fn index_row_links(text: &str) -> Vec<String> {
    text.lines()
        .filter(|line| {
            let trimmed = line.trim();
            trimmed.starts_with("- ") || trimmed.starts_with("* ")
        })
        .flat_map(|line| links(line))
        .map(|(_, target)| target.split('#').next().unwrap_or("").to_string())
        .collect()
}

#[test]
fn every_document_is_linked_from_the_readme() {
    let root = workspace_root();
    let readme_path = root.join("README.md");
    let readme = std::fs::read_to_string(&readme_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", readme_path.display()));

    let mut documents: Vec<String> = std::fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", root.display()))
        .filter_map(|entry| {
            let name = entry.ok()?.file_name().to_string_lossy().to_string();
            if name.ends_with(".md") && name != "README.md" {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    documents.sort();

    assert!(
        !documents.is_empty(),
        "no documents found to check — a guard that looks at nothing must not report success",
    );

    // On an **index row**, not anywhere in the file. A document named in
    // prose — "this repo's tracker is `ROADMAP.md`" — is mentioned, not
    // indexed, and counting a prose mention as an index entry let a document
    // be removed from the index entirely and the test still passed.
    let rows: Vec<&str> = readme
        .lines()
        .filter(|line| {
            let trimmed = line.trim();
            trimmed.starts_with("- ") || trimmed.starts_with("* ")
        })
        .collect();

    let missing: Vec<&String> = documents
        .iter()
        .filter(|name| !rows.iter().any(|row| row.contains(name.as_str())))
        .collect();
    assert!(
        missing.is_empty(),
        "these documents exist but the README does not link them: {missing:?} — \
         a document nobody can find is not documentation",
    );
}

#[test]
fn every_link_in_the_readme_resolves() {
    let root = workspace_root();
    let readme_path = root.join("README.md");
    let readme = std::fs::read_to_string(&readme_path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", readme_path.display()));

    let targets: Vec<String> = links(&readme).into_iter().map(|(_, t)| t).collect();
    assert!(
        !targets.is_empty(),
        "the README has no links at all, so it cannot be pointing at anything",
    );

    let mut broken = Vec::new();
    for target in targets {
        if target.is_empty() || target.starts_with('#') {
            continue;
        }
        // A URL, not a path.
        if target.contains("://") {
            continue;
        }
        let path = target.split('#').next().unwrap_or("");
        if path.is_empty() {
            continue;
        }
        let resolved = root.join(path.trim_start_matches("./"));
        if !resolved.exists() {
            broken.push(target);
        }
    }
    assert!(
        broken.is_empty(),
        "the README links these, which do not exist: {broken:?} — restore the file or drop the link",
    );
}

#[test]
fn no_document_is_indexed_twice() {
    let root = workspace_root();
    let readme = std::fs::read_to_string(root.join("README.md"))
        .unwrap_or_else(|e| panic!("cannot read README.md: {e}"));

    let row_links = index_row_links(&readme);
    let mut documents: Vec<String> = std::fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", root.display()))
        .filter_map(|entry| {
            let name = entry.ok()?.file_name().to_string_lossy().to_string();
            if name.ends_with(".md") && name != "README.md" {
                Some(name)
            } else {
                None
            }
        })
        .collect();
    documents.sort();

    for document in &documents {
        let count = row_links
            .iter()
            .filter(|target| target.ends_with(document.as_str()))
            .count();
        assert!(
            count <= 1,
            "{document} is linked on {count} index rows — one document, one row, or a row \
             edited in one place and not the other",
        );
    }
}
