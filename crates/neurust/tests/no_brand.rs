//! The SDK does not know its host product's name.
//!
//! ## Why this needs a test
//!
//! Branding-agnostic is a promise, and a promise nothing checks is a wish. The
//! engine once had a `paths` module holding one product's file layout, a
//! `USER_AGENT` constant with one product's name, a container label with the
//! same, and a configuration loader looking for one product's files. Together
//! they meant a second user of the engine got the first user's names.
//!
//! So the check is mechanical: the SDK crates' source is read, their comments are
//! stripped, and anything left that names a product is a failure.
//!
//! ## What counts as a comment
//!
//! Doc comments are allowed. A doc comment that says "a headless `picogent
//! run`" is an example, and an example does not make the code depend on what it
//! names. A string literal does: `format!("picogent-{}", id)` is the engine
//! calling itself something, and that is what this test looks for.
//!
//! ## Where it looks
//!
//! Every implementation crate under this SDK workspace is included, including
//! the default store and optional coding-agent profiles. Product configuration
//! and UI code belong in the embedding host.

use std::path::{Path, PathBuf};

/// Product names SDK implementation code must not use.
const PRODUCTS: &[&str] = &["picogent", "zij"];

/// Source directories for every implementation crate in the SDK workspace.
fn sdk_src_dirs() -> Vec<PathBuf> {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("set for tests"));
    let mut path: &Path = &manifest_dir;
    loop {
        let crates = path.join("crates");
        if crates.join("neurust").join("Cargo.toml").is_file() {
            let mut dirs = std::fs::read_dir(&crates)
                .expect("SDK crate directory")
                .filter_map(std::result::Result::ok)
                .map(|entry| entry.path().join("src"))
                .filter(|dir| dir.is_dir())
                .collect::<Vec<_>>();
            dirs.sort();
            assert!(!dirs.is_empty(), "no SDK source directories found under {}", crates.display());
            return dirs;
        }
        path = path.parent().unwrap_or_else(|| panic!("no SDK workspace above {manifest_dir:?}"));
    }
}

/// Every `.rs` file under the SDK's source directories.
fn sources(dirs: &[PathBuf]) -> Vec<(PathBuf, PathBuf)> {
    let mut found = Vec::new();
    for root in dirs {
        let mut stack = vec![root.to_path_buf()];
        while let Some(current) = stack.pop() {
            for entry in std::fs::read_dir(&current).expect("directory") {
                let path = entry.expect("entry").path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().and_then(std::ffi::OsStr::to_str) == Some("rs") {
                    found.push((root.clone(), path));
                }
            }
        }
    }
    found.sort_by(|left, right| left.1.cmp(&right.1));
    found
}

/// The file's contents with its comments removed.
///
/// Comments are stripped by replacing each comment with spaces, so that the
/// line and column of what is left still point at the original text and the
/// failure message can name a place.
fn without_comments(source: &str) -> String {
    let bytes: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len());
    let mut index = 0;
    let mut in_string = false;
    let mut in_char = false;
    let mut in_raw_string = false;
    let mut raw_hashes = 0usize;

    while index < bytes.len() {
        let ch = bytes[index];
        let next = bytes.get(index + 1).copied();

        if in_string {
            out.push(ch);
            if ch == '\\' {
                if let Some(escaped) = next {
                    out.push(escaped);
                    index += 2;
                    continue;
                }
            } else if ch == '"' {
                in_string = false;
            }
            index += 1;
            continue;
        }
        if in_char {
            out.push(ch);
            if ch == '\\' {
                if let Some(escaped) = next {
                    out.push(escaped);
                    index += 2;
                    continue;
                }
            } else if ch == '\'' {
                in_char = false;
            }
            index += 1;
            continue;
        }
        if in_raw_string {
            out.push(ch);
            if ch == '"' {
                let closing = format!("\"{}", "#".repeat(raw_hashes));
                let tail: String = bytes[index + 1..].iter().take(closing.len()).collect();
                if tail == closing {
                    out.push_str(&tail);
                    index += 1 + closing.len();
                    in_raw_string = false;
                    continue;
                }
            }
            index += 1;
            continue;
        }

        if ch == '"' {
            // A raw string is a quote followed by hashes.
            let mut hashes = 0;
            while bytes.get(index + 1 + hashes) == Some(&'#') {
                hashes += 1;
            }
            if hashes > 0 {
                in_raw_string = true;
                raw_hashes = hashes;
                out.push(ch);
                for _ in 0..hashes {
                    out.push('#');
                }
                index += 1 + hashes;
                continue;
            }
            in_string = true;
            out.push(ch);
            index += 1;
            continue;
        }
        if ch == '\'' {
            in_char = true;
            out.push(ch);
            index += 1;
            continue;
        }
        if ch == '/' && next == Some('/') {
            while index < bytes.len() && bytes[index] != '\n' {
                out.push(' ');
                index += 1;
            }
            continue;
        }
        if ch == '/' && next == Some('*') {
            let mut depth = 0;
            while index < bytes.len() {
                if bytes[index] == '/' && bytes.get(index + 1) == Some(&'*') {
                    depth += 1;
                    out.push(' ');
                    out.push(' ');
                    index += 2;
                    continue;
                }
                if bytes[index] == '*' && bytes.get(index + 1) == Some(&'/') {
                    depth -= 1;
                    out.push(' ');
                    out.push(' ');
                    index += 2;
                    if depth == 0 {
                        break;
                    }
                    continue;
                }
                out.push(if bytes[index] == '\n' { '\n' } else { ' ' });
                index += 1;
            }
            continue;
        }
        out.push(ch);
        index += 1;
    }
    out
}

/// No SDK implementation crate may name a host product in its code.
///
/// The check is on the code, not on the comments: a doc comment may use a
/// product's name as an example, but a string literal may not, because a
/// string literal is what the engine says at runtime.
#[test]
fn sdk_implementation_does_not_name_a_product() {
    let files = sources(&sdk_src_dirs());
    assert!(!files.is_empty(), "no source files found in the SDK workspace");

    let mut offenders = Vec::new();
    for (root, file) in files {
        let source = std::fs::read_to_string(&file).expect("source");
        let stripped = without_comments(&source);
        for (number, line) in stripped.lines().enumerate() {
            // Crate identifiers describe SDK dependencies and are not product
            // names, so remove them before checking executable strings.
            let line = line.replace("neurust_store::", "").replace("neurust::", "").to_lowercase();
            if PRODUCTS.iter().any(|product| line.contains(product)) {
                offenders.push(format!(
                    "{}:{}: {}",
                    file.strip_prefix(&root).unwrap_or(&file).display(),
                    number + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the Neurust SDK names a product, which it must not:\n  {}\n\n\
         An SDK that names itself cannot be used unchanged by another host. The host \
         says who it is; the engine asks.",
        offenders.join("\n  ")
    );
}

/// The SDK must not read a product's file layout either.
///
/// The names of the configuration files and of the directories they live in
/// are the host's. A literal in the engine that says `picogent.toml` is the
/// same mistake as a literal that says `picogent`, and the test above catches
/// it. This one says so explicitly, so the failure names the reason.
#[test]
fn sdk_names_no_product_files_on_disk() {
    let dirs = sdk_src_dirs();
    let mut offenders = Vec::new();
    for (root, file) in sources(&dirs) {
        let source = std::fs::read_to_string(&file).expect("source");
        for (number, line) in without_comments(&source).lines().enumerate() {
            if line.contains("PICOGENT_") {
                offenders.push(format!(
                    "{}:{}: {}",
                    file.strip_prefix(&root).unwrap_or(&file).display(),
                    number + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the Neurust SDK reads a product's environment variables:\n  {}",
        offenders.join("\n  ")
    );
}
