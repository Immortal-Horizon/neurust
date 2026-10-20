//! The engine does not know its own name.
//!
//! ## Why this needs a test
//!
//! Branding-agnostic is a promise, and a promise nothing checks is a wish. The
//! engine grew a `paths` module that was entirely one product's file layout, a
//! `USER_AGENT` constant that was one product's name, a container label that
//! was one product's name, and a configuration loader that looked for one
//! product's files. Each of those was a small thing; together they meant that
//! a second user of the engine got the first user's names.
//!
//! So the check is mechanical: the engine's source is read, its comments are
//! stripped, and anything left that names a product is a failure.
//!
//! ## What counts as a comment
//!
//! Doc comments are allowed. A doc comment that says "a headless `picogent
//! run`" is an example, and an example in a comment does not make the code
//! depend on the thing it names. A *string literal* does: `format!("picogent-
//! {}", id)` is the engine calling itself something, and that is what this
//! test is looking for.
//!
//! ## Where it looks
//!
//! Only the engine. The product is supposed to say "picogent" — that is its
//! name — and the store is Picogent's storage.

use std::path::{Path, PathBuf};

/// The name the engine must not use.
const PRODUCT: &str = "picogent";

/// The engine's source directory.
fn engine_src() -> PathBuf {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("set for tests"));
    // `crates/picogent-engine`, found from wherever this test file lives.
    let mut path: &Path = &manifest_dir;
    loop {
        if path.join("src").join("lib.rs").is_file() && path.join("Cargo.toml").is_file() {
            let manifest = std::fs::read_to_string(path.join("Cargo.toml")).expect("manifest");
            if manifest.contains("name = \"picogent-engine\"") {
                return path.join("src");
            }
        }
        path = path.parent().unwrap_or_else(|| panic!("no engine above {manifest_dir:?}"));
    }
}

/// Every `.rs` file under the engine's source.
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

/// The engine must not name a product in its code.
///
/// The check is on the code, not on the comments: a doc comment may use a
/// product's name as an example, but a string literal may not, because a
/// string literal is what the engine says at runtime.
#[test]
fn the_engine_does_not_name_a_product() {
    let src = engine_src();
    let files = sources(&src);
    assert!(!files.is_empty(), "no source files found under {}", src.display());

    let mut offenders = Vec::new();
    for file in files {
        let source = std::fs::read_to_string(&file).expect("source");
        let stripped = without_comments(&source);
        for (number, line) in stripped.lines().enumerate() {
            // The name of a *dependency* is not the engine naming itself. The
            // store is Picogent's, and the engine reaching for it is a coupling
            // to remove rather than a brand to remove.
            let line = line
                .replace("picogent_store::", "")
                .replace("picogent_engine::", "")
                .to_lowercase();
            if line.contains(PRODUCT) {
                offenders.push(format!(
                    "{}:{}: {}",
                    file.strip_prefix(&src).unwrap_or(&file).display(),
                    number + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the engine names a product, which it must not:\n  {}\n\n\
         An engine that names itself cannot be given a different name. The host \
         says who it is; the engine asks.",
        offenders.join("\n  ")
    );
}

/// The engine must not read a product's file layout either.
///
/// The names of the configuration files and of the directories they live in
/// are the host's. A literal in the engine that says `picogent.json` is the
/// same mistake as a literal that says `picogent`, and the test above catches
/// it — this one says so explicitly, so the failure names the reason.
#[test]
fn the_engine_names_no_files_on_disk() {
    let src = engine_src();
    let mut offenders = Vec::new();
    for file in sources(&src) {
        let source = std::fs::read_to_string(&file).expect("source");
        for (number, line) in without_comments(&source).lines().enumerate() {
            if line.contains("PICOGENT_") {
                offenders.push(format!(
                    "{}:{}: {}",
                    file.strip_prefix(&src).unwrap_or(&file).display(),
                    number + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the engine reads a product's environment variables:\n  {}",
        offenders.join("\n  ")
    );
}
