//! Minimal JSONC support: strips `//` line comments and `/* */` block comments
//! outside of string literals, then hands the result to serde_json. Also
//! accepts a leading UTF-8 BOM.

use serde::de::DeserializeOwned;
use std::path::Path;

#[must_use]
pub fn strip_comments(input: &str) -> String {
    let input = input.strip_prefix('\u{feff}').unwrap_or(input);
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars().peekable();

    while let Some(current) = chars.next() {
        if current == '"' {
            out.push(current);
            let mut escaped = false;
            while let Some(&inner) = chars.peek() {
                out.push(inner);
                chars.next();
                if escaped {
                    escaped = false;
                    continue;
                }
                match inner {
                    '\\' => escaped = true,
                    '"' => break,
                    _ => {}
                }
            }
            continue;
        }

        if current == '/' {
            match chars.peek() {
                Some('/') => {
                    while let Some(&inner) = chars.peek() {
                        if inner == '\n' {
                            break;
                        }
                        chars.next();
                    }
                    continue;
                }
                Some('*') => {
                    chars.next();
                    let mut previous = ' ';
                    let mut spanned_lines = false;
                    for inner in chars.by_ref() {
                        if inner == '\n' {
                            spanned_lines = true;
                        }
                        if previous == '*' && inner == '/' {
                            break;
                        }
                        previous = inner;
                    }
                    if spanned_lines {
                        out.push('\n');
                    }
                    continue;
                }
                _ => {}
            }
        }

        out.push(current);
    }
    out
}

/// Parses JSON with comments and trailing commas.
///
/// # Errors
///
/// Returns [`crate::error::Error::Json`] if the text is not valid JSON.
pub fn from_str<T: DeserializeOwned>(text: &str) -> Result<T, serde_json::Error> {
    serde_json::from_str(&strip_comments(text))
}

/// Parses JSON with comments and trailing commas from bytes.
///
/// # Errors
///
/// Returns [`crate::error::Error::Json`] if the bytes are not valid JSON.
pub fn from_slice<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, serde_json::Error> {
    match std::str::from_utf8(bytes) {
        Ok(text) => from_str(text),
        Err(_) => serde_json::from_slice(bytes),
    }
}

/// Reads a file and parses it as JSON with comments.
///
/// # Errors
///
/// Returns [`crate::error::Error::Io`] if the file could not be read,
/// and [`crate::error::Error::Json`] if it is not valid JSON.
pub fn read_to_value(path: impl AsRef<Path>) -> Result<serde_json::Value, Error> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .map_err(|source| Error::Read { path: path.to_path_buf(), source })?;
    from_str(&text).map_err(|source| Error::Parse { path: path.to_path_buf(), source })
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("failed to read {path}: {source}")]
    Read { path: std::path::PathBuf, source: std::io::Error },
    #[error("failed to parse {path}: {source}")]
    Parse { path: std::path::PathBuf, source: serde_json::Error },
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn strips_line_and_block_comments() {
        let input = r#"{
            // line comment
            "a": 1, /* block
            comment */ "b": "http://example.com"
        }"#;
        let value: serde_json::Value = from_str(input).unwrap();
        assert_eq!(value, json!({"a": 1, "b": "http://example.com"}));
    }

    #[test]
    fn keeps_comment_markers_inside_strings() {
        let value: serde_json::Value = from_str(r#"{"a": "/* not a comment */ // nope"}"#).unwrap();
        assert_eq!(value["a"], "/* not a comment */ // nope");
    }

    #[test]
    fn tolerates_bom_and_unicode() {
        let value: serde_json::Value = from_str("\u{feff}{\"a\":\"héllo →\"}").unwrap();
        assert_eq!(value["a"], "héllo →");
    }

    #[test]
    fn reports_errors_with_path() {
        let err = read_to_value("Cargo.toml").unwrap_err();
        assert!(err.to_string().contains("Cargo.toml"));
    }
}
