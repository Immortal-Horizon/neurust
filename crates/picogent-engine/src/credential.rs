//! Credentials that do not have to live in a config file.
//!
//! ## The problem this solves, concretely
//!
//! A hosted search or fetch server needs an API key. Our MCP config takes
//! headers, and a header is a string, so the only way to supply one is to write
//! it out:
//!
//! ```toml
//! [mcp.tavily]
//! url = "https://mcp.tavily.com/mcp"
//! headers = { Authorization = "Bearer tvly-REALSECRET" }
//! ```
//!
//! That is an API key in a plaintext file on disk, in a file people commit and
//! paste into bug reports. And the obvious alternative does not work either:
//! `headers = { Authorization = "Bearer $EXA_API_KEY" }` sends the literal
//! twelve characters `$EXA_API_KEY`, because nothing expands it.
//!
//! So a user who wants a hosted MCP server has to choose between leaking a
//! secret and not having the feature. Expanding `${VAR}` in credential-bearing
//! fields is what makes the second option real.
//!
//! ## Scoped on purpose
//!
//! Expansion is **not** applied to config in general. A prompt containing `$` in
//! a skill file or a shell snippet would be mangled, and a user who writes
//! `${not_a_var}` in an instruction would get an empty string where they meant
//! literal text. The only caller today is [`build_headers`], and every new caller
//! has to be a field that actually holds a secret.
//!
//! ## A missing variable is a named error, not an empty header
//!
//! A `${VAR}` that is not set has to stop the server starting. Expanding it to
//! nothing sends `Authorization: Bearer ` — a request that looks
//! authenticated and authenticates nothing, and the provider answers 401 for a
//! reason nobody can see.
//!
//! ## Why there is no `Credential` type
//!
//! An earlier draft had `enum Credential { Env(String), Key(String) }` with a
//! `resolve` method, so a config could write `{ env = "EXA_API_KEY" }` instead
//! of a string. It was cut. Nothing reads it: the one credential-bearing field
//! in the config is already a `HashMap<String, String>`, and a second way to
//! say the same thing that no provider resolves is a type to keep in sync with
//! one that is used. When a provider that needs a structured key exists, it
//! brings the field with it — and the rule is that a new API with no callers is
//! not a feature (`AUDIT.md` §1.8).

/// What went wrong resolving one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unresolved {
    /// What was being filled in, for the message.
    pub what: String,
    /// The variable that was missing, when that is what happened.
    pub variable: Option<String>,
}

impl std::fmt::Display for Unresolved {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.variable {
            Some(variable) => write!(
                formatter,
                "{what} refers to ${variable}, which is not set in the environment",
                what = self.what,
                variable = variable
            ),
            None => write!(formatter, "{} has no value", self.what),
        }
    }
}

/// Expands `${NAME}` in a credential-bearing string.
///
/// **Braces are required.** `$NAME` without them is left alone, because a
/// config file is not a shell and `a$b` in a header is far more likely to be a
/// literal than a reference to a variable called `b`. An explicit `${...}` is
/// unambiguous, and a secret in a config file is worth being unambiguous about.
///
/// `$$` is an escaped dollar. Returns `Err(Some(name))` when a referenced
/// variable is not set, so the caller can name it rather than sending an empty
/// header.
///
/// # Errors
///
/// Returns `Err(Some(name))` naming the variable that is not set, so
/// the caller can say which one rather than send an empty header.
pub fn expand(value: &str) -> Result<String, Option<String>> {
    expand_with(value, |name| std::env::var(name).ok())
}

/// The expansion, against a lookup the caller supplies.
///
/// The indirection is for testing: `std::env::set_var` is `unsafe` in edition
/// 2024 and mutating the environment from parallel tests is a race between
/// them. Neither is a price worth paying to check that `${A}/${B}` becomes
/// `one/two`.
///
/// # Errors
///
/// Returns `Err(Some(name))` naming the variable the lookup did not resolve.
pub fn expand_with(
    value: &str,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<String, Option<String>> {
    if !value.contains('$') {
        return Ok(value.to_string());
    }
    let mut out = String::with_capacity(value.len());
    let bytes = value.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] != b'$' {
            let width = utf8_width(bytes[at]);
            let end = (at + width).min(bytes.len());
            out.push_str(&value[at..end]);
            at = end;
            continue;
        }
        if bytes.get(at + 1) == Some(&b'$') {
            out.push('$');
            at += 2;
            continue;
        }
        if bytes.get(at + 1) != Some(&b'{') {
            // A bare `$`. Left exactly as it is.
            out.push('$');
            at += 1;
            continue;
        }
        let start = at + 2;
        let mut end = start;
        while end < bytes.len() && (bytes[end] == b'_' || bytes[end].is_ascii_alphanumeric()) {
            end += 1;
        }
        if end == start || bytes.get(end) != Some(&b'}') {
            // An empty `${}` or an unclosed `${`. Left alone rather than guessed.
            out.push('$');
            at += 1;
            continue;
        }
        let name = &value[start..end];
        match lookup(name) {
            Some(replacement) if !replacement.is_empty() => out.push_str(&replacement),
            _ => return Err(Some(name.to_string())),
        }
        at = end + 1;
    }
    Ok(out)
}

/// Expands a set of header values, naming the header when one of them cannot be.
///
/// All or nothing. A half-expanded header set is worse than a refused one: the
/// request goes out carrying an `Authorization: Bearer ` that looks like a
/// credential and authenticates nothing, and the provider answers 401 for a
/// reason nobody can see.
///
/// # Errors
///
/// Returns an error naming the header and the variable when one of them refers
/// to a variable the lookup does not resolve.
pub fn build_headers(
    headers: &std::collections::HashMap<String, String>,
    lookup: impl Fn(&str) -> Option<String>,
) -> Result<std::collections::HashMap<String, String>, Unresolved> {
    let mut out = std::collections::HashMap::with_capacity(headers.len());
    for (key, value) in headers {
        match expand_with(value, &lookup) {
            Ok(expanded) => {
                out.insert(key.clone(), expanded);
            }
            Err(Some(variable)) => {
                return Err(Unresolved {
                    what: format!("the `{key}` header"),
                    variable: Some(variable),
                });
            }
            Err(None) => {
                out.insert(key.clone(), value.clone());
            }
        }
    }
    Ok(out)
}

/// How many bytes the UTF-8 character starting with `first` occupies.
fn utf8_width(first: u8) -> usize {
    match first {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A fixed environment, so the tests neither mutate the real one nor depend
    /// on what the developer happens to export.
    fn expand_in(value: &str, pairs: &[(&str, &str)]) -> Result<String, Option<String>> {
        let map: HashMap<String, String> =
            pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        expand_with(value, move |name: &str| map.get(name).cloned())
    }

    /// The whole reason this module exists: a key in a header without a
    /// plaintext key in a file.
    #[test]
    fn a_braced_variable_is_replaced() {
        let pairs = [("PICO_TEST_KEY", "secret-value")];
        assert_eq!(
            expand_in("Bearer ${PICO_TEST_KEY}", &pairs).expect("expand"),
            "Bearer secret-value"
        );
    }

    /// Braces are required. A config file is not a shell, and `a$b` in a header
    /// is much more likely to be literal than a reference to `b`.
    #[test]
    fn an_unbraced_dollar_is_left_alone() {
        let pairs = [("b", "SHOULD-NOT-APPEAR")];
        assert_eq!(expand_in("a$b", &pairs).expect("no reference"), "a$b");
    }

    /// An empty header is a request that looks authenticated and is not.
    #[test]
    fn a_missing_variable_is_named_rather_than_sent_empty() {
        let failure = expand_in("Bearer ${PICO_TEST_ABSENT}", &[]).expect_err("should not expand");
        assert_eq!(failure.as_deref(), Some("PICO_TEST_ABSENT"));
    }

    /// A variable that is set but empty is the same as unset, and is what a
    /// shell produces for `FOO= command`.
    #[test]
    fn an_empty_variable_counts_as_missing() {
        assert!(
            expand_in("${PICO_TEST_EMPTY}", &[("PICO_TEST_EMPTY", "")]).is_err(),
            "an empty variable produced an empty header"
        );
    }

    #[test]
    fn a_value_without_a_reference_is_untouched() {
        for value in ["Bearer tvly-literal", "text/plain", "a$b", "100% $", "${}", "${unclosed"] {
            assert_eq!(expand_in(value, &[]).expect("no reference"), value, "{value} was altered");
        }
    }

    #[test]
    fn a_double_dollar_is_a_literal_dollar() {
        let pairs = [("PICO_TEST_KEY", "v")];
        assert_eq!(expand_in("$$PICO_TEST_KEY", &pairs).expect("expand"), "$PICO_TEST_KEY");
        assert_eq!(expand_in("cost: $$5", &pairs).expect("expand"), "cost: $5");
    }

    #[test]
    fn several_references_in_one_value_all_resolve() {
        let pairs = [("PICO_TEST_A", "one"), ("PICO_TEST_B", "two")];
        assert_eq!(expand_in("${PICO_TEST_A}/${PICO_TEST_B}", &pairs).expect("expand"), "one/two");
    }

    /// One missing reference fails the whole value. Sending half a credential
    /// is worse than sending none.
    #[test]
    fn one_missing_reference_fails_the_whole_value() {
        let pairs = [("PICO_TEST_A", "one")];
        assert!(expand_in("${PICO_TEST_A}/${PICO_TEST_B}", &pairs).is_err());
    }

    /// The message has to be enough to fix the config without reading the
    /// source: which header, and which variable.
    #[test]
    fn a_missing_variable_names_the_header_and_the_variable() {
        let headers =
            HashMap::from([("Authorization".to_string(), "Bearer ${PICO_TEST_GONE}".to_string())]);
        let message = build_headers(&headers, |_| None)
            .expect_err("a literal key was going to be sent")
            .to_string();
        assert!(message.contains("Authorization"), "{message}");
        assert!(message.contains("PICO_TEST_GONE"), "{message}");
        assert!(message.contains("not set"), "{message}");
    }

    /// A variable that is set but empty is what a shell produces for
    /// `FOO= command`, and expanding it yields the same empty header as an unset
    /// one.
    #[test]
    fn a_variable_set_to_nothing_is_a_missing_variable() {
        let headers = HashMap::from([("Authorization".to_string(), "Bearer ${A}".to_string())]);
        assert!(build_headers(&headers, |_| Some(String::new())).is_err());
    }

    /// Half a credential is worse than none: the request goes out carrying
    /// `Authorization: Bearer `, which looks authenticated and authenticates
    /// nothing.
    #[test]
    fn a_header_set_is_expanded_or_refused_as_a_whole() {
        let headers = HashMap::from([
            ("Authorization".to_string(), "Bearer ${A}".to_string()),
            ("X-Org".to_string(), "${B}".to_string()),
        ]);
        let failure = build_headers(&headers, |name| (name == "A").then(|| "secret".to_string()))
            .expect_err("one of two references was missing");
        assert!(failure.to_string().contains("X-Org"), "{failure}");
    }

    #[test]
    fn a_whole_header_set_expands() {
        let headers = HashMap::from([
            ("Authorization".to_string(), "Bearer ${A}".to_string()),
            ("X-Literal".to_string(), "no dollars here".to_string()),
        ]);
        let built = build_headers(&headers, |name| (name == "A").then(|| "secret".to_string()))
            .expect("both references resolved");
        assert_eq!(built["Authorization"], "Bearer secret");
        assert_eq!(built["X-Literal"], "no dollars here");
    }
}
