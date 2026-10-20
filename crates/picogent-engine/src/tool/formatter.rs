//! Running the project's own formatter on a file the agent just changed.
//!
//! ## Why this exists
//!
//! An agent that writes Go or Rust produces files that fail the project's own
//! checks, and the next turn spends its whole budget fixing formatting it could
//! have had fixed for free. The reference runs a formatter after `write`, `edit`
//! and `patch` and re-reads the result. We did not, and nothing else in the
//! codebase covers it.
//!
//! ## Detection is the fiddly part, and is deliberately shallow
//!
//! The reference ships 26 built-ins, each with a rule — `.clang-format` must
//! exist before `clang-format` runs, `prettier` must be a dependency in a
//! `package.json`, `ruff` needs a `pyproject.toml` that mentions it. Those rules
//! encode what each tool does when it is the wrong one for the project, which is
//! the part that matters and cannot be guessed.
//!
//! What is here is the part that is not guesswork: a formatter runs when it is
//! *configured*, or when it is *asked for by name* and is on PATH. Adding a
//! built-in with its detection rule is a table entry plus its extensions, and the
//! table is the extension point — not a chain of `if` statements.
//!
//! A wrong guess here is worse than no formatter: it reformats a file with
//! somebody else's rules and the diff becomes noise.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// A formatter the configuration can turn on, off, or replace.
///
/// `command` replaces the built-in's detection *and* its arguments entirely,
/// which is the escape hatch: a project with an unusual toolchain can say exactly
/// what to run rather than being second-guessed.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct Entry {
    pub disabled: bool,
    /// The command line. `$FILE` is replaced with the path being formatted.
    pub command: Option<Vec<String>>,
    /// Extra environment for the formatter.
    pub environment: std::collections::HashMap<String, String>,
    /// Extensions this formatter claims, overriding the built-in's.
    pub extensions: Option<Vec<String>>,
}

/// `formatter = true` runs every built-in; a map configures them by name.
/// `formatter = true` runs the built-ins; a map configures them by name.
///
/// The bool is carried rather than being a unit variant because serde's untagged
/// enums match a unit variant against `null` and nothing else — `formatter = true`
/// would not deserialise, and the key would parse in nobody's config file and be
/// reported as unrecognised in everybody's.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Config {
    /// No key at all.
    #[default]
    Disabled,
    /// `formatter = true` or `formatter = false`.
    ///
    /// `false` is kept distinct from `Disabled` so that writing a configuration
    /// back out does not silently turn an explicit `false` into an absent key —
    /// which reads to the next person as "never decided" rather than "decided no".
    Enabled(bool),
    Named(std::collections::BTreeMap<String, Entry>),
}

impl Config {
    /// Whether nothing at all is configured to run.
    #[must_use]
    pub fn is_off(&self) -> bool {
        match self {
            Config::Disabled => true,
            Config::Enabled(on) => !on,
            Config::Named(_) => false,
        }
    }

    /// Whether this formatter is on at all.
    fn enabled(&self, name: &str) -> bool {
        match self {
            Config::Disabled | Config::Enabled(false) => false,
            Config::Enabled(true) => true,
            Config::Named(map) => !map.get(name).is_some_and(|entry| entry.disabled),
        }
    }

    fn entry(&self, name: &str) -> Option<&Entry> {
        match self {
            Config::Named(map) => map.get(name),
            _ => None,
        }
    }
}

/// One thing this project can format.
#[derive(Clone, Copy, Debug)]
pub struct Builtin {
    pub name: &'static str,
    /// Including the leading dot.
    pub extensions: &'static [&'static str],
    /// A marker file that must exist for the formatter to apply, searched upward
    /// from the file being formatted.
    ///
    /// This is what stops a formatter being applied to a file the project does
    /// not use it on — the difference between `rustfmt` on a `.rs` file and
    /// `rustfmt` on a `.rs` file in a Rust project that has opinions.
    pub marker: Option<&'static [&'static str]>,
    /// The command line, with `$FILE`.
    pub command: &'static [&'static str],
}

/// The built-ins.
///
/// Not 26: these are the ones whose command line is certain and whose detection
/// is a marker file rather than a judgement call. Adding to this table is the
/// whole cost of adding a formatter.
pub const BUILTINS: &[Builtin] = &[
    Builtin {
        name: "rustfmt",
        extensions: &[".rs"],
        marker: Some(&["rustfmt.toml", ".rustfmt.toml"]),
        command: &["rustfmt", "$FILE"],
    },
    Builtin {
        name: "gofmt",
        extensions: &[".go"],
        // gofmt needs no configuration and no marker: it is the canonical
        // formatting of the language, so a `.go` file is formatted either way.
        marker: None,
        command: &["gofmt", "-w", "$FILE"],
    },
    Builtin {
        name: "shfmt",
        extensions: &[".sh", ".bash"],
        marker: Some(&[".editorconfig"]),
        command: &["shfmt", "-w", "$FILE"],
    },
    Builtin { name: "nixfmt", extensions: &[".nix"], marker: None, command: &["nixfmt", "$FILE"] },
    Builtin {
        name: "black",
        extensions: &[".py"],
        marker: Some(&["pyproject.toml"]),
        command: &["black", "$FILE"],
    },
    Builtin {
        name: "prettier",
        extensions: &[
            ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts", ".json", ".css", ".scss",
            ".html", ".vue", ".svelte", ".md", ".mdx", ".yaml", ".yml", ".graphql",
        ],
        // Prettier reads the project's own settings from the nearest config, so
        // the marker is "there is a prettier config somewhere above", not a
        // dependency check: a project can invoke it through npx without listing
        // it.
        marker: Some(&[".prettierrc", ".prettierrc.json", "prettier.config.js"]),
        command: &["prettier", "--write", "$FILE"],
    },
];

/// The formatter that claims a file, if any.
///
/// At most one. The built-in table is checked so that no two entries claim the
/// same extension — `no_two_builtins_claim_the_same_extension` is what makes
/// that true, and it is a test rather than a comment because a table that grows
/// by copy-paste is exactly how it stops being true. The one way two can collide
/// is an `extensions` override, and then table order decides. That is a coin
/// toss, so it is also a misconfiguration, and the fix is one `extensions` entry
/// rather than an argument-ordering rule.
///
/// Returns `None` when nothing claims the file, which is the common case: most
/// files in most projects have no formatter, and running one anyway would
/// reformat them with somebody else's rules.
#[must_use]
pub fn for_path(config: &Config, path: &Path) -> Option<Plan> {
    if config.is_off() {
        return None;
    }
    let extension = path.extension()?.to_str()?.to_ascii_lowercase();
    let dot = format!(".{extension}");

    for builtin in BUILTINS {
        if !config.enabled(builtin.name) {
            continue;
        }
        // An override that names extensions takes the file away from every
        // built-in, including ones it would otherwise have matched.
        let entry = config.entry(builtin.name);
        let owns = match entry.and_then(|entry| entry.extensions.as_ref()) {
            Some(list) => list
                .iter()
                .any(|claimed| claimed.trim_start_matches('.').eq_ignore_ascii_case(&extension)),
            None => builtin.extensions.iter().any(|claimed| *claimed == dot),
        };
        if !owns {
            continue;
        }

        // A configured command replaces detection entirely.
        if let Some(command) = entry.and_then(|entry| entry.command.clone()) {
            if command.is_empty() {
                continue;
            }
            return Some(Plan {
                name: builtin.name,
                command,
                environment: entry.map(|entry| entry.environment.clone()).unwrap_or_default(),
                working_directory: None,
            });
        }

        if !marker_present(builtin, path) {
            continue;
        }
        return Some(Plan {
            name: builtin.name,
            command: builtin.command.iter().map(|s| s.to_string()).collect(),
            environment: entry.map(|entry| entry.environment.clone()).unwrap_or_default(),
            working_directory: None,
        });
    }
    None
}

/// A formatter to run, resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub name: &'static str,
    /// The command line, still carrying `$FILE`.
    pub command: Vec<String>,
    pub environment: std::collections::HashMap<String, String>,
    /// Where to run it. `None` means the workspace root.
    pub working_directory: Option<PathBuf>,
}

/// Whether this project's own configuration says this formatter applies.
fn marker_present(builtin: &Builtin, path: &Path) -> bool {
    let Some(needed) = builtin.marker else { return true };
    let Some(start) = path.parent() else { return false };
    for directory in start.ancestors() {
        for name in needed {
            if directory.join(name).exists() {
                return true;
            }
        }
        // Stop at a repository root: a formatter configured for some unrelated
        // project further up should not claim this file.
        if directory.join(".git").exists() {
            return false;
        }
    }
    false
}

/// A formatter that ran and changed the file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reformat {
    pub name: &'static str,
    /// The file as it now stands, read back after the run.
    pub content: String,
}

/// Resolves the formatter for `path`, runs it, and makes the result agree with
/// `bom` about the file's UTF-8 marker.
///
/// The one call every writing tool makes, because the halves have to be
/// together. Resolving which formatter claims a file and running it are one
/// operation; agreeing with the marker is a third thing that has to happen
/// between the run and the model being told what happened, and a caller that
/// forgets it is indistinguishable from one that decided not to.
///
/// `bom` is what the file *should* have, which is the decision `util::bom` made
/// on the way in. Both directions are enforced, not just the one that adds: a
/// formatter that strips a marker from a marked file, and a formatter that adds
/// one to an unmarked file, are the same silent corruption — three bytes
/// appearing or vanishing that no diff will show and no model asked for.
///
/// Every shipped built-in preserves a marker in both directions, so this only
/// fires for a configured command that does not. A formatter that changed the
/// marker on purpose is not a use case this project has evidence for; one that
/// does so by accident is the common one.
#[must_use]
pub fn format_file(
    config: &Config,
    path: &Path,
    workspace_root: &Path,
    bom: bool,
) -> Option<Reformat> {
    let reformat = run(&for_path(config, path)?, path, workspace_root)?;
    if reformat.content.starts_with(crate::util::bom::MARK) == bom {
        return Some(reformat);
    }
    let corrected = crate::util::bom::join(&reformat.content, bom);
    std::fs::write(path, corrected.as_bytes()).ok()?;
    Some(Reformat { name: reformat.name, content: corrected })
}

/// Runs a formatter over `path`, returning what changed.
///
/// Returns `None` when nothing was reformatted — the common case, and the one
/// that must not be noisy. A formatter that fails is `None` too: an agent whose
/// edit landed correctly should not have the edit reported as failed because the
/// project has a formatter this machine cannot run. The reason goes in the trace,
/// because a formatter that silently never works is its own bug.
///
/// Carrying the name back rather than leaving the caller to match the `Plan`
/// against its own `Option` means "this formatter changed it" is one value, so
/// the file on disk and the reported name cannot disagree.
pub fn run(plan: &Plan, path: &Path, workspace_root: &Path) -> Option<Reformat> {
    use std::process::{Command, Stdio};

    let before = std::fs::read_to_string(path).ok()?;
    let rendered = path.display().to_string();
    let mut command_line = Vec::with_capacity(plan.command.len());
    for argument in &plan.command {
        command_line.push(argument.replace("$FILE", &rendered));
    }
    let (program, args) = command_line.split_first()?;

    let working = plan.working_directory.clone().unwrap_or_else(|| workspace_root.to_path_buf());

    let mut builder = Command::new(program);
    builder
        .args(args)
        .current_dir(&working)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for (key, value) in &plan.environment {
        builder.env(key, value);
    }

    let status = builder.status();
    match status {
        Ok(status) if status.success() => {}
        Ok(status) => {
            tracing::debug!(
                target: "engine::formatter",
                "{name} exited {status} on {}",
                path.display(),
                name = plan.name
            );
            return None;
        }
        Err(err) => {
            tracing::debug!(
                target: "engine::formatter",
                "{name} could not start on {}: {err}",
                path.display(),
                name = plan.name
            );
            return None;
        }
    }

    let after = std::fs::read_to_string(path).ok()?;
    if after == before {
        return None;
    }
    Some(Reformat { name: plan.name, content: after })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> Config {
        Config::Enabled(true)
    }

    fn named(map: &[(&str, Entry)]) -> Config {
        Config::Named(
            map.iter().map(|(name, entry)| ((*name).to_string(), entry.clone())).collect(),
        )
    }

    #[test]
    fn disabled_config_formats_nothing() {
        let path = Path::new("/project/main.rs");
        assert!(for_path(&Config::Disabled, path).is_none());
    }

    /// `formatter = false` and no key at all both mean off.
    ///
    /// They are separate cases because they arrive by different routes — one is
    /// what serde produced from a document, the other is `Config::default()` from
    /// a call site that never read a file — and a default that meant "on" would
    /// reformat files on a machine that was never asked.
    #[test]
    fn an_explicit_false_means_off_too() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("rustfmt.toml"), "").unwrap();
        assert!(for_path(&Config::Enabled(false), &dir.path().join("main.rs")).is_none());
        assert!(Config::Enabled(false).is_off());
        assert!(!Config::Enabled(true).is_off());
    }

    /// The three spellings of the key, which is the thing that actually broke:
    /// `formatter = true` failed to parse because an untagged enum matches a
    /// unit variant against `null` alone.
    #[test]
    fn every_spelling_of_the_key_deserialises() {
        assert!(matches!(serde_json::from_str::<Config>("true").unwrap(), Config::Enabled(true)));
        assert!(matches!(serde_json::from_str::<Config>("false").unwrap(), Config::Enabled(false)));
        assert!(matches!(serde_json::from_str::<Config>("{}").unwrap(), Config::Named(_)));
        // And it round-trips, so writing a config back does not lose the choice.
        for document in ["true", "false", "{}"] {
            let parsed: Config = serde_json::from_str(document).unwrap();
            let written = serde_json::to_string(&parsed).unwrap();
            assert_eq!(
                serde_json::from_str::<Config>(&written).unwrap().is_off(),
                parsed.is_off(),
                "{document} did not survive a round trip as {written}"
            );
        }
    }

    /// The default: a `.rs` file with a `rustfmt.toml` is formatted.
    #[test]
    fn a_configured_marker_is_what_claims_a_file() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("rustfmt.toml"), "").unwrap();
        let plan = for_path(&all(), &dir.path().join("main.rs")).expect("rustfmt claims .rs");
        assert_eq!(plan.name, "rustfmt");
        assert!(plan.command.iter().any(|argument| argument == "$FILE"));
    }

    /// And without one it is not — `rustfmt` on a `.rs` file in a project with no
    /// opinion is still usually right, but a project that has never heard of
    /// rustfmt should not have its files rewritten by it.
    #[test]
    fn without_a_marker_the_file_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        assert!(for_path(&all(), &dir.path().join("main.rs")).is_none());
    }

    /// gofmt needs no marker because it is the canonical formatting of the
    /// language rather than a project's choice.
    #[test]
    fn a_formatter_with_no_marker_always_claims_its_extensions() {
        let dir = tempfile::tempdir().unwrap();
        let plan = for_path(&all(), &dir.path().join("main.go")).expect("gofmt claims .go");
        assert_eq!(plan.name, "gofmt");
    }

    /// A disabled entry stays off even with `formatter = true` around it.
    #[test]
    fn a_disabled_entry_is_not_run() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("rustfmt.toml"), "").unwrap();
        let config = named(&[("rustfmt", Entry { disabled: true, ..Default::default() })]);
        assert!(for_path(&config, &dir.path().join("main.rs")).is_none());
    }

    /// The escape hatch: a configured command replaces detection entirely.
    #[test]
    fn a_configured_command_replaces_the_built_in() {
        let dir = tempfile::tempdir().unwrap();
        let config = named(&[(
            "rustfmt",
            Entry {
                command: Some(vec!["cargo".into(), "fmt".into(), "--".into(), "$FILE".into()]),
                ..Default::default()
            },
        )]);
        // No marker file, and it is still claimed: the user said what to run.
        let plan = for_path(&config, &dir.path().join("main.rs")).expect("configured");
        assert_eq!(plan.command, vec!["cargo", "fmt", "--", "$FILE"]);
    }

    /// Overriding extensions takes the file away from every built-in.
    #[test]
    fn an_extension_override_claims_files_no_built_in_would() {
        let dir = tempfile::tempdir().unwrap();
        let config = named(&[(
            "gofmt",
            Entry {
                command: Some(vec!["myfmt".into(), "$FILE".into()]),
                extensions: Some(vec![".go".into(), ".tmpl".into()]),
                ..Default::default()
            },
        )]);
        let plan = for_path(&config, &dir.path().join("view.tmpl")).expect("claimed by override");
        assert_eq!(plan.command, vec!["myfmt", "$FILE"]);
    }

    /// A repository root stops the search, so a config in some unrelated project
    /// further up does not claim this file.
    #[test]
    fn a_repository_root_stops_the_marker_search() {
        let dir = tempfile::tempdir().unwrap();
        let repo = dir.path().join("repo");
        let nested = repo.join("crates/thing");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(dir.path().join("rustfmt.toml"), "").unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        assert!(
            for_path(&all(), &nested.join("main.rs")).is_none(),
            "a config above the repository root claimed a file inside it"
        );
    }

    #[test]
    fn a_file_matching_nothing_is_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        assert!(for_path(&all(), &dir.path().join("notes.txt")).is_none());
    }

    /// A shell that exists, exits 0, and does nothing to the file.
    ///
    /// The path arrives by environment rather than by argument so the command is
    /// identical on both platforms — an argument works, but the argument
    /// position differs (`sh -c script name arg` versus PowerShell folding
    /// everything after `-Command` into the command text), and a test whose
    /// fixture only holds on one platform has not been checked.
    fn does_nothing(path: &Path) -> Plan {
        Plan {
            name: "noop",
            command: if cfg!(windows) {
                vec![
                    "powershell".into(),
                    "-NoLogo".into(),
                    "-NoProfile".into(),
                    "-Command".into(),
                    "exit 0".into(),
                ]
            } else {
                vec!["true".into()]
            },
            environment: [("FORMATTER_TEST_FILE".to_string(), path.display().to_string())]
                .into_iter()
                .collect(),
            working_directory: None,
        }
    }

    /// A formatter that succeeds *and changes the file*, which is the only case
    /// where the module does anything.
    fn rewrites_aa_as_bb(path: &Path) -> Plan {
        Plan {
            name: "rewriter",
            command: if cfg!(windows) {
                vec![
                    "powershell".into(),
                    "-NoLogo".into(),
                    "-NoProfile".into(),
                    "-Command".into(),
                    // The parentheses are load-bearing: in an argument
                    // position PowerShell reads `-replace` as the `-Replace`
                    // parameter of the method and reports an overload error
                    // instead of doing the substitution.
                    "$c = [IO.File]::ReadAllText($env:FORMATTER_TEST_FILE); \
                     [IO.File]::WriteAllText($env:FORMATTER_TEST_FILE, ($c -replace 'aa', 'bb'))"
                        .into(),
                ]
            } else {
                vec!["sh".into(), "-c".into(), "sed -i 's/aa/bb/g' \"$FORMATTER_TEST_FILE\"".into()]
            },
            environment: [("FORMATTER_TEST_FILE".to_string(), path.display().to_string())]
                .into_iter()
                .collect(),
            working_directory: None,
        }
    }

    /// The success path, which is the one that matters and was the one with no
    /// coverage: a formatter that runs and rewrites the file reports both the
    /// name and the content now on disk.
    #[test]
    fn a_formatter_that_changes_the_file_reports_what_it_did() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("note.txt");
        std::fs::write(&file, "aa aa").unwrap();
        let formatted = run(&rewrites_aa_as_bb(&file), &file, dir.path())
            .expect("the formatter ran and changed the file");
        assert_eq!(formatted.name, "rewriter");
        assert_eq!(formatted.content, "bb bb");
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "bb bb", "the run is not a simulation");
    }

    /// A formatter that changes the file is the case; one that does not is
    /// silence, because every formatted write otherwise reports as a change and
    /// the diff becomes noise.
    #[test]
    fn a_formatter_that_changes_nothing_is_reported_as_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("note.txt");
        std::fs::write(&file, "unchanged\n").unwrap();
        assert!(run(&does_nothing(&file), &file, dir.path()).is_none());
    }

    /// Already conformant is not the same as unable to run, and both are silence.
    #[test]
    fn a_formatter_that_leaves_an_already_formatted_file_alone_is_silent() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("note.txt");
        std::fs::write(&file, "bb bb").unwrap();
        assert!(run(&rewrites_aa_as_bb(&file), &file, dir.path()).is_none());
    }

    /// A formatter that cannot start is not a failure of the edit.
    #[test]
    fn a_formatter_that_cannot_start_leaves_the_file_alone() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("note.txt");
        std::fs::write(&file, "content\n").unwrap();
        let plan = Plan {
            name: "missing",
            command: vec!["definitely-not-a-real-formatter-xyz".into(), "$FILE".into()],
            environment: Default::default(),
            working_directory: None,
        };
        assert!(run(&plan, &file, dir.path()).is_none());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "content\n");
    }

    #[test]
    fn a_configured_environment_is_carried() {
        let dir = tempfile::tempdir().unwrap();
        let mut environment = std::collections::HashMap::new();
        environment.insert("RUST_BACKTRACE".to_string(), "1".to_string());
        let config = named(&[(
            "rustfmt",
            Entry { command: Some(vec!["x".into()]), environment, ..Default::default() },
        )]);
        let plan = for_path(&config, &dir.path().join("main.rs")).expect("claimed");
        assert_eq!(plan.environment.get("RUST_BACKTRACE").map(String::as_str), Some("1"));
    }

    #[test]
    fn builtins_are_well_formed() {
        for builtin in BUILTINS {
            assert!(!builtin.name.is_empty());
            assert!(
                builtin.extensions.iter().all(|extension| extension.starts_with('.')),
                "{} has an extension without a dot",
                builtin.name
            );
            assert!(
                builtin.command.contains(&"$FILE"),
                "{} never names the file it is formatting",
                builtin.name
            );
        }
    }

    /// Two built-ins claiming the same extension is a coin toss per file, and a
    /// coin toss is not a policy.
    #[test]
    fn no_two_builtins_claim_the_same_extension() {
        let mut claimed: Vec<&str> = Vec::new();
        for builtin in BUILTINS {
            for extension in builtin.extensions {
                assert!(!claimed.contains(extension), "{extension} is claimed by two formatters");
                claimed.push(extension);
            }
        }
    }
}
