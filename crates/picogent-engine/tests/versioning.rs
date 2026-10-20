//! The version has exactly one home: `[workspace.package]` in the workspace
//! `Cargo.toml`.
//!
//! ## Why this needs a test
//!
//! Because "single source of truth" is not a property Cargo enforces. Cargo
//! *permits* `version.workspace = true` in a member and also permits
//! `version = "0.1.0"` in the same member, and the second one silently wins for
//! that crate alone. The result is a binary whose `--version`, whose `User-Agent`
//! and whose published crate metadata can all disagree with each other, and
//! nothing anywhere says so until someone compares them by hand.
//!
//! So the rule is stated where it can be checked, and the checks are:
//!
//!   * no member declares a literal version,
//!   * the version is well-formed semver and the major is the one being shipped,
//!   * every doc that quotes a version quotes this one,
//!   * the two version numbers a reader would confuse are provably unrelated.
//!
//! ## The database schema version is a different number and stays that way
//!
//! `picogent_store::VERSION` is an integer counting migrations. It is not a
//! version, it does not track releases, and `1.0.0` does not imply schema `1`.
//! The two are separate on purpose and a test that pins their independence is
//! worth more than a comment, because the failure mode — someone "harmonising"
//! them so that a release and a schema bump happen together — would quietly break
//! every existing database.

use picogent_engine::DATA_VERSION;
use picogent_engine::config::{Config, REMOVED_KEYS, STABLE_KEYS, STABLE_NESTED_KEYS};
use std::path::{Path, PathBuf};

/// The configuration keys frozen at 1.0.0.
///
/// Never edit this. If a key genuinely has to go, add it to `REMOVED_KEYS` and
/// say so in the CHANGELOG — a key that disappears from both lists breaks the
/// stability promise silently, and this list is the only thing standing between a
/// refactor that renames a field and every config file a user has written.
const FROZEN_1_0_0: &[&str] = &[
    "$schema",
    "model",
    "smallModel",
    "defaultAgent",
    "theme",
    "username",
    "instructions",
    "disabledProviders",
    "shell",
    "formatter",
    "websearch",
    "sandbox",
    "provider",
    "agent",
    "permissions",
    "limits",
    "retry",
    "mcp",
    "tui",
    "experimental",
];

const FROZEN_NESTED_1_0_0: &[(&str, &[&str])] = &[
    (
        "tui",
        &[
            "theme",
            "themeMode",
            "mouse",
            "sidebar",
            "diffView",
            "showThinking",
            "animations",
            "sessions",
        ],
    ),
    ("shell", &["path", "args"]),
    ("sandbox", &["runtime", "image", "language", "timeoutMs", "memoryMb", "cpus", "pids"]),
    (
        "limits",
        &[
            "maxSteps",
            "compactionThreshold",
            "compactionOutputAllowance",
            "defaultMaxOutputTokens",
            "maxOutputTokens",
            "historyPageSize",
        ],
    ),
    ("retry", &["maxAttempts", "baseBackoffMs", "maxBackoffMs"]),
];

/// The workspace root, found by walking up for the `Cargo.toml` that declares
/// `[workspace]`.
///
/// Walking rather than `../..` so the test survives a crate being moved without
/// silently reading a different file.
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
        path = path.parent().unwrap_or_else(|| panic!("no [workspace] above {path:?}"));
    }
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|err| panic!("{}: {err}", path.display()))
}

/// The `[workspace.package] version`, as text.
///
/// Deliberately not parsed as TOML. The whole point is to read the line that
/// Cargo reads, and a parser that understood the file more thoroughly than the
/// regex could be another way to disagree with Cargo about what the version is.
fn declared_version() -> String {
    let manifest = read(&workspace_root().join("Cargo.toml"));
    let workspace_package =
        manifest.split("[workspace.package]").nth(1).expect("[workspace.package] is declared");
    workspace_package
        .lines()
        .find_map(|line| {
            let line = line.trim();
            line.strip_prefix("version")
                .and_then(|rest| rest.trim_start().strip_prefix('='))
                .map(|value| value.trim().trim_matches('"').to_string())
        })
        .expect("workspace.package declares a version")
}

/// Every workspace member's `Cargo.toml`.
///
/// `members` is a glob — `["crates/*"]` — so the entries are expanded against
/// the filesystem rather than taken literally. Reading them literally would find
/// zero members and the test would pass vacuously, which is the failure mode a
/// test like this is most prone to.
fn members() -> Vec<PathBuf> {
    let root = workspace_root();
    let mut found = Vec::new();
    for entry in declared_members(&root) {
        let expanded = if entry.contains('*') {
            let parent = root.join(entry.split('*').next().unwrap_or_default());
            let Ok(directories) = std::fs::read_dir(parent) else { continue };
            directories
                .filter_map(Result::ok)
                .map(|entry| entry.path())
                .filter(|path| path.is_dir())
                .collect()
        } else {
            vec![root.join(&entry)]
        };
        found.extend(
            expanded.into_iter().map(|path| path.join("Cargo.toml")).filter(|path| path.is_file()),
        );
    }
    found
}

fn declared_members(root: &Path) -> Vec<String> {
    read(&root.join("Cargo.toml"))
        .lines()
        .filter_map(|line| line.trim().strip_prefix("members"))
        .flat_map(|rest| rest.split_once('=').map(|(_, list)| list))
        .flat_map(|list| list.trim().trim_start_matches('[').trim_end_matches(']').split(','))
        .map(|member| member.trim().trim_matches('"').to_string())
        .filter(|member| !member.is_empty())
        .collect()
}

/// A crate declaring its own version instead of inheriting one is the whole
/// failure this file exists for: `cargo publish` would ship it under a different
/// version than `--version` prints, and nothing would complain until a user
/// depended on both.
#[test]
fn no_member_declares_its_own_version() {
    let members = members();
    assert!(members.len() >= 2, "found {} members, expected the whole workspace", members.len());

    for manifest in members {
        let text = read(&manifest);
        let package = text
            .split("[package]")
            .nth(1)
            .unwrap_or_else(|| panic!("{} has no [package]", manifest.display()));
        let declared: Vec<&str> = package
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                line.starts_with("version").then_some(line)
            })
            .collect();
        assert_eq!(
            declared,
            vec!["version.workspace = true"],
            "{} declares a version instead of inheriting one: {declared:?}",
            manifest.display()
        );
    }
}

/// Three components, no build metadata, no pre-release. A pre-release is legal
/// and this would accept one; what it rejects is the shapes that make "which
/// version is this" ambiguous — `1.0`, `1.0.0.0`, `1.0.0+local`, a range.
#[test]
fn the_declared_version_is_a_plain_semver_triple() {
    let version = declared_version();
    let parts: Vec<&str> = version.split('.').collect();
    assert_eq!(parts.len(), 3, "{version:?} is not major.minor.patch");
    for part in &parts {
        assert!(
            part.chars().all(|c| c.is_ascii_digit()) && !part.is_empty(),
            "{version:?} has a non-numeric component {part:?}"
        );
    }
    assert!(!version.contains('+') && !version.contains('-'), "{version:?} carries a suffix");
}

/// The version the binary prints and the version Cargo published have to be the
/// same string, and `USER_AGENT` is the only place that is on the wire. If it
/// drifts, provider logs attribute a request to a version that does not exist.
#[test]
fn the_user_agent_carries_the_declared_version() {
    let expected = format!("picogent/{}", declared_version());
    assert_eq!(picogent_engine::USER_AGENT, expected);
}

/// The version the crates of this project depend on each other under.
///
/// A path dependency without a version cannot be published — `cargo publish`
/// refuses a manifest whose dependencies have no registry version to resolve
/// to — so the internal dependencies carry one. That is a second place the
/// version is written, and a second place is a second home. So it is checked
/// against the one in `[workspace.package]`, which is what keeps it a copy
/// rather than a source.
#[test]
fn the_internal_dependency_versions_match_the_declared_one() {
    let root = workspace_root();
    let version = declared_version();
    let manifest = read(&root.join("Cargo.toml"));
    let workspace_dependencies = manifest
        .split("[workspace.dependencies]")
        .nth(1)
        .expect("[workspace.dependencies] is declared");

    let mut checked = 0usize;
    for line in workspace_dependencies.lines() {
        let line = line.trim();
        if !line.starts_with("picogent-") {
            continue;
        }
        let Some((_, rest)) = line.split_once("version = \"") else {
            panic!("{line} is a path dependency with no version, so it cannot be published");
        };
        let quoted = rest.split('"').next().unwrap_or_default();
        assert_eq!(
            quoted, version,
            "{line} names a different version from the workspace's {version}"
        );
        checked += 1;
    }
    assert!(checked >= 2, "found {checked} internal dependencies, expected the whole project's");
}

/// Every document that quotes a version has to quote this one.
///
/// `ROADMAP.md` carried a hand-maintained `Status: 0.1.0` through four releases,
/// which is the ordinary way a version rots: nobody retypes it, so nobody
/// notices it being wrong, and by the time a reader sees it they have no way to
/// tell it is stale.
#[test]
fn the_documents_agree_with_the_declared_version() {
    let root = workspace_root();
    let version = declared_version();
    let mut checked = 0usize;

    for document in ["ROADMAP.md", "README.md", "CHANGELOG.md"] {
        let path = root.join(document);
        if !path.is_file() {
            continue;
        }
        for (number, line) in read(&path).lines().enumerate() {
            // Only the lines that are *about* the version: a quoted historical
            // version in a changelog entry is correct and must not be rewritten.
            let Some(candidate) = line
                .split_once('`')
                .filter(|(before, _)| {
                    let lower = before.to_ascii_lowercase();
                    lower.contains("status")
                        || lower.contains("version")
                        || lower.contains("current")
                })
                .map(|(_, after)| after.split('`').next().unwrap_or_default())
            else {
                continue;
            };
            // A bare x.y.z, or a `v`-prefixed one.
            let quoted = candidate
                .trim_start_matches('v')
                .trim_end_matches(|c: char| !c.is_ascii_digit() && c != '.');
            if quoted.split('.').count() == 3
                && quoted.chars().all(|c| c.is_ascii_digit() || c == '.')
            {
                assert_eq!(
                    quoted, version,
                    "{document}:{number} quotes version {quoted:?} but the workspace says \
                     {version:?}: {line}"
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 1, "no document states a version, so nothing is being checked");
}

/// The two numbers a reader would confuse, kept provably apart.
///
/// `1.0.0` and a schema version of `1` share nothing but a digit. A migration
/// has to be appendable on any release without a version bump, and a release
/// has to be possible without a migration — so coupling them would mean either
/// "a patch release forces a schema change" or "a schema change forces a major
/// release", and both are wrong.
#[test]
fn the_schema_version_is_not_the_crate_version() {
    let crate_version = declared_version();
    let major: u32 = crate_version.split('.').next().unwrap().parse().expect("numeric major");
    assert_ne!(
        DATA_VERSION, major,
        "the on-disk schema version has become the crate's major version. They are \
         different numbers counting different things: one counts migrations and \
         must be appendable on any release, the other is what a user installs."
    );
    // A compile-time fact, so clippy is right that this wants to be a const
    // assertion rather than a runtime one.
    const { assert!(DATA_VERSION > 0, "schema version 0 means no migrations at all") };
}

// There is deliberately no test here for "the schema version matches the number
// of migrations". It looks like the missing half of this file and it is not
// missing: `DATA_VERSION` is defined as `picogent_store::VERSION`, so asserting
// they are equal asserts that a constant equals itself. The question that
// actually matters — does a fresh database reach `VERSION`, and does every
// earlier one upgrade cleanly to it — is answered in `picogent-store`'s own
// tests, by `fresh_database_reaches_the_current_version` and
// `every_prior_version_upgrades_to_the_current_version`, where the migrations
// live and where a failure can point at a step.
//
// A third copy of that check here would have been the decorative kind: passing,
// saying nothing, and claiming in its doc comment to be about migrations.

// The configuration surface, frozen at 1.0.0

/// Every key 1.0.0 shipped is still a key.
///
/// This is the promise, made checkable. A key that is removed from `STABLE_KEYS`
/// and from this list in the same commit passes every other test in the project —
/// `every_supported_key_is_silent` only checks that keys a *document* uses are
/// known, never that a known key is still readable — and silently breaks every
/// config file a user has written. The frozen list is the only place that
/// remembers what was promised.
#[test]
fn every_configuration_key_from_1_0_0_is_still_read() {
    for key in FROZEN_1_0_0 {
        assert!(
            STABLE_KEYS.contains(key),
            "`{key}` shipped in 1.0.0 and is no longer a setting anything reads. \
             Breaking this promise needs a CHANGELOG entry saying so; edit \
             FROZEN_1_0_0 here only once that entry exists."
        );
    }
    for (section, keys) in FROZEN_NESTED_1_0_0 {
        let live = STABLE_NESTED_KEYS
            .iter()
            .find(|(name, _)| name == section)
            .map(|(_, keys)| *keys)
            .unwrap_or_else(|| panic!("`{section}` shipped in 1.0.0 and is no longer a section"));
        for key in *keys {
            assert!(
                live.contains(key),
                "`{section}.{key}` shipped in 1.0.0 and is no longer a setting"
            );
        }
    }
}

/// The other direction: a key that is *listed* but is not a real field.
///
/// `autoupdate` and `share` were exactly this — listed, serialised, and read by
/// nothing — and they survived here until an audit found them. Serialising a
/// `Config` and reading its keys back catches a key in the list with no field
/// behind it, which is the shape of the next one.
#[test]
fn every_listed_configuration_key_is_a_real_field() {
    let serialised = serde_json::to_value(Config::default()).expect("Config serialises");
    let object = serialised.as_object().expect("Config is an object");

    for key in STABLE_KEYS {
        assert!(
            object.contains_key(*key),
            "`{key}` is listed as a setting but `Config` has no such field, so it \
             parses, serialises and does nothing — the `autoupdate` shape."
        );
    }
    for (section, keys) in STABLE_NESTED_KEYS {
        let Some(nested) = object.get(*section).and_then(serde_json::Value::as_object) else {
            // A section may legitimately be absent when every field in it is
            // `None` and skips serialisation, but it must exist as a type.
            assert!(
                object.contains_key(*section),
                "`{section}` is listed as a section but `Config` has no such field"
            );
            continue;
        };
        for key in *keys {
            assert!(
                nested.contains_key(*key),
                "`{section}.{key}` is listed but the struct has no such field"
            );
        }
    }
}

/// A removed key stays removed, and stays *listed* as removed.
///
/// Dropping an entry from `REMOVED_KEYS` turns a user-facing "this has been
/// removed, delete it" into "this looks like a typo" — technically still a
/// warning, but it sends them looking for the wrong problem.
#[test]
fn removed_keys_are_still_listed_as_removed() {
    for key in ["autoupdate", "share"] {
        assert!(
            REMOVED_KEYS.contains(&key),
            "`{key}` was removed before 1.0.0 and has dropped off the removed list"
        );
        assert!(!STABLE_KEYS.contains(&key), "`{key}` is both removed and a live setting");
    }
}

/// Every configuration section serialises at all.
///
/// A section of `Option` fields whose members are all `None` can serialise to
/// nothing, which would make the nested checks above skip it and quietly stop
/// covering it. This pins the ones that must always be present.
#[test]
fn every_nested_section_survives_a_round_trip() {
    let default = Config::default();
    let serialised = serde_json::to_value(&default).expect("Config serialises");
    for (section, _) in STABLE_NESTED_KEYS {
        assert!(
            serialised.as_object().is_some_and(|object| object.contains_key(*section)),
            "`{section}` vanished from a default Config, so nothing above is \
             checking it any more"
        );
    }
}
